/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/zephyr.h>
#include <zephyr/device.h>
#include "gcl_heap.h"
#include "gcl_cb_list.h"
#include "errno_gcp.h"
#include "scanocr_gcl.h"
#include "ocr_service_gcs.h"
#include "camera_param_info.h"
#include "focus_mgr.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(ocr_service_gcs, CONFIG_LOG_DEFAULT_LEVEL);

#define OCR_SVR_CHECK(cond, ret_val) ({                                       \
    if (!(cond)) {                                                            \
        LOG_ERR("%s:%d Check failed", __FUNCTION__, __LINE__);                \
        return (ret_val);                                                     \
    }                                                                         \
})

#define	MAX_TIMEOUT_SEC		5
static K_SEM_DEFINE(adjust_done_sem, 0, 1);
static K_SEM_DEFINE(sensor_stop_sem, 0, 1);
static K_SEM_DEFINE(abort_done_sem, 0, 1);
typedef struct {
	ocr_svc_gcs_frame_type_e frame_type;
	ocr_svc_gcs_frame_cb_t callback;
	void *arg;
} ocr_frame_cb_t;

typedef struct {
	ocr_svc_gcs_result_cb_t callback;
	void *arg;
} ocr_result_cb_t;

typedef struct {
	ocr_svc_gcs_status_cb_t callback;
	void *arg;
} ocr_status_cb_t;

typedef enum {
	IMG_FRAME,
	OCR_RESULT,
	OCR_STATUS,
} cb_obj_type_t;

typedef struct {
	struct k_work work;
	char *result_str;
} ocr_result_work_t;

typedef struct {
	struct k_work ocr_started_work;	
	struct k_work ocr_finished_work;	
	struct k_work ocr_canceled_work;	
	struct k_work ocr_camera_init_error_work;	
	struct k_work ocr_camera_parse_error_work;	
} ocr_status_work_t;

typedef enum {
	OCR_STATUS_SCANING,
	OCR_STATUS_IDLE,
} ocr_serivce_status_t;

typedef struct {
	sys_snode_t node;
	ocr_svc_gcs_work_mode_e work_mode;
	cb_obj_type_t cb_obj_type;
	union {
		void *cb_obj;
		ocr_frame_cb_t *frame_cb_obj;
		ocr_result_cb_t *result_cb_obj;
		ocr_status_cb_t *status_cb_obj;
	};
	void *cb_fn;
} ocr_cb_list_item_t;

typedef struct {
	camera_hardinfo_t camera_param;
	ocr_svc_gcs_config_t config;
	bool is_init;
} ocr_svc_handle_t;

ocr_svc_handle_t s_ocr_svc_handle = {0};

static sys_slist_t s_cb_list;
static K_MUTEX_DEFINE(ocr_svc_mutex);
static struct k_work_q ocr_svc_workq;
static K_THREAD_STACK_DEFINE(ocr_svc_workq_stack_area, CONFIG_GCS_OCR_WORKQ_STACK_SIZE);
static ocr_svc_gcs_work_mode_e s_work_mode = OCR_SVR_GCS_WORK_MODE_OFFLINE;
static ocr_serivce_status_t s_ocr_scan_status = OCR_STATUS_IDLE;

static ocr_result_work_t s_result_info;
static ocr_status_work_t ocr_status_work;

static int s_focus_idx = -1;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;

static void *find_cb_from_list(void *cb_fn)
{
	sys_slist_t *list = &s_cb_list;
	ocr_cb_list_item_t *item, *tmp;
	k_mutex_lock(&ocr_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
		if (item->cb_fn == cb_fn) {
			k_mutex_unlock(&ocr_svc_mutex);
			return item;
		}
	}
	k_mutex_unlock(&ocr_svc_mutex);
	return NULL;
}

void find_and_dispatch_status_cb(ocr_svc_gcs_status_e status)
{
	sys_slist_t *list = &s_cb_list;
	ocr_cb_list_item_t *item, *tmp;
	k_mutex_lock(&ocr_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
		if (item->work_mode == s_work_mode) {
			if (item->cb_obj_type == OCR_STATUS) {
				item->status_cb_obj->callback(status, item->status_cb_obj->arg);
			}
		}
	}
	k_mutex_unlock(&ocr_svc_mutex);
}

void find_and_dispatch_frame_cb(ocr_svc_gcs_frame_t *frame, ocr_svc_gcs_frame_type_e frame_type)
{
	sys_slist_t *list = &s_cb_list;
	ocr_cb_list_item_t *item, *tmp;
	k_mutex_lock(&ocr_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
		if (item->work_mode == s_work_mode) {
			if (item->cb_obj_type == IMG_FRAME) {
				if (item->frame_cb_obj->frame_type & frame_type) {
					item->frame_cb_obj->callback(frame_type, frame, item->frame_cb_obj->arg);
				}
			}
		}
	}
	k_mutex_unlock(&ocr_svc_mutex);
}

static void find_and_dispatch_result_cb(char *result_str)
{
	sys_slist_t *list = &s_cb_list;
	ocr_cb_list_item_t *item, *tmp;
	k_mutex_lock(&ocr_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
		if (item->work_mode == s_work_mode) {
			if (item->cb_obj_type == OCR_RESULT) {
				item->result_cb_obj->callback(result_str, item->result_cb_obj->arg);
			}
		}
	}
	k_mutex_unlock(&ocr_svc_mutex);
}

static int add_cb_to_list(ocr_svc_gcs_work_mode_e mode, void *cb_obj, void *cb_fn, cb_obj_type_t cb_obj_type)
{
	if(find_cb_from_list(cb_fn) != NULL) {
		return -GCL_ERR_INVALID_ARG;
	}
	ocr_cb_list_item_t *new_item = gcl_heap_caps_malloc(sizeof(ocr_cb_list_item_t), GCL_HEAP_MALLOC_SRAM);
	if (!new_item) {
		return -GCL_ERR_NO_MEM;
	}
	new_item->cb_obj_type = cb_obj_type;
	new_item->work_mode = mode;
	new_item->cb_obj = cb_obj;
	new_item->cb_fn = cb_fn;
	k_mutex_lock(&ocr_svc_mutex, K_FOREVER);
	sys_slist_prepend(&s_cb_list, &new_item->node);
	k_mutex_unlock(&ocr_svc_mutex);
	return GCL_OK;
}

static int remove_cb_from_list(void *cb_fn)
{
	ocr_cb_list_item_t *rm_item = NULL;
	k_mutex_lock(&ocr_svc_mutex, K_FOREVER);
	rm_item = find_cb_from_list(cb_fn);
	if (rm_item == NULL) {
		k_mutex_unlock(&ocr_svc_mutex);
		return -GCL_ERR_NOT_FOUND;
	}
	sys_slist_t *list = &s_cb_list;
	sys_slist_find_and_remove(list, &rm_item->node);
	k_mutex_unlock(&ocr_svc_mutex);
	gcl_heap_free(rm_item->cb_obj);
	gcl_heap_free(rm_item);
	return GCL_OK;
}

static void frame_stream_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg)
{
	static int frame_cnt = 0;
	if (event == SCANOCR_GCL_EVENT_STREAM_START) {
		frame_cnt = 0;
		return;
	}
	/* Fixme: frame_id and height, width is invalid */
	ocr_svc_gcs_frame_t frame = {
		.frame_id = frame_cnt,
		.data = event_data,
		.size = event_data_len,
		.height = 180,
		.width = 128,
	};
	if(OCR_SVR_GCS_WORK_MODE_ONLINE == s_work_mode){
		find_and_dispatch_frame_cb(&frame, OCR_SVC_FRAME_CROPPED);
	}else if((OCR_SVR_GCS_WORK_MODE_ADJUST == s_work_mode) || (OCR_SVR_GCS_WORK_MODE_AGEING == s_work_mode)){
		find_and_dispatch_frame_cb(&frame, OCR_SVC_FRAME_ORIGIN);
	}
	
	frame_cnt++;
}

static void ocr_started_work_handler(struct k_work *item)
{
	find_and_dispatch_status_cb(OCR_SVC_STA_SCAN_STARTED);
}

static void ocr_finished_work_handler(struct k_work *item)
{
	find_and_dispatch_status_cb(OCR_SVC_STA_SCAN_FINISHED);
}

static void ocr_canceled_work_handler(struct k_work *item)
{
	find_and_dispatch_status_cb(OCR_SVC_STA_SCAN_CANCELED);
}

static void ocr_camera_init_error_work_handler(struct k_work *item)
{
	find_and_dispatch_status_cb(OCR_SVC_STA_CAMERA_INIT_ERROR);
}

static void ocr_camera_parse_error_work_handler(struct k_work *item)
{
	find_and_dispatch_status_cb(OCR_SVC_STA_CAMERA_PARSE_ERROR);
}

static void result_evt_work_handler(struct k_work *item)
{
	if (s_focus_idx >= 0) {
		focus_mgr_release(s_focus_idx);
	}
	ocr_result_work_t *result_work = CONTAINER_OF(item, ocr_result_work_t, work);
	find_and_dispatch_result_cb(result_work->result_str);
	gcl_heap_free(result_work->result_str);
}

static void adjust_info_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg)
{
	scanocr_gcl_adjust_info_t *adjust_info = (scanocr_gcl_adjust_info_t *)event_data;
	s_ocr_svc_handle.camera_param.x_shift = adjust_info->x_shift;
	s_ocr_svc_handle.camera_param.y_shift = adjust_info->y_shift;
	LOG_INF("[%s] x_shift: %d, y_shift: %d", __func__, adjust_info->x_shift, adjust_info->y_shift);
	k_sem_give(&adjust_done_sem);
}

static void ocr_result_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg)
{
	if (s_focus_idx >= 0) {
		focus_mgr_release(s_focus_idx);
	}
	if (event == SCANOCR_GCL_EVENT_OCR_RESULT) {
		char *result_str = gcl_heap_caps_malloc(event_data_len + 1, GCL_HEAP_MALLOC_PSRAM);
		memcpy(result_str, event_data, event_data_len);
		result_str[event_data_len] = '\0';
		s_result_info.result_str = result_str;
		k_work_submit_to_queue(&ocr_svc_workq, &s_result_info.work);
		k_work_submit_to_queue(&ocr_svc_workq, &ocr_status_work.ocr_finished_work);
	} else if(event == SCANOCR_GCL_EVENT_OCR_ABORT){
		LOG_WRN("OCR is canceled");
		k_sem_give(&abort_done_sem);
		k_work_submit_to_queue(&ocr_svc_workq, &ocr_status_work.ocr_canceled_work);
	}
}

static void sensor_stop_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg)
{
	if (event == SCANOCR_GCL_EVENT_SENSOR_STOP) {
		k_sem_give(&sensor_stop_sem);
	} else {
		LOG_WRN("[%s] err evt:%d", __func__, event);
	}
}

static void sensor_camera_init_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg)
{
	uint8_t init_result = 0;
	if (event == SCANOCR_GCL_EVENT_INIT_RESULT && event_data_len == sizeof(init_result)) {
		init_result = *((int *)event_data);
		if (init_result == SCANOCR_GCL_CAMERA_INIT_RESULT_ERROR) {
			k_work_submit_to_queue(&ocr_svc_workq, &ocr_status_work.ocr_camera_init_error_work);
		} else if (init_result == SCANOCR_GCL_CAMERA_INIT_NO_IMAGE) {
			k_work_submit_to_queue(&ocr_svc_workq, &ocr_status_work.ocr_camera_parse_error_work);
		} else if (init_result == SCANOCR_GCL_CAMERA_INIT_RESULT_OK) {
			LOG_INF("camera init success");
		} else {
			LOG_WRN("unexpected camera init result: %d", init_result);
		}
	}
}


int ocr_service_gcs_init(ocr_svc_gcs_config_t *config)
{
	OCR_SVR_CHECK(config != NULL, -GCL_ERR_INVALID_ARG);

	memcpy(&s_ocr_svc_handle.config, config, sizeof(ocr_svc_gcs_config_t));

	if (config->scan_status_led) {
		if (!device_is_ready(config->scan_status_led->port)) {
			return -GCL_ERR_INVALID_ARG;
		}
		gpio_pin_configure_dt(config->scan_status_led, config->scan_status_led->dt_flags | GPIO_OUTPUT_INACTIVE);
	}

	scanocr_gcl_config_t gcl_config = {
		.mode = SCANOCR_GCL_WORK_MODE_OFFLINE
	};
	int ret = scanocr_gcl_init(&gcl_config);
	if (ret != GCL_OK) {
		/* 重复初始化无需报错，保证数据安全即可 */
		return ret == -GCL_ERR_INVALID_STATE	? GCL_OK : ret;
	}

	ret = scanocr_gcl_add_callback(SCANOCR_GCL_EVENT_ADJUST_INFO, adjust_info_evt_handler, NULL);
	if (ret != GCL_OK) {
		return ret;
	}

	extern void debug_info_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg);
	ret = scanocr_gcl_add_callback(SCANOCR_GCL_EVENT_DEBUG_INFO, debug_info_evt_handler, NULL);
	if (ret != GCL_OK) {
		return ret;
	}

	ret = scanocr_gcl_add_callback(SCANOCR_GCL_EVENT_STREAM_DATA | SCANOCR_GCL_EVENT_STREAM_START,
									frame_stream_evt_handler, NULL);
	if (ret != GCL_OK) {
		scanocr_gcl_remove_callback(adjust_info_evt_handler);
		return ret;
	}

	camera_get_param_info(&s_ocr_svc_handle.camera_param);

	ret = scanocr_gcl_set_handmode(s_ocr_svc_handle.camera_param.handmode);
	if (ret != GCL_OK) {
		return ret;
	}
	ret = scanocr_gcl_set_xy_shift(1, s_ocr_svc_handle.camera_param.x_shift, s_ocr_svc_handle.camera_param.y_shift);
	if (ret != GCL_OK) {
		return ret;
	}
	ret = scanocr_gcl_set_image_brightness(s_ocr_svc_handle.camera_param.brightness);
	if (ret != GCL_OK) {
		return ret;
	}
	ret = scanocr_gcl_add_callback(SCANOCR_GCL_EVENT_OCR_RESULT | SCANOCR_GCL_EVENT_OCR_ABORT, ocr_result_evt_handler, NULL);
	if (ret != GCL_OK) {
		return ret;
	}
	ret = scanocr_gcl_add_callback(SCANOCR_GCL_EVENT_SENSOR_STOP, sensor_stop_evt_handler, NULL);
	if (ret != GCL_OK) {
		return ret;
	}
	ret = scanocr_gcl_add_callback(SCANOCR_GCL_EVENT_INIT_RESULT, sensor_camera_init_evt_handler, NULL);
	if (ret != GCL_OK) {
		return ret;
	}
	sys_slist_init(&s_cb_list);
	s_ocr_svc_handle.is_init = true;
	return GCL_OK;
}

void ocr_service_gcs_deinit(void) {
	if(s_ocr_svc_handle.is_init != true){
		return;
	}

	scanocr_gcl_deinit();
	s_ocr_svc_handle.is_init = false;
}

int ocr_service_gcs_set_work_mode(ocr_svc_gcs_work_mode_e mode)
{
	if(s_ocr_scan_status == OCR_STATUS_SCANING){
		LOG_WRN("Not support set mode (%d) in scaning status(s_ocr_scan_status %d)", mode, s_ocr_scan_status);
		return -GCL_ERR_NOT_SUPPORTED;		
	}

	scanocr_gcl_work_mode_e gcl_work_mode;
	if (mode == OCR_SVR_GCS_WORK_MODE_OFFLINE) {
		gcl_work_mode = SCANOCR_GCL_WORK_MODE_OFFLINE;
	} else if (mode == OCR_SVR_GCS_WORK_MODE_ADJUST) {
		gcl_work_mode = SCANOCR_GCL_WORK_MODE_ADJUST;
	} else if (mode == OCR_SVR_GCS_WORK_MODE_ONLINE) {
		gcl_work_mode = SCANOCR_GCL_WORK_MODE_ONLINE;
	} else if (mode == OCR_SVR_GCS_WORK_MODE_DEBUG || mode == OCR_SVR_GCS_WORK_MODE_TEST) {
		gcl_work_mode = SCANOCR_GCL_WORK_MODE_DEBUG;
	} else if (mode == OCR_SVR_GCS_WORK_MODE_AGEING) {
		gcl_work_mode = SCANOCR_GCL_WORK_MODE_AGEING;
	} else {
		return -GCL_ERR_INVALID_ARG;
	}
	s_work_mode = mode;
	return scanocr_gcl_set_work_mode(gcl_work_mode);
}

ocr_svc_gcs_work_mode_e ocr_service_gcs_get_work_mode(void)
{
	return s_work_mode;
}

int ocr_service_gcs_start_scan(void)
{
	int ret = 0;

	extern void break_debug_trans_and_wait_done(void);
	break_debug_trans_and_wait_done();

	if (s_focus_idx >= 0) {
		ret = focus_mgr_acquire(s_focus_idx);
		if (ret != 0) {
			LOG_ERR("Get focus failed, ret: %d", ret);
			return -GCL_ERR_INVALID_STATE;
		}
	}
	
	ret = scanocr_gcl_scan_start();
	if (ret != GCL_OK) {
		if (s_focus_idx >= 0) {
			focus_mgr_release(s_focus_idx);
		}
		return ret;
	}
	if (s_ocr_svc_handle.config.scan_status_led) {
		gpio_pin_set_dt(s_ocr_svc_handle.config.scan_status_led, 1);
	}

	s_ocr_scan_status = OCR_STATUS_SCANING;

	k_work_submit_to_queue(&ocr_svc_workq, &ocr_status_work.ocr_started_work);

	return GCL_OK;
}

int ocr_service_gcs_stop_scan(void)
{
	camera_hardinfo_t hardinfo;

	int ret = scanocr_gcl_scan_stop();
	if ((s_focus_idx >= 0) && (s_work_mode == OCR_SVR_GCS_WORK_MODE_ADJUST || s_work_mode == OCR_SVR_GCS_WORK_MODE_ONLINE)) {
		focus_mgr_release(s_focus_idx);
	}
	if (ret != GCL_OK) {
		return ret;
	}

	ret = k_sem_take(&sensor_stop_sem, K_MSEC(100));
	if(ret != 0){
		LOG_WRN("sensor stop timeout");
	}

	if (s_ocr_svc_handle.config.scan_status_led) {
		gpio_pin_set_dt(s_ocr_svc_handle.config.scan_status_led, 0);
	}
	if(s_work_mode == OCR_SVR_GCS_WORK_MODE_ADJUST) {
		//TODO 临界区保护
		camera_get_param_info(&hardinfo);
		if(0 != memcmp(&hardinfo,&s_ocr_svc_handle.camera_param,sizeof(camera_hardinfo_t))){
			camera_save_param_info(&s_ocr_svc_handle.camera_param);
		}
		else{
			LOG_INF("Adjust hard info is match with storage.");
		}
	}


	s_ocr_scan_status = OCR_STATUS_IDLE;
	return GCL_OK;
}

int ocr_service_gcs_runtime_params_verification(void)
{
	camera_hardinfo_t info;

	camera_get_param_info(&info);
	if (0 != memcmp(&info, &s_ocr_svc_handle.camera_param, sizeof(camera_hardinfo_t))) {
		return -GCL_ERR_INVALID_STATE;
	}
	return GCL_OK;
}

int ocr_service_gcs_set_hand_mode(uint8_t hand)
{
	int ret = GCL_OK;

	if(s_ocr_scan_status == OCR_STATUS_SCANING){
		LOG_WRN("Not in scanning status(s_ocr_scan_status %d)", s_ocr_scan_status);
		return GCL_ERR_INVALID_STATE;
	} else {
		ret = scanocr_gcl_set_handmode(hand);
		if (ret != GCL_OK) {
			LOG_WRN("set hand mode failed, ret: %d, hand mode will work in next scan",
				ret);
			return ret;
		}
	}

	if(hand != s_ocr_svc_handle.camera_param.handmode){
		s_ocr_svc_handle.camera_param.handmode = hand;

		camera_save_param_info(&s_ocr_svc_handle.camera_param);
	}

	return ret;
}

int ocr_service_gcs_set_xy_shift(bool abs, int16_t x_shift, int16_t y_shift)
{
	int ret = 0;

	if(!(s_work_mode == OCR_SVR_GCS_WORK_MODE_ADJUST && s_ocr_scan_status == OCR_STATUS_SCANING)) {
		LOG_WRN("Not in adjust mode or scaning status(s_work_mode %d; s_ocr_scan_status %d)", s_work_mode, s_ocr_scan_status);
		return -GCL_ERR_NOT_SUPPORTED;
	}

	ret = scanocr_gcl_set_xy_shift(abs, x_shift, y_shift);
	if (ret != 0) {
		return ret;
	}

	ret = k_sem_take(&adjust_done_sem, K_SECONDS(MAX_TIMEOUT_SEC));
	if (ret != 0) {
		return -GCL_ERR_TIMEOUT;
	}
	return 0;
}

int ocr_service_gcs_get_xy_shift(bool abs, int16_t *x_shift, int16_t *y_shift)
{
	*x_shift = s_ocr_svc_handle.camera_param.x_shift;
	*y_shift = s_ocr_svc_handle.camera_param.y_shift;
	return 0;
}

int ocr_service_gcs_set_image_brightness(uint16_t value)
{
	if(!(s_work_mode == OCR_SVR_GCS_WORK_MODE_ADJUST && s_ocr_scan_status == OCR_STATUS_SCANING)) {
		LOG_WRN("Not in adjust mode or scaning status(s_work_mode %d; s_ocr_scan_status %d)", s_work_mode, s_ocr_scan_status);
		return -GCL_ERR_NOT_SUPPORTED;
	}

	int ret = scanocr_gcl_set_image_brightness(value);
	if (ret != GCL_OK) {
		return ret;
	}

	s_ocr_svc_handle.camera_param.brightness = value;

	return GCL_OK;
}

uint16_t ocr_service_gcs_get_image_brightness(void)
{
	return s_ocr_svc_handle.camera_param.brightness;
}

int ocr_service_gcs_set_debug_ack(ocr_svc_gcs_frame_type_e type)
{
	int ret = 0;
	ret = scanocr_gcl_debug_ack(type);
	if (ret != 0) {
		return ret;
	}
	return GCL_OK;
}

int ocr_service_gcs_add_status_callback(ocr_svc_gcs_work_mode_e mode, ocr_svc_gcs_status_cb_t callback, void *arg)
{
	OCR_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	ocr_status_cb_t *status_cb_obj = gcl_heap_caps_malloc(sizeof(ocr_status_cb_t), GCL_HEAP_MALLOC_SRAM);
	OCR_SVR_CHECK(status_cb_obj != NULL, -GCL_ERR_NO_MEM);
	status_cb_obj->callback = callback;
	status_cb_obj->arg = arg;
	ret = add_cb_to_list(mode, status_cb_obj, callback, OCR_STATUS);
	if (ret != GCL_OK) {
		gcl_heap_free(status_cb_obj);
		return ret;
	}
	return GCL_OK;
}

int ocr_service_gcs_remove_status_callback(ocr_svc_gcs_status_cb_t callback)
{
	OCR_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return remove_cb_from_list(callback);
}

int ocr_service_gcs_add_frame_callback(ocr_svc_gcs_work_mode_e mode, ocr_svc_gcs_frame_type_e frame_type, ocr_svc_gcs_frame_cb_t callback, void *arg)
{
	OCR_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	ocr_frame_cb_t *frame_cb_obj = gcl_heap_caps_malloc(sizeof(ocr_frame_cb_t), GCL_HEAP_MALLOC_SRAM);
	OCR_SVR_CHECK(frame_cb_obj != NULL, -GCL_ERR_NO_MEM);
	frame_cb_obj->frame_type = frame_type;
	frame_cb_obj->callback = callback;
	frame_cb_obj->arg = arg;
	ret = add_cb_to_list(mode, frame_cb_obj, callback, IMG_FRAME);
	if (ret != GCL_OK) {
		gcl_heap_free(frame_cb_obj);
		return ret;
	}
	return GCL_OK;
}

int ocr_service_gcs_remove_frame_callback(ocr_svc_gcs_frame_cb_t callback)
{
	OCR_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return remove_cb_from_list(callback);
}

int ocr_service_gcs_add_result_callback(ocr_svc_gcs_work_mode_e mode, ocr_svc_gcs_result_cb_t callback, void *arg)
{
	OCR_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	ocr_result_cb_t *result_cb_obj = gcl_heap_caps_malloc(sizeof(ocr_result_cb_t), GCL_HEAP_MALLOC_SRAM);
	OCR_SVR_CHECK(result_cb_obj != NULL, -GCL_ERR_NO_MEM);
	result_cb_obj->callback = callback;
	result_cb_obj->arg = arg;

	ret = add_cb_to_list(mode, result_cb_obj, callback, OCR_RESULT);
	if (ret != GCL_OK) {
		gcl_heap_free(result_cb_obj);
		return ret;
	}
	return GCL_OK;
}

int ocr_service_gcs_remove_result_callback(ocr_svc_gcs_result_cb_t callback)
{
	OCR_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return remove_cb_from_list(callback);
}

static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{
	int ret = 0;
	if (event == FOCUS_MGR_EVENT_LOSE_FOCUS && index == s_focus_idx) {
		LOG_INF("lose focus, abort ocr");
		k_sem_reset(&abort_done_sem);
		scanocr_gcl_abort();
		ret = k_sem_take(&abort_done_sem, K_SECONDS(1));
		if (ret != 0) {
			LOG_ERR("abort timeout");
		}
	}
}

int ocr_service_gcs_enable_focus_mgr(uint8_t index)
{
    s_focus_idx = index;
    m_focus_mgr_event_listener.item_index = s_focus_idx;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;

	focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
    return 0;
}

static int ocr_svc_works_init(void)
{
	k_work_queue_init(&ocr_svc_workq);
	k_work_queue_start(&ocr_svc_workq, ocr_svc_workq_stack_area,
			   K_THREAD_STACK_SIZEOF(ocr_svc_workq_stack_area), 5, NULL);
	k_thread_name_set(&ocr_svc_workq.thread, "ocr_svc_workq");
	k_work_init(&s_result_info.work, result_evt_work_handler);
	k_work_init(&ocr_status_work.ocr_started_work, ocr_started_work_handler);
	k_work_init(&ocr_status_work.ocr_finished_work, ocr_finished_work_handler);
	k_work_init(&ocr_status_work.ocr_canceled_work, ocr_canceled_work_handler);
	k_work_init(&ocr_status_work.ocr_camera_init_error_work, ocr_camera_init_error_work_handler);
	k_work_init(&ocr_status_work.ocr_camera_parse_error_work, ocr_camera_parse_error_work_handler);
	return 0;
}

SYS_INIT(ocr_svc_works_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
