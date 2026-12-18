#include "focus_mgr.h"
#include "errno_gcp.h"
#include "gcl_heap.h"
#include "xtts_gcl.h"
#include "xtts_service_gcs.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(xtts_service_gcs, CONFIG_LOG_DEFAULT_LEVEL);

#define XTTS_SVR_CHECK(cond, ret_val)                                                 \
	({                                                                                \
		if (!(cond)) {                                                                \
			LOG_ERR("%s:%d Check failed", __FUNCTION__, __LINE__);                    \
			return (ret_val);                                                         \
		}                                                                             \
	})

#define XTTS_SPEED_MIN	  -32768         /* slowest voice speed */
#define XTTS_SPEED_NORMAL 0              /* normal voice speed (default) */
#define XTTS_SPEED_MAX	  +32767         /* fastest voice speed */

#define	XTTS_REQ_MAX_TIMEOUT	CONFIG_XTTS_REQ_MAX_TIMEOUT

static K_SEM_DEFINE(xtts_cancel_sem, 0, 1);
static K_MUTEX_DEFINE(xtts_svc_mutex);
static int s_focus_idx = -1;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;
static sys_slist_t s_cb_list;
static bool s_play_en = false;
static int s_speed = XTTS_SPEED_NORMAL;
static bool pause_en = false;

typedef enum {
	CB_FRAME,
	CB_EVENT,
} cb_obj_type_t;

typedef struct {
	sys_snode_t node;
	union {
		void *cb_fn;
		xtts_svc_gcs_event_cb_t event_cb;
		xtts_svc_gcs_frame_cb_t frame_cb;
	} un;
	cb_obj_type_t cb_obj_type;
	void *arg;
} xtts_cb_list_item_t;

static void *find_cb_from_list(void *cb_fn)
{
	sys_slist_t *list = &s_cb_list;
	xtts_cb_list_item_t *item, *tmp;
	k_mutex_lock(&xtts_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		if (item->un.cb_fn == cb_fn) {
			k_mutex_unlock(&xtts_svc_mutex);
			return item;
		}
	}
	k_mutex_unlock(&xtts_svc_mutex);
	return NULL;
}

static int add_cb_to_list(void *cb_fn, void *arg, cb_obj_type_t cb_obj_type)
{
	if (find_cb_from_list(cb_fn) != NULL) {
		return -GCL_ERR_INVALID_ARG;
	}
	xtts_cb_list_item_t *new_item =
		gcl_heap_caps_malloc(sizeof(xtts_cb_list_item_t), GCL_HEAP_MALLOC_SRAM);
	if (!new_item) {
		return -GCL_ERR_NO_MEM;
	}
	new_item->un.cb_fn = cb_fn;
	new_item->arg = arg;
	new_item->cb_obj_type = cb_obj_type;
	k_mutex_lock(&xtts_svc_mutex, K_FOREVER);
	sys_slist_prepend(&s_cb_list, &new_item->node);
	k_mutex_unlock(&xtts_svc_mutex);
	return GCL_OK;
}

static void find_and_dispatch_frame_cb(xtts_svc_gcs_frame_t *frame)
{
	sys_slist_t *list = &s_cb_list;
	xtts_cb_list_item_t *item, *tmp;

	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		if (item->cb_obj_type == CB_FRAME) {
			item->un.frame_cb(frame, item->arg);
		}
	}
}

static void find_and_dispatch_event_cb(xtts_svc_gcs_event_e event)
{
	sys_slist_t *list = &s_cb_list;
	xtts_cb_list_item_t *item, *tmp;
	k_mutex_lock(&xtts_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		if (item->cb_obj_type == CB_EVENT) {
			item->un.event_cb(event, item->arg);
		}
	}
	k_mutex_unlock(&xtts_svc_mutex);
}

static int remove_cb_from_list(void *cb_fn)
{
	xtts_cb_list_item_t *rm_item = NULL;
	k_mutex_lock(&xtts_svc_mutex, K_FOREVER);
	rm_item = find_cb_from_list(cb_fn);
	if (rm_item == NULL) {
		k_mutex_unlock(&xtts_svc_mutex);
		return -GCL_ERR_NOT_FOUND;
	}
	sys_slist_t *list = &s_cb_list;
	sys_slist_find_and_remove(list, &rm_item->node);
	k_mutex_unlock(&xtts_svc_mutex);
	gcl_heap_free(rm_item);
	return GCL_OK;
}

static void clean_all_cb(void)
{
	sys_slist_t *list = &s_cb_list;
	xtts_cb_list_item_t *item, *tmp;

	k_mutex_lock(&xtts_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		sys_slist_find_and_remove(list, &item->node);
		gcl_heap_free(item);
	}
	k_mutex_unlock(&xtts_svc_mutex);
}

static void xtts_event_handler(xtts_gcl_event_e event, void *data, int data_len, void *arg)
{
	xtts_svc_gcs_event_e gcs_event;
	switch (event) {
	case XTTS_GCL_EVT_STARTED:
		gcs_event = XTTS_SVC_EVT_SCAN_STARTED;
		break;
	case XTTS_GCL_EVT_FINISHED:
		if (s_focus_idx >= 0) {
			focus_mgr_release(s_focus_idx);
		}
		pause_en = false;
		gcs_event = XTTS_SVC_EVT_SCAN_FINISHED;
		break;
	case XTTS_GCL_EVT_CANCELED:
		if (s_focus_idx >= 0) {
			focus_mgr_release(s_focus_idx);
		}
		k_sem_give(&xtts_cancel_sem);
		pause_en = false;
		gcs_event = XTTS_SVC_EVT_SCAN_CANCELED;
		break;
	case XTTS_GCL_EVT_PAUSED:
		if (s_focus_idx >= 0) {
			focus_mgr_release(s_focus_idx);
		}
		gcs_event = XTTS_SVC_EVT_SCAN_PAUSED;
		break;
	case XTTS_GCL_EVT_RESUMED:
		if (s_focus_idx >= 0) {
			focus_mgr_acquire(s_focus_idx);
		}
		gcs_event = XTTS_SVC_EVT_SCAN_RESUMED;
		break;
	
	default:
		LOG_ERR("err event, %x\n", event);
		return;
	}
	find_and_dispatch_event_cb(gcs_event);
}

static void xtts_data_handler(xtts_gcl_event_e event, void *data, int data_len, void *arg)
{
	if (event != XTTS_GCL_EVT_DATA) {
		LOG_ERR("err event, %x\n", event);
		return;
	}
	xtts_svc_gcs_frame_t frame = {
		.data = data,
		.size = data_len,
	};
	find_and_dispatch_frame_cb(&frame);
}

int xtts_service_gcs_init(void)
{
	int ret = 0;
	xtts_gcl_init_config_t init_config = {0};
	ret = xtts_gcl_init(&init_config);
	if (ret != GCL_OK) {
		return ret;
	}
	uint32_t events = XTTS_GCL_EVT_STARTED | XTTS_GCL_EVT_FINISHED | XTTS_GCL_EVT_CANCELED |XTTS_GCL_EVT_PAUSED |XTTS_GCL_EVT_RESUMED;
	ret = xtts_gcl_add_callback(events, xtts_event_handler, NULL);
	ret = xtts_gcl_add_callback(XTTS_GCL_EVT_DATA, xtts_data_handler, NULL);
	if (ret != GCL_OK) {
		xtts_gcl_deinit();
		return ret;
	}
	sys_slist_init(&s_cb_list);
	return ret;
}

void xtts_service_gcs_deinit(void)
{
	if (s_focus_idx >= 0) {
		s_focus_idx = -1;
		focus_mgr_remove_event_listener(&m_focus_mgr_event_listener);
	}
	clean_all_cb();
	xtts_gcl_deinit();
}

int xtts_service_gcs_start(const char *text_string)
{
	XTTS_SVR_CHECK(text_string != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	if(pause_en == true){
		LOG_INF(" XTTS is paused, can not start");
		return -GCL_ERR_INVALID_STATE;
	}
	if (s_focus_idx >= 0) {
		ret = focus_mgr_acquire(s_focus_idx);
		if (ret != 0) {
			LOG_ERR("Get focus failed");
			return -GCL_ERR_INVALID_ARG;
		}
	}
	xtts_gcl_start_config_t start_config = {
		.play_en = s_play_en,
		.speed = s_speed,
		.text_string = text_string,
	};
	ret = xtts_gcl_start(&start_config);
	return ret;
}

int xtts_service_gcs_pause(void)
{
	int ret = 0;
	ret = xtts_gcl_pause();
	if (ret != GCL_OK) {
		return ret;
	}
	pause_en = true;
	return GCL_OK;
}
int xtts_service_gcs_resume(void)
{
	int ret = 0;
	ret = xtts_gcl_resume();
	if (ret != GCL_OK) {
		return ret;
	}
	pause_en = false;
	return GCL_OK;
}
int xtts_service_gcs_set_coding(xtts_gcs_coding_e coding)
{
	int ret = xtts_gcl_set_coding(coding);
	if (ret != GCL_OK) {
		return ret;
	}
	return GCL_OK;
}

int xtts_service_gcs_cancel(void)
{
	int ret = xtts_gcl_cancel();
	if (ret != GCL_OK) {
		return ret;
	}
	find_and_dispatch_event_cb(XTTS_SVC_EVT_SCAN_CANCEL_STARTED);
	ret = k_sem_take(&xtts_cancel_sem, K_SECONDS(XTTS_REQ_MAX_TIMEOUT));
	if (ret != 0) {
		__ASSERT(ret == 0, "xtts cancel request timeout, ret: %d",ret);
		return GCL_ERR_TIMEOUT;
	}
	pause_en = false;
	return GCL_OK;
}

void xtts_service_gcs_play_enable(bool en)
{
	s_play_en = en;
}

int xtts_service_gcs_set_play_volume(uint16_t volume)
{
	if(volume > XTTS_GCL_PLAY_VOLUME_MAX){
		LOG_ERR("xtts gcs set volume %d > max %d do nothing", volume, XTTS_GCL_PLAY_VOLUME_MAX);
		return -GCL_ERR_INVALID_ARG;
	}

	xtts_gcl_set_play_volume(volume);
	return GCL_OK;
}

int xtts_service_gcs_set_speed(int speed)
{
	XTTS_SVR_CHECK(speed >= XTTS_SPEED_MIN && speed <= XTTS_SPEED_MAX, -GCL_ERR_INVALID_ARG);

	s_speed = speed;
	return 0;
}

int xtts_service_gcs_add_event_callback(xtts_svc_gcs_event_cb_t callback, void *arg)
{
	XTTS_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	ret = add_cb_to_list(callback, arg, CB_EVENT);
	if (ret != GCL_OK) {
		remove_cb_from_list(callback);
		return ret;
	}
	return ret;
}

int xtts_service_gcs_remove_event_callback(xtts_svc_gcs_event_cb_t callback)
{
	XTTS_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return remove_cb_from_list(callback);
}

int xtts_service_gcs_add_frame_callback(xtts_svc_gcs_frame_cb_t callback, void *arg)
{
	XTTS_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	ret = add_cb_to_list(callback, arg, CB_FRAME);
	if (ret != GCL_OK) {
		remove_cb_from_list(callback);
		return ret;
	}
	return ret;
}

int xtts_service_gcs_remove_frame_callback(xtts_svc_gcs_frame_cb_t callback)
{
	XTTS_SVR_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return remove_cb_from_list(callback);
}

static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{
	if (event == FOCUS_MGR_EVENT_LOSE_FOCUS && index == s_focus_idx) {
		xtts_service_gcs_cancel();
	}
}

int xtts_service_gcs_enable_focus_mgr(uint8_t index)
{
	s_focus_idx = index;
	m_focus_mgr_event_listener.item_index = s_focus_idx;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;

	focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
	return 0;
}
