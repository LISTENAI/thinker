#include "service_manager.h"
#include "autoconf.h"
#include "venus_log.h"
#include "ic_message.h"

#ifdef CONFIG_SCANSERVICE
#include "scan_device.h"
#include "scan_service.h"
#include "algo_ocr.h"
#endif

// #include "app_utils.h"
// #include "scan_device.h"
#ifdef CONFIG_XTTS
#include "xtts_service.h"
#include "xtts_algo.h"
#endif


#include "res_app.h"

#ifdef CONFIG_PREFETCH_MANAGER
#include "res_manager.h"
#include "res_load_flow_manager.h"
#endif

#include "component.h"
#include "comp_mem.h"

#ifndef BIT
#define BIT(NB)				    (1<<(NB))
#endif

#define EVT_SYS_RDY 	        BIT(0)
#define EVT_A2C_RDY 	        BIT(1)
#define EVT_C2A_RDY 	        BIT(2)
#define EVT_RPC_RDY 	        BIT(3)
#define EVT_ACCOMM_RDY 	        BIT(4)
#define EVT_ALGO_RDY   	        BIT(5)
#define EVT_SCAN_SERVICE_RDY 	BIT(6)

#define EVT_RDY_MASK (EVT_A2C_RDY | EVT_C2A_RDY | EVT_RPC_RDY  | EVT_ACCOMM_RDY | EVT_ALGO_RDY | EVT_SCAN_SERVICE_RDY)
#define EVT_ALL_MASK			BITS(6, 0)

#define EN_ALGO_PROC_TASK  (0)

XOS_MSGQ_ALLOC(g_service_queue, 16, sizeof(ctrl_msg_t));
static XosMutex mtx_wk_status;

#define REUSE_SHARED_OFFSET (CONFIG_COMPONENT_MEM_SIZE / 2)
#define OCR_TEMP_PSRAM_SIZE (734 * 1024)

#define OCR_PERMANENT_PSRAM_SIZE (102 * 1024)

#define SCREEN_MAX_HEIGHT 380

#if (OCR_TEMP_PSRAM_SIZE + OCR_PERMANENT_PSRAM_SIZE > REUSE_SHARED_OFFSET)
#error "the execution space of OCR algo isn't enough!"
#endif
#define CUTLINE_PSRAM_SIZE (175 * 1024)
#define SCREEN_RESERVED_SPACE  (128)
#define CUTLINE_MAX_WIDTH  5200

static uint8_t cutline_psram_space[CUTLINE_PSRAM_SIZE];

service_status_e work_service_status(service_status_e new)
{
	static volatile service_status_e status;
	xos_mutex_lock(&mtx_wk_status);
	service_status_e old = status;
	if (e_service_state_fetchinit < new &&new < e_service_state_max) {
		status = new;
	}
	if (new != 0) {
		CLOGI("new:%d, old:%d\n", new, old);
	}

	xos_mutex_unlock(&mtx_wk_status);
	return old;
}

int scan_switch_request(ctrl_msg_t msg, uint32_t tick)
{
	int ret = xos_msgq_put(g_service_queue, (uint32_t *)&msg);
	if (XOS_OK != ret) {
		CLOGE("g_service_queue put fail, ret: %d", ret);
		// OS_checkStats();
	}
	return ret;
}

void service_manager_queue_init(void)
{
	xos_msgq_create(g_service_queue, 16, sizeof(ctrl_msg_t), 0);
}

typedef int (*service_state_callback_t)(uint32_t evt, void *datas, void *userdata);

static int algo_ocr_get_resource(uint32_t *out_addr, uint32_t *out_size)
{
	int ret = 0;
	uint32_t res_ram_addr, res_size;

#if (CONFIG_OCR_RESOURCE_IN_NAND)
	ret = res_load_flow_manager_fetch_res_by_type(RES_LOAD_FLOW_MANAGER_RES_TYPE_OCR,
						      &res_ram_addr, &res_size);
	if (ret != 0) {
		CLOGE("res_manager fetch failed or aborted,ret: %d", ret);
		return -1;
	}
	*out_addr = res_ram_addr;
	*out_size = res_size;
#elif (CONFIG_OCR_RESOURCE_IN_NOR_FLASH)

	item_desc_t *item = res_item_by_id(e_resid_cv_ocr);
	*out_addr = RESADDR(item, uint32_t);
	*out_size = RESSIZE(item);
#endif

	return ret;
}

#ifdef CONFIG_SCANSERVICE
static int service_manager_ocr_state_handle(uint32_t evt, void *datas, void *userdata)
{
	int err = 0;

	switch (evt)
	{
	case SCANSERVICE_STATUS_OCR_FINISHED:
#if CONFIG_PREFETCH_MANAGER
		res_load_flow_manager_release(RES_LOAD_FLOW_MANAGER_RES_INDEX_0);
		res_load_flow_manager_prefetch_res(RES_LOAD_FLOW_MANAGER_RES_INDEX_1);
#endif
		break;
	case SCANSERVICE_STATUS_DEBUG_MODE_CUTLINE_FINISHED:
#if CONFIG_PREFETCH_MANAGER
		res_manager_release(OCR_TOTAL);
#endif
		break;
	case SCANSERVICE_STATUS_IDLE:
		work_service_status(e_service_state_idle);
		break;
	case SCANSERVICE_STATUS_START:
		work_service_status(e_service_state_ocr);
		break;
	case SCANSERVICE_STATUS_OCR_ABORT:
#if CONFIG_PREFETCH_MANAGER
		res_load_flow_manager_release_res_by_type(RES_LOAD_FLOW_MANAGER_RES_TYPE_OCR);
#endif
		break;
	case SCANSERVICE_STATUS_OCR_ALGO_INIT: {
		struct algo_cv_ocr_init_info *init_info = (struct algo_cv_ocr_init_info *)datas;

		init_info->psram_buf = comp_mem_alloc_by_id(COMP_DRIVER_TYPE_OCR, CONFIG_COMPONENT_MEM_SIZE);
		init_info->psram_buf_size = CONFIG_COMPONENT_MEM_SIZE;

		lscor_init_param_t *params = init_info->param;
		params->ram_addr = (int8_t *)RAM_ADDR;
		params->ram_total = TOTAL_RAMSIZE;
		params->psram_addr = (int8_t *)(init_info->psram_buf + REUSE_SHARED_OFFSET);
		params->psram_total = OCR_PERMANENT_PSRAM_SIZE;
		params->temp_ram_addr =
			(int8_t *)(init_info->psram_buf + REUSE_SHARED_OFFSET + OCR_PERMANENT_PSRAM_SIZE);
		params->temp_ram_total = OCR_TEMP_PSRAM_SIZE;

		err = algo_ocr_get_resource((uint32_t *)&params->res_addr, &params->res_size);
		if (err) {
			CLOGE("algo_ocr_get_resource failed or aborted,ret: %d", err);
		}
	} break;
	case SCANSERVICE_STATUS_CUTLINE_ALGO_INIT: {
		struct algo_cv_cutline_init_info *init_info = datas;

		init_info->psram_buf = comp_mem_alloc_by_id(COMP_DRIVER_TYPE_OCR, CONFIG_COMPONENT_MEM_SIZE);
		init_info->psram_buf_size = CONFIG_COMPONENT_MEM_SIZE;

		init_info->cutline_max_width = CUTLINE_MAX_WIDTH;

		cutline_init_param *params = init_info->param;
		params->ram_addr = NULL;
		params->ram_total = 0;
		params->psram_addr = (u32_t *)cutline_psram_space;
		params->psram_total = CUTLINE_PSRAM_SIZE;
		params->temp_ram_addr = (u32_t *)RAM_ADDR;
		params->temp_ram_total = TOTAL_RAMSIZE;

#if USE_FALSH_RES
		item_desc_t *item = res_item_by_id(e_resid_cv_cutline);
		params->res_addr = (u32_t *)RESADDR(item, void *);
		params->res_size = RESSIZE(item);
		CLOGI("cutline res size:%d, addr: 0x%x", RESSIZE(item), RESADDR(item, void *));
#else
		params->res_addr = (u32_t *)mlp_cutline_castor_resource;
		params->res_size = mlp_cutline_castor_reslen;
#endif
	} break;
	case SCANSERVICE_STATUS_ISTITCH_ALGO_INIT: {
		struct algo_cv_istitch_init_info *init_info = datas;

		init_info->psram_buf = comp_mem_alloc_by_id(COMP_DRIVER_TYPE_OCR, CONFIG_COMPONENT_MEM_SIZE);
		init_info->psram_buf_size = CONFIG_COMPONENT_MEM_SIZE;

		init_info->screen_max_height = SCREEN_MAX_HEIGHT;
		init_info->screen_max_width =
			(CONFIG_COMPONENT_MEM_SIZE / init_info->screen_max_height) -
			SCREEN_RESERVED_SPACE;

		TIStitchInitParam *params = init_info->param;
		params->RamAddr = (uint8_t *)RAM_ADDR;
		params->RamTotal = RAMSIZE;
		params->PSRamAddr = NULL;
		params->PSRamTotal = 0;
		params->TempRamAddr = (uint8_t *)(RAM_ADDR + RAMSIZE);
		params->TempRamTotal = TEMPSIZE;

	} break;
	case SCANSERVICE_STATUS_OCR_ALGO_FINISHED:
#if CONFIG_PREFETCH_MANAGER
		res_load_flow_manager_release_res_by_type(RES_LOAD_FLOW_MANAGER_RES_TYPE_OCR);
#endif
		break;
	default:
		break;
	}

	return err;
}
#endif

#if CONFIG_XTTS
static int service_manager_xtts_state_handle(uint32_t evt, void *datas, void *userdata)
{
	int err = 0;

	switch (evt) {
	case XTTSSERVICE_STATUS_START:
		work_service_status(e_service_state_xtts);
		break;
	case XTTSSERVICE_STATUS_IDLE:
		work_service_status(e_service_state_idle);
		break;
	case XTTSSERVICE_STATUS_ALGO_UNINIT:
#if CONFIG_PREFETCH_MANAGER
		res_load_flow_manager_release_res_by_type(RES_LOAD_FLOW_MANAGER_RES_TYPE_TTS);
#endif
		break;
	case XTTSSERVICE_STATUS_ALGO_RES_LOAD_WAIT:
#if (CONFIG_XTTS_RESOURCE_IN_NOR_FLASH)
	{
#ifndef CONFIG_PREFETCH_MANAGER
		struct xtts_algo_evt_info *info = (struct xtts_algo_evt_info *)datas;
		item_desc_t *item = res_item_by_id(e_resid_xtts_rear_dat);

		extern uint8_t res_manager_buf[];
		memcpy(res_manager_buf, (char *)RESADDR(item, void *), RESSIZE(item));

		info->ram_addr = (uint32_t)&res_manager_buf[0];
		info->size = RESSIZE(item);
#endif
	}
#else
	{
		struct xtts_algo_evt_info *info = (struct xtts_algo_evt_info *)datas;
		err = res_load_flow_manager_fetch_res_by_type(RES_LOAD_FLOW_MANAGER_RES_TYPE_TTS, &info->ram_addr, &info->size);
	}
#endif
		break;
	case XTTSSERVICE_STATUS_ALGO_PCM_END:
#if CONFIG_PREFETCH_MANAGER
		if (res_load_flow_manager_get_mode() ==
		    RES_LOAD_FLOW_MANAGER_MODE_OCR_TTS_TRANSLATE) {
			res_load_flow_manager_prefetch_res(RES_LOAD_FLOW_MANAGER_RES_INDEX_2);
		} else if (res_load_flow_manager_get_mode() ==
			   RES_LOAD_FLOW_MANAGER_MODE_OCR_TRANSLATE_TTS) {
			res_load_flow_manager_prefetch_res(RES_LOAD_FLOW_MANAGER_RES_INDEX_0);
		}
#endif
		break;
	case XTTSSERVICE_STATUS_ALGO_INIT: {
		struct xtts_algo_init_info *init_info = (struct xtts_algo_init_info *)datas;
		init_info->tts_heap = comp_mem_alloc_by_id(COMP_DRIVER_TYPE_OCR, CONFIG_COMPONENT_MEM_SIZE);
		init_info->tts_heap_size = CONFIG_COMPONENT_MEM_SIZE;

		item_desc_t *item = res_item_by_id(e_resid_xtts_role_irf);
		init_info->role_irf = (void *)(item->item_addr + 0x68000000);
		init_info->role_irf_size = item->item_len;

		item = res_item_by_id(e_resid_xtts_cncn_fornt);
		init_info->cncn_fornt = (void *)(item->item_addr +0x68000000);
		init_info->cncn_fornt_size = item->item_len;
	}
		break;
	case XTTSSERVICE_STATUS_ALGO_EXIT:
#if CONFIG_PREFETCH_MANAGER
		res_load_flow_manager_release_res_by_type(RES_LOAD_FLOW_MANAGER_RES_TYPE_TTS);
#endif
		break;
	default:
		break;
	}

	return err;
}
#endif

static service_state_callback_t service_state_handles[] = {
#ifdef CONFIG_SCANSERVICE
	[IC_MESSAGE_ID_OCR] = service_manager_ocr_state_handle,
#endif

#ifdef CONFIG_XTTS
	[IC_MESSAGE_ID_TTS] = service_manager_xtts_state_handle,
#endif
};

int service_manager_each_service_callback(uint32_t id, uint32_t evt, void *datas, void *userdata)
{
	TRACE("service_manager_each_service_callback, id=%d, evt=%d", id, evt);
	if (id >= sizeof(service_state_handles) / sizeof(service_state_handles[0])) {
		CLOGE("Invalid service id:%d", id);
		return -1;
	}

	return service_state_handles[id](evt, datas, userdata);
}

void service_manager_each_service_state_callback_init()
{
#ifdef CONFIG_SCANSERVICE
	extern void scanservice_state_callback_set(int (*cb)(uint32_t, uint32_t, void *, void *));
	scanservice_state_callback_set(service_manager_each_service_callback);
#endif

#ifdef CONFIG_XTTS
	extern void xttsservice_state_callback_set(int (*cb)(uint32_t, uint32_t, void *, void *));
	xttsservice_state_callback_set(service_manager_each_service_callback);
#endif
}

// TODO: 最简测试用例, 后续增加更多接口的使用, 扩展更多测试用例
// extern XosSem ocr_copy_sem;
int32_t service_manager_task(void *arg, int32_t unused)
{
	int32_t ret = -1;
	ctrl_msg_t msg;

	ret = xos_mutex_create(&mtx_wk_status, XOS_MUTEX_WAIT_PRIORITY, 0);
	if (ret != XOS_OK) {
		CLOGE("trans ins mutex create fail");
		return -1;
	}

	work_service_status(e_service_state_idle);

	CLOGI("enter service_manager_task");

#if CONFIG_COMPONENT_OCR
	xos_event_set_and_wait(arg, EVT_SCAN_SERVICE_RDY, EVT_SYS_RDY);
#endif
	CLOGI("EVT_SCAN_SERVICE_RDY");

	service_manager_each_service_state_callback_init();

	while (XOS_OK == xos_msgq_get(g_service_queue, (uint32_t *)&msg)) {
		switch (msg.msg) {
		case e_service_scan_step: {
			#if CONFIG_SCANSERVICE
			if (msg.param) {
				work_service_status(e_service_state_ocr);
				camera_device_ctrl(true, CAM_LED_BUTTION_CTRL);
			} else {
				camera_device_ctrl(false, CAM_LED_BUTTION_CTRL);
				camera_led_ctrl(false, CAM_LED_BUTTION_CTRL);
			}
			#endif //#if CONFIG_SCANSERVICE
			break;
		}
		case e_service_urpc_scan_step: {
			#if CONFIG_SCANSERVICE
			if (msg.param) {
				extern uint8_t scanservice_is_debug_mode(void);
				if (!scanservice_is_debug_mode()) {
#if CONFIG_PREFETCH_MANAGER
					res_manager_release_all();
					res_manager_prefetch(OCR_TOTAL);
#endif
				}
				work_service_status(e_service_state_ocr);
				camera_device_ctrl(true, CAM_LED_AP2CP_CTRL);
			} else {
				camera_device_ctrl(false, CAM_LED_AP2CP_CTRL);
			}
			#endif //#if CONFIG_SCANSERVICE
			break;
		}
#if (CONFIG_XTTS)
		case e_service_xtts_step: {
			if (e_service_state_idle ==
			    work_service_status(e_service_state_fetchinit)) {
				work_service_status(e_service_state_xtts);
				XttsAlgo_start();
				XttsService_doTTS((uint8_t *)msg.param, msg.param2);
			} else {
				xtts_service_synth_status_evt_notify(e_xtts_synth_end);
				CLOGE("service not idle:%d",
				      work_service_status(e_service_state_fetchinit));
			}
			break;
		}
		case e_service_xtts_stop_step: {
			XttsAlgo_exit(1);
			break;
		}
#endif //#if (CONFIG_XTTS)
		default:
			CLOGE("%s, %d", __FUNCTION__, __LINE__);
			break;
		}
	}

	return 0;
}
