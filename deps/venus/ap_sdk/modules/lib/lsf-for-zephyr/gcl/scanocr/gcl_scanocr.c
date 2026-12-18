#include <zephyr/kernel.h>
#include <zephyr/cache.h>

#include "scanocr_gcl.h"
#include "gcl_heap.h"
#include "errno_gcp.h"
#include "gcl_cb_list.h"
#include "ic_message.h"
#include "urpc_api.h"
#include "rpc_client.h"
#include "ic_stream.h"
#include "ic_proxy.h"
#include "gcl_scanocr_stream.h"
#include "gcl_sensor.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcl_scanocr, CONFIG_LOG_DEFAULT_LEVEL);

//TODO: 需统一放到ic_message.h中
typedef enum
{
	e_cmd_system_set = 0x01, // system set
	// scan pen
	e_cmd_scan_work_mode = 0x50,
	e_cmd_scan_set_para = 0x51,
	e_cmd_dict_size_query = 0x52, // system version query
	e_cmd_scan_tts_text = 0x53,
	e_cmd_scan_tts_auth_code = 0x54,
	e_cmd_manual_adjust_info = 0x55,
	e_cmd_manual_adjust_abs_info = 0x56,
	e_cmd_scan_translation_text = 0x57,
	e_cmd_scan_translation_result = 0x58,
	e_cmd_scan_ocr_result = 0x59,
	e_cmd_scan_camera_ctrl = 0x5A,
	e_cmd_scan_led_ctrl = 0x5B,
	e_cmd_sensor_set_handmode = 0x5C,
    e_cmd_sensor_adjust_info = 0x5D,
    e_cmd_sensor_stop_done = 0x5E,
	e_ap2cp_cmd_scan_ocr_abort = 0x5F,
	e_cp2ap_scan_button_irq = 0x60,
	e_ap2cp_cmd_xtts_stop = 0x61,
	e_ap2cp_cmd_trans_stop = 0x62,
    e_cp2ap_notify_ocr_aborted = 0x63,
	e_ap2cp_cmd_tts_vol_set = 0x64,
    e_cp2ap_scan_debug_info = 0x65,
	e_ap2cp_cmd_sensor_init_result = 0x66,
    e_ap2cp_cmd_image_brightness = 0x67,
	e_cmd_proto_version = 0xFE, // uart proto version
	e_cmd_heart_beat = 0xFF     // heart beat
} recv_cmd_type_e;

typedef struct {
    scanocr_gcl_config_t config;    
    gcl_cb_list_t cb_list;
    k_tid_t stream_data_tid;
    struct k_thread stream_data_thread;
} scanocr_gcl_handle_t;

static scanocr_gcl_handle_t *g_scanocr_gcl_handle = NULL;

K_THREAD_STACK_DEFINE(stream_data_thread_stack, CONFIG_GCL_SCANOCR_STREAM_THREAD_STACK_SIZE);

int scanocr_gcl_set_work_mode(scanocr_gcl_work_mode_e mode);

static void _client_ocr_cmd_handler(uint8_t *frame)
{
    switch (frame[0]){
            case e_cmd_scan_ocr_result:{
                void *txt_addr = (void *)read_u32((uint8_t *)(&(frame[1])));
                uint32_t txt_len = read_u32((uint8_t *)(&(frame[5])));
                sys_cache_data_invd_range((void *)txt_addr, txt_len + 1024);
                

                LOG_INF("ocr result len %d, txt %s\n", txt_len, (char*)txt_addr);

                gcl_cb_event_dispatch(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_OCR_RESULT, 
                                        txt_addr, txt_len);

                break;
            }
            case e_cmd_sensor_adjust_info:{
                scanocr_gcl_adjust_info_t _info;
                memcpy(&_info, &frame[1], sizeof(scanocr_gcl_adjust_info_t));

                LOG_INF("adjust info abs %d x %d y %d h %d w %d\n", _info.abs_flags, _info.x_shift, 
                            _info.y_shift, _info.height, _info.width);

                gcl_cb_event_dispatch(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_ADJUST_INFO, 
                                        (void *)&_info, sizeof(scanocr_gcl_adjust_info_t));

                break;
            }
            case e_cmd_sensor_stop_done:{
                LOG_INF("sensor stopped\n");
                gcl_cb_event_dispatch_nodata(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_SENSOR_STOP);
                break;
            }
            case e_cp2ap_notify_ocr_aborted:
                LOG_INF("received cp notify. ocr aborted\n");
                gcl_cb_event_dispatch_nodata(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_OCR_ABORT);
                break;
            case e_ap2cp_cmd_sensor_init_result: {
                uint8_t result = frame[1];
                LOG_INF("sensor init result:%d\n", result);

                gcl_cb_event_dispatch(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_INIT_RESULT, 
                                        (void *)&result, sizeof(uint8_t));
            }
            break;
            
            case e_cp2ap_scan_debug_info:{
                scanocr_gcl_debug_info_t _info;
                LOG_DBG("sizeof(scanocr_gcl_debug_info_t) %d", sizeof(scanocr_gcl_debug_info_t));
                memcpy(&_info, &frame[1], sizeof(scanocr_gcl_debug_info_t));
                LOG_HEXDUMP_DBG(&frame[1], 7, "playload info");
                LOG_HEXDUMP_DBG(&_info, 7, "debug info");
                LOG_DBG("scan debug info addr %p type %d", _info.image_addr, _info.image_type);

                gcl_cb_event_dispatch(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_DEBUG_INFO, 
                                        (void *)&_info, sizeof(scanocr_gcl_debug_info_t));
                break;
            }        
            default:
                break;
    }
}

static int32_t urpc_client_orc_cb(ic_message_handle_info_t *handle_info, ic_message_msg_info_t* msg_info)
{
    (void)handle_info;

    _client_ocr_cmd_handler((uint8_t *)msg_info->msg);

	return 0;    
}


//目前固定每帧数据长度为23040
#define VCAPTURE_STREAM_FRAME_SIZE	(23040)
static void _scanocr_stream_thread(void* arg)
{
	int ret;
	int frameType;
	void *frame = NULL;
	int frameSeq = 0;

	while(1){
		ret = ocr_stream_acquire_frame(&frame);
		if(ret != 0){
			LOG_ERR("ocr_stream_acquire_frame falid !\n");
		}

		ocr_stream_check_frametype(frame, &frameType);

		switch (frameType)
		{
			case SCANSTREAM_FRAMETYPE_BEGIN_OF_STREAM:
				LOG_DBG("begin of stream");
				gcl_cb_event_dispatch_nodata(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_STREAM_START);
				break;
			case SCANSTREAM_FRAMETYPE_NORMAL:
				++frameSeq;
                gcl_cb_event_dispatch(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_STREAM_DATA, 
                                        (void *)frame, VCAPTURE_STREAM_FRAME_SIZE);
				break;
			case SCANSTREAM_FRAMETYPE_END_OF_STREAM:
				LOG_DBG("end of stream");
				gcl_cb_event_dispatch_nodata(g_scanocr_gcl_handle->cb_list, SCANOCR_GCL_EVENT_STREAM_END);
				frameSeq=0;
				break;
			default:
				LOG_ERR("[%s %d] err frametype !\n", __FUNCTION__, __LINE__);
				break;
		}

		ret = ocr_stream_release_frame(frame);
		if(ret != 0){
			LOG_ERR("ocr_stream_release_frame !\n");
		}
	}
}

int scanocr_gcl_init(scanocr_gcl_config_t *config)
{
    if(g_scanocr_gcl_handle != NULL){
        LOG_WRN("scanocr gcl Already initialized \n");
        return -GCL_ERR_INVALID_STATE;
    }

    if(config == NULL){
        LOG_ERR("Invalid parameter \n");
        return -GCL_ERR_INVALID_ARG;
    }

    g_scanocr_gcl_handle = gcl_heap_malloc(sizeof(scanocr_gcl_handle_t));
    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("Failed to allocate memory \n");
        return -GCL_ERR_NO_MEM;
    }

    g_scanocr_gcl_handle->cb_list = gcl_cb_list_create();
    if(g_scanocr_gcl_handle->cb_list == NULL){
        LOG_ERR("Failed to create callback list \n");
        gcl_heap_free(g_scanocr_gcl_handle);
        g_scanocr_gcl_handle = NULL;
        return -GCL_ERR_NO_MEM;
    }

    g_scanocr_gcl_handle->stream_data_tid = k_thread_create(&g_scanocr_gcl_handle->stream_data_thread, stream_data_thread_stack, 
                        K_THREAD_STACK_SIZEOF(stream_data_thread_stack),(k_thread_entry_t)_scanocr_stream_thread,NULL, NULL, NULL, CONFIG_GCL_SCANOCR_STREAM_THREAD_PRIORITY, K_USER, K_MSEC(100));
    if(g_scanocr_gcl_handle->stream_data_tid == NULL){
        LOG_ERR("Failed to create thread \n");
        gcl_cb_list_delete(g_scanocr_gcl_handle->cb_list);
        gcl_heap_free(g_scanocr_gcl_handle);
        g_scanocr_gcl_handle = NULL;
        return -GCL_ERR_NO_MEM;
    }
    k_thread_name_set(g_scanocr_gcl_handle->stream_data_tid,"_scanocr_stream_thread");

    memcpy(&g_scanocr_gcl_handle->config, config, sizeof(scanocr_gcl_config_t));

    ic_message_register_by_id(IC_MESSAGE_ID_OCR, urpc_client_orc_cb, NULL);

    /* 确保CP侧ic_message已注册 */
    uint8_t timeout_ms = 50;

    while(--timeout_ms){
        uint8_t ret = ic_message_remote_is_connected(IC_MESSAGE_ID_OCR);
        if(ret != 0){
            break;
        }
        k_msleep(1);
    }

    if(0 == timeout_ms){
        LOG_ERR("ocr service ic_message not registered \n");
        return -GCL_ERR_TIMEOUT;
    }else{
        LOG_INF("wait for ocr service ic_message registered ok %d(ms)\n", (50 - timeout_ms));
    }

    ocr_stream_init();
    scanocr_gcl_set_work_mode(config->mode);

    return GCL_OK;
}

int scanocr_gcl_set_xy_shift(bool abs, int16_t x_shift, int16_t y_shift)
{
    scanocr_gcl_adjust_info_t _info;
    uint8_t payload[10];

    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    LOG_INF("[%s] abs:%d, x_shift:%d, y_shift:%d \n", __FUNCTION__, abs, x_shift, y_shift);

    memset(&_info, 0, sizeof(scanocr_gcl_adjust_info_t));
    _info.abs_flags = abs ? 0 : 1;
    _info.x_shift = x_shift;
    _info.y_shift = y_shift;
    //未使用
    _info.height = 0;
    _info.width = 0;

    payload[0] = e_cmd_sensor_adjust_info;
    memcpy(&payload[1], &_info, sizeof(scanocr_gcl_adjust_info_t));

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, sizeof(payload));
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int scanocr_gcl_set_work_mode(scanocr_gcl_work_mode_e mode)
{
    uint8_t payload[2];

    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    payload[0] = e_cmd_scan_work_mode;
    payload[1] = (uint8_t)mode;

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, 2);
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int scanocr_gcl_scan_start(void)
{
    uint8_t payload[2];
    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    payload[0] = e_cmd_scan_camera_ctrl;
    payload[1] = 1;

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, 2);
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int scanocr_gcl_scan_stop(void)
{
    uint8_t payload[2];
    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    payload[0] = e_cmd_scan_camera_ctrl;
    payload[1] = 0;

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, 2);
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int scanocr_gcl_debug_ack(int type)
{
    uint8_t payload[2];

    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    payload[0] = e_cp2ap_scan_debug_info;
    payload[1] = type;

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, 2);
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int scanocr_gcl_abort(void)
{
    int ret = 0;
    uint8_t payload;
    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }
    payload = e_ap2cp_cmd_scan_ocr_abort;

    LOG_INF("send cmd , abort ocr");
    ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, &payload, 1);
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int32_t scanocr_gcl_set_image_brightness(uint16_t value)
{
    uint8_t payload[10];

    typedef struct {
        int16_t err;    /* it is only used for cp to respond to ap, 0 means no err. */
        uint16_t value; /* brightness value */
    } __attribute__((packed)) brightness_t;

    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    value = value > SENSOR_BRIGTHNESS_MAX ? SENSOR_BRIGTHNESS_MAX : value;

    LOG_INF("[%s] brightness value = %d", __func__, value);

    payload[0] = e_ap2cp_cmd_image_brightness;
    brightness_t *brightness = (brightness_t *)&payload[1];
    brightness->err = 0;
    brightness->value = value;

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, sizeof(payload));
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return 0;
}

int scanocr_gcl_set_handmode(uint8_t hand)
{
    uint8_t payload[2];

    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    LOG_INF("[%s] hand = %d", __func__, hand);

    payload[0] = e_cmd_sensor_set_handmode;
    payload[1] = hand;

    int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_OCR, IC_MESSAGE_MSG_TYPE_CMD, payload, 2);
    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return GCL_OK;
}

int scanocr_gcl_add_callback(uint32_t event, scanocr_gcl_callback_t callback, void *user)
{
    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    return gcl_cb_list_add_callback(g_scanocr_gcl_handle->cb_list, event, callback, user);
}

int scanocr_gcl_remove_callback(scanocr_gcl_callback_t callback)
{
    if(g_scanocr_gcl_handle == NULL){
        LOG_ERR("[%s]Not initialized \n", __FUNCTION__);
        return -GCL_ERR_INVALID_STATE;
    }

    return gcl_cb_list_remove_callback(g_scanocr_gcl_handle->cb_list, callback);
}

void scanocr_gcl_deinit(void)
{
    __ASSERT(g_scanocr_gcl_handle != 0, "Not initialized! \n");

    gcl_cb_list_delete(g_scanocr_gcl_handle->cb_list);

    gcl_heap_free(g_scanocr_gcl_handle);
    g_scanocr_gcl_handle = NULL;
}
