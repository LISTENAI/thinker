/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/device.h>
#include <zephyr/logging/log.h>
#include <zephyr/kernel.h>
LOG_MODULE_REGISTER(xtts_gcl, CONFIG_LOG_DEFAULT_LEVEL);
#include "gcl_cb_list.h"
#include "errno_gcp.h"
#include "gcl_heap.h"
#include "comm_service.h"
#include "csk6_cm33/include/cache.h"
#include "ic_stream.h"
#include "rpc_client.h"
#include "ic_message.h"
#include "xtts_cmd_evt.h"
#include "xtts_gcl.h"
#include "xtts_stream.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TEXT_LEN   (1024)
#define INIT_EVENT_BIT BIT(0)

static struct k_work_q xtts_workq;
static struct k_work xtts_start_handler_work;
static struct k_work xtts_cancel_handler_work;
static struct k_work xtts_finish_handler_work;
static struct k_work xtts_pause_handler_work;
static struct k_work xtts_resume_handler_work;
static K_THREAD_STACK_DEFINE(xtts_workq_stack_area, 2048);
static K_SEM_DEFINE(xtts_stop_sem, 0, 1);
static K_SEM_DEFINE(xtts_end_sem, 0, 1);
static K_SEM_DEFINE(xtts_stream_thread_stop_sem, 0, 1);
static K_THREAD_STACK_DEFINE(tts_stream_stack, 4096);
static struct k_thread tts_stream_thread;
static k_tid_t xtts_stream_tid = NULL;
static K_EVENT_DEFINE(init_event)

	static bool is_init = false;
static bool is_running = false;
static bool is_stopping = false;
static XttsStream *s_xtts_stream = NULL;
static uint8_t *tts_text = NULL;
static gcl_cb_list_t s_cb_list = NULL;
static xtts_gcl_event_cb_t s_stream_cb = NULL;

static void xtts_start_handler(struct k_work *item)
{
	int ret = k_event_wait(&init_event, INIT_EVENT_BIT, false, K_NO_WAIT);
	if (ret & INIT_EVENT_BIT) {
		gcl_cb_event_dispatch_nodata(s_cb_list, XTTS_GCL_EVT_STARTED);
	}
}

static void xtts_end_handler(struct k_work *item)
{
	int ret = k_event_wait(&init_event, INIT_EVENT_BIT, false, K_NO_WAIT);
	if (ret & INIT_EVENT_BIT) {
		gcl_cb_event_dispatch_nodata(s_cb_list, XTTS_GCL_EVT_FINISHED);
	}
}
static void xtts_pause_handler(struct k_work *item)
{
	int ret = k_event_wait(&init_event, INIT_EVENT_BIT, false, K_NO_WAIT);
	if (ret & INIT_EVENT_BIT) {
		gcl_cb_event_dispatch_nodata(s_cb_list, XTTS_GCL_EVT_PAUSED);
	}
}
static void xtts_resume_handler(struct k_work *item)
{
	int ret = k_event_wait(&init_event, INIT_EVENT_BIT, false, K_NO_WAIT);
	if (ret & INIT_EVENT_BIT) {
		gcl_cb_event_dispatch_nodata(s_cb_list, XTTS_GCL_EVT_RESUMED);
	}
}

static void xtts_cancel_handler(struct k_work *item)
{
	int ret = k_event_wait(&init_event, INIT_EVENT_BIT, false, K_NO_WAIT);
	if (ret & INIT_EVENT_BIT) {
		gcl_cb_event_dispatch_nodata(s_cb_list, XTTS_GCL_EVT_CANCELED);
	}
}

static void urpc_xtts_evt_handler(uint8_t *frame)
{
	xtts_cp_event_t xtts_cp_evt = frame[0];
	xtts_cp_evt_status_e xtts_state = frame[1];
	switch (xtts_cp_evt) {
	case XTTS_EVT_GEN_STATE: {
		if (xtts_state == XTTS_EVT_STATUS_GEN_START) {
			k_work_submit_to_queue(&xtts_workq, &xtts_start_handler_work);
		} else if (xtts_state == XTTS_EVT_STATUS_GEN_STOP) {
			is_running = false;
			is_stopping = false;
			k_sem_give(&xtts_stop_sem);
			k_sem_reset(&xtts_end_sem);
			k_work_submit_to_queue(&xtts_workq, &xtts_cancel_handler_work);
		} else if (xtts_state == XTTS_EVT_STATUS_GEN_END) {
			k_sem_give(&xtts_end_sem);
			if (is_stopping)
				break;
			k_work_submit_to_queue(&xtts_workq, &xtts_finish_handler_work);
			is_running = false;
		} else  if(xtts_state == XTTS_EVT_STATUS_PAUSED){
			k_work_submit_to_queue(&xtts_workq, &xtts_pause_handler_work);
		} else  if(xtts_state == XTTS_EVT_STATUS_RESUMED){
			// 如果是在取消过程中收到恢复事件，则认为TTS已经停止
			if (is_stopping) {
				is_running = false;
				is_stopping = false;
				k_sem_give(&xtts_stop_sem);
				k_sem_reset(&xtts_end_sem);
				k_work_submit_to_queue(&xtts_workq, &xtts_cancel_handler_work);
			} else {
				k_work_submit_to_queue(&xtts_workq, &xtts_resume_handler_work);
			}
		}
	} break;
	default:
		break;
	}
}

static void xtts_stream_monitor(void *param, void *param2, void *param3)
{
	int ret;
	void *xttsPCMFrame = NULL;
	int frameType = 0;
	s_xtts_stream = XttsStream_ctor();
	__ASSERT_NO_MSG(s_xtts_stream);
	XttsStream_register(s_xtts_stream, NULL, 0);
	XttsStream_open(s_xtts_stream);
	while (1) {
		ret = k_event_wait(&init_event, INIT_EVENT_BIT, false, K_FOREVER);
		if (ret != INIT_EVENT_BIT) {
			continue;
		}
		ret = XttsStream_Consumer_acquireFrame(s_xtts_stream, &xttsPCMFrame, &frameType);
		switch (frameType) {
		case XTTSSTREAM_FRAMETYPE_BEGIN_OF_STREAM: {
			// do nothing
		} break;
		case XTTSSTREAM_FRAMETYPE_NORMAL: {
			int bytes_write = ret;
			// FIXME: arg is NULL, which is a hard code
			if(s_stream_cb){
				s_stream_cb(XTTS_GCL_EVT_DATA, xttsPCMFrame, bytes_write, NULL);
			}
		} break;
		case XTTSSTREAM_FRAMETYPE_END_OF_STREAM: {
			// do nothing
		} break;
		default:
			__ASSERT(0, "%s", __FUNCTION__);
			break;
		}
		ret = XttsStream_Consumer_releaseFrame(s_xtts_stream, xttsPCMFrame);
		__ASSERT(XTTSSTREAM_OK == ret, "%s", __FUNCTION__);
	}
	XttsStream_close(s_xtts_stream);
	s_xtts_stream = NULL;
}

static int xtts_play_set_work_mode(bool play_en)
{
	uint8_t payload[2] = {0};
	payload[0] = XTTS_CMD_PLAY_MODE_SET;
	payload[1] = play_en;
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, payload,
				     sizeof(payload) / sizeof(payload[0]));
	return 0;
}

static int xtts_request(const char *text, int text_len)
{
	uint8_t payload[9] = {0};
	payload[0] = XTTS_CMD_AUDIO_GEN_START;
	memcpy(tts_text, text, text_len);
	tts_text[text_len] = '\0';
	LOG_INF("tts_text: addr: %s, len: %d", tts_text, text_len);
	void *addr = (void *)tts_text;
	write_u32((uint8_t *)&payload[1], (uint32_t)addr);
	write_u32((uint8_t *)&payload[5], text_len);
	dcache_clean_range((unsigned long)tts_text, (unsigned long)(tts_text + text_len));
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, payload,
				     sizeof(payload) / sizeof(payload[0]));
	return 0;
}

static int xtts_set_speed(int speed)
{
	uint8_t payload[5];
	payload[0] = XTTS_CMD_AUDIO_GEN_SPEED_SET;
	memcpy(&payload[1], &speed, sizeof(int));
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, payload, sizeof(payload) / sizeof(payload[0]));
	return 0;
}

static int urpc_client_xtts_cb(ic_message_handle_info_t *handle_info, ic_message_msg_info_t *msg_info)
{
	(void)handle_info;
	urpc_xtts_evt_handler((uint8_t *)msg_info->msg);

	return 0;
}

int xtts_gcl_init(xtts_gcl_init_config_t *config)
{
	int ret = 0;
	if (is_init != false) {
		return -GCL_ERR_INVALID_STATE;
	}
	s_cb_list = gcl_cb_list_create();
	if (s_cb_list == NULL) {
		return -GCL_ERR_NO_MEM;
	}

	tts_text = gcl_heap_caps_malloc(MAX_TEXT_LEN, GCL_HEAP_MALLOC_PSRAM);
	__ASSERT_NO_MSG(tts_text);
	if (tts_text == NULL) {
		ret = -GCL_ERR_NO_MEM;
		goto __cleanup;
	}

	comm_service_init();

	ic_message_register_by_id(IC_MESSAGE_ID_TTS, urpc_client_xtts_cb, NULL);

	xtts_stream_tid = k_thread_create(&tts_stream_thread, tts_stream_stack,
					  K_THREAD_STACK_SIZEOF(tts_stream_stack),
					  xtts_stream_monitor, NULL, NULL, NULL, 10, 0, K_NO_WAIT);
	k_thread_name_set(xtts_stream_tid, "tts_stream_thread");
	__ASSERT_NO_MSG(xtts_stream_tid);
	is_init = true;
	k_event_set(&init_event, INIT_EVENT_BIT);
	return 0;

__cleanup:
	if (s_cb_list) {
		gcl_cb_list_delete(s_cb_list);
		s_cb_list = NULL;
	}
	return ret;
}

int xtts_gcl_start(xtts_gcl_start_config_t *config)
{
	if (config->text_string == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}
	int str_len = strlen(config->text_string);
	if (str_len > MAX_TEXT_LEN) {
		LOG_ERR("tts text len:%d > max:%d", str_len, MAX_TEXT_LEN);
		return -GCL_ERR_INVALID_SIZE;
	}
	int ret = 0;
	if (is_running) {
		ret = -GCL_ERR_INVALID_STATE; /* Double start */
		goto __err;
	}
	is_running = true;
	k_sem_reset(&xtts_stop_sem);
	k_sem_reset(&xtts_end_sem);
	xtts_set_speed(config->speed);
	xtts_play_set_work_mode(config->play_en);
	xtts_request(config->text_string, str_len);
	return 0;

__err:
	return ret;
}
int xtts_gcl_pause(void)
{
	int ret = 0;
	if (!is_running) {
		LOG_INF("xtts is not running");
		ret = -GCL_ERR_INVALID_STATE; /* Double start */
		return ret;
	}
	uint8_t payload = XTTS_CMD_AUDIO_GEN_PAUSE;
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, &payload, 1);
	return 0;
}

int xtts_gcl_resume(void)
{
	int ret = 0;
	if (!is_running) {
		ret = -GCL_ERR_INVALID_STATE; /* Double start */
		return ret;
	}
	uint8_t payload = XTTS_CMD_AUDIO_GEN_RESUME;
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, &payload, 1);
	return 0;
}
int xtts_gcl_set_coding(xtts_coding_e cod)
{
	int ret = 0;
	if (!is_init) {
		ret = -GCL_ERR_INVALID_STATE; /* 未初始化 */
		return ret;
	}
	
	uint8_t payload[2] = {0};
	payload[0] = XTTS_CMD_SET_CODING;
	payload[1] = cod;
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, &payload, 2);
	return 0;
}

int xtts_gcl_cancel(void)
{
	is_stopping = true;
	uint8_t payload = XTTS_CMD_AUDIO_GEN_STOP;
	ic_message_msg_send_by_id(IC_MESSAGE_ID_TTS, IC_MESSAGE_MSG_TYPE_CMD, &payload, 1);
	return 0;
}

int xtts_gcl_add_callback(xtts_gcl_event_e events, xtts_gcl_event_cb_t callback, void *arg)
{
	if (callback == NULL && events == 0) {
		return -GCL_ERR_INVALID_ARG;
	}
	int ret = 0;

	if(events & XTTS_GCL_EVT_DATA){
		s_stream_cb = callback;
	}

	ret = gcl_cb_list_add_callback(s_cb_list, events, (gcl_event_cb_t)callback, arg);
	return ret;
}

int xtts_gcl_remove_callback(xtts_gcl_event_cb_t callback)
{
	if (callback == NULL) {
		return -GCL_ERR_INVALID_ARG;
	}
	int ret = 0;

	if(s_stream_cb == callback){
		s_stream_cb = NULL;
	}

	ret = gcl_cb_list_remove_callback(s_cb_list, (gcl_event_cb_t)callback);
	return 0;
}

void xtts_gcl_deinit(void)
{
	int ret = 0;
	s_stream_cb = NULL;
	k_event_set(&init_event, 0);
	k_thread_abort(xtts_stream_tid);
	k_thread_join(xtts_stream_tid, K_FOREVER);
	k_work_cancel(&xtts_start_handler_work);
	k_work_cancel(&xtts_finish_handler_work);
	k_work_cancel(&xtts_cancel_handler_work);
	k_work_cancel(&xtts_pause_handler_work);
	k_work_cancel(&xtts_resume_handler_work);
	if (is_init != true) {
		return;
	}

	if (is_running) {
		ret = xtts_gcl_cancel();
		__ASSERT(ret == 0, "xtts gcl cancel failed");
	}
	gcl_cb_list_delete(s_cb_list);
	s_cb_list = NULL;

	gcl_heap_free(tts_text);
	tts_text = NULL;

	is_init = false;
	is_running = false;
}

int xtts_gcl_set_play_volume(unsigned short volume)
{
	if(volume > XTTS_GCL_PLAY_VOLUME_MAX){
		LOG_ERR("xtts gcl play volume %d > Max %d, do nothing", volume, XTTS_GCL_PLAY_VOLUME_MAX);
		return -GCL_ERR_INVALID_ARG;
	}

	ap2cp_play_set_dac_volumn((uint8_t)volume);
	return GCL_OK;
}

static int xtts_works_init(void)
{
	k_work_queue_init(&xtts_workq);
	k_work_queue_start(&xtts_workq, xtts_workq_stack_area,
			   K_THREAD_STACK_SIZEOF(xtts_workq_stack_area), 5, NULL);
	k_work_init(&xtts_start_handler_work, xtts_start_handler);
	k_work_init(&xtts_finish_handler_work, xtts_end_handler);
	k_work_init(&xtts_cancel_handler_work, xtts_cancel_handler);
	k_work_init(&xtts_pause_handler_work, xtts_pause_handler);
	k_work_init(&xtts_resume_handler_work, xtts_resume_handler);
	return 0;
}

SYS_INIT(xtts_works_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
