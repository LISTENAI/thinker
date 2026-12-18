/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "errno_gcp.h"
#include "gcl_heap.h"
#include "gcs_wakeup_service.h"
#include "wakeup_gcl.h"
#include "zephyr/logging/log.h"

#include <zephyr/kernel.h>
LOG_MODULE_REGISTER(gcs_wakeup_service, CONFIG_LOG_DEFAULT_LEVEL);

#define RETURN_VAL_IF_TRUE(ret_val, cond)                                       \
	({                                                                          \
		if ((cond)) {                                                           \
			return (ret_val);                                                   \
		}                                                                       \
	})

#define RETURN_IF_TRUE(cond)                                                    \
	({                                                                          \
		if ((cond)) {                                                           \
			return;                                                             \
		}                                                                       \
	})

#define SET_RET_AND_GOTO_OUT_IF_TRUE(ret_val, cond)                             \
	({                                                                          \
		if ((cond)) {                                                           \
			ret = ret_val;                                                      \
			goto out;                                                           \
		}                                                                       \
	})

#define GCS_WAKEUP_EVENT_PRIORITY   CONFIG_GCS_WAKEUP_SERVICE_EVENT_PRIORITY
#define GCS_WAKEUP_EVENT_STACK_SIZE CONFIG_GCS_WAKEUP_SERVICE_EVENT_STACK_SIZE

typedef enum {
	GCS_WAKEUP_STATUS_UNINIT = 0,
	GCS_WAKEUP_STATUS_INIT,
	GCS_WAKEUP_STATUS_RUNNING,
	GCS_WAKEUP_STATUS_STREAM_PAUSE,
} gcs_wakeup_status_e;

typedef enum {
	GCS_WAKEUP_EVENT_ALGO_RLT = 0,
	GCS_WAKEUP_EVENT_STREAM_UPDATE,
} wakeup_gcs_event_e;

typedef struct {
	wakeup_gcs_event_e event;
	uint16_t len;
	void *data;
} __attribute__((packed)) wakeup_gcs_msg_t;

K_MSGQ_DEFINE(gcs_wakeup_msgq, sizeof(wakeup_gcs_msg_t), 10, 4);

static K_THREAD_STACK_DEFINE(event_stack, GCS_WAKEUP_EVENT_STACK_SIZE);
static struct k_thread gcs_wakeup_event_thread;
static k_tid_t event_kid;

typedef struct {
	gcs_wakeup_status_e state;
	wakeup_service_gcs_params_t params;
	uint8_t *stream_data;
	uint8_t *alg_rlt;
	uint8_t debug_mode;
} __attribute__((packed)) wakeup_gcs_handle_t;

static wakeup_service_gcs_stream_data_cb m_stream_data_cb;
static wakeup_service_gcs_rlt_cb m_alg_rlt_cb;
static K_SEM_DEFINE(m_sem_wait_engine_stop, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_pause, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_mode_changed, 0, 1);

static K_MUTEX_DEFINE(wakeup_mutex);

static wakeup_gcs_handle_t wakeup_handle = {
	.state = GCS_WAKEUP_STATUS_UNINIT,
	.params.mic_gain_a_val = 36,
	.params.mic_gain_d_val = 0,
	.params.ref_gain_val = 1,
};

static void wakeup_gcl_event_cb(uint32_t event, void *event_data, uint32_t event_data_len,
				void *priv)
{
	int ret;
	uint8_t *pdata;
	wakeup_gcs_msg_t msg;

	if (WAKEUP_CB_EVENT_ENGINE_STARTED == event) {

	} else if (WAKEUP_CB_EVENT_ENGINE_STOPED == event) {
		k_sem_give(&m_sem_wait_engine_stop);
	} else if (WAKEUP_CB_EVENT_ENGINE_PAUSED == event) {
		k_sem_give(&m_sem_wait_engine_pause);
	} else if (WAKEUP_CB_EVENT_ENGINE_MODE_CHANGED == event) {
		k_sem_give(&m_sem_wait_engine_mode_changed);
	} else if (WAKEUP_CB_EVENT_ALGO_RLT == event) {
		pdata = (uint8_t *)event_data;
		msg.data = gcl_heap_caps_malloc(event_data_len,
						GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
		if (msg.data == NULL) {
			LOG_ERR("gcl_heap_caps_malloc alg_rlt failed");
			return;
		} else {
			memcpy(msg.data, pdata, event_data_len);
		}
		msg.event = GCS_WAKEUP_EVENT_ALGO_RLT;
		msg.len = event_data_len;
		ret = k_msgq_put(&gcs_wakeup_msgq, &msg, K_NO_WAIT);
		if (0 != ret) {
			LOG_ERR("GCS_WAKEUP_EVENT_ALGO_RLT msg put err, ret:%d", ret);
			gcl_heap_free(msg.data);
		}
	} else if (WAKEUP_CB_EVENT_STREAM_UPDATE == event) {
		pdata = (uint8_t *)event_data;
		msg.data = gcl_heap_caps_malloc(event_data_len,
						GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
		if (msg.data == NULL) {
			LOG_ERR("gcl_heap_caps_malloc stream_data failed");
			return;
		} else {
			memcpy(msg.data, pdata, event_data_len);
		}
		msg.event = GCS_WAKEUP_EVENT_STREAM_UPDATE;
		msg.len = event_data_len;
		ret = k_msgq_put(&gcs_wakeup_msgq, &msg, K_NO_WAIT);
		if (0 != ret) {
			LOG_ERR("GCS_WAKEUP_EVENT_STREAM_UPDATE msg put err, ret:%d", ret);
			gcl_heap_free(msg.data);
		}
	}
}

static void init_callback(void)
{
	int ret = 0;

	uint32_t event = WAKEUP_CB_EVENT_ENGINE_STARTED | WAKEUP_CB_EVENT_ENGINE_STOPED |
			 WAKEUP_CB_EVENT_ALGO_RLT | WAKEUP_CB_EVENT_STREAM_UPDATE |
			 WAKEUP_CB_EVENT_ENGINE_PAUSED | WAKEUP_CB_EVENT_ENGINE_MODE_CHANGED;
	ret = wakeup_gcl_add_callback(event, wakeup_gcl_event_cb, NULL);
}

static void gcs_event_wakeup_algo_rlt_process(wakeup_gcs_msg_t msg)
{
	if (m_alg_rlt_cb != NULL) {
		m_alg_rlt_cb(msg.data, msg.len);
	}

	gcl_heap_free(msg.data);
}

static void gcs_event_wakeup_stream_update_process(wakeup_gcs_msg_t msg)
{
	if (m_stream_data_cb != NULL) {
		m_stream_data_cb(msg.data, msg.len);
	}

	gcl_heap_free(msg.data);
}

static void gcs_wakeup_event_process(void *param, void *param2, void *param3)
{
	wakeup_gcs_msg_t msg;

	while (1) {
		if (0 < k_msgq_get(&gcs_wakeup_msgq, &msg, K_FOREVER)) {
			continue;
		}
		switch (msg.event) {
		case GCS_WAKEUP_EVENT_ALGO_RLT:
			gcs_event_wakeup_algo_rlt_process(msg);
			break;
		case GCS_WAKEUP_EVENT_STREAM_UPDATE:
			gcs_event_wakeup_stream_update_process(msg);
			break;
		default:
			break;
		}
	}
}

int wakeup_service_gcs_init(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	if (wakeup_handle.state != GCS_WAKEUP_STATUS_UNINIT) {
		k_mutex_unlock(&wakeup_mutex);
		return -GCL_ERR_INVALID_STATE;
	}

	int ret = 0;

	ret = wakeup_gcl_init();
	if (ret != GCL_OK) {
		LOG_ERR("wakeup_gcl_init failed");
		k_mutex_unlock(&wakeup_mutex);
		return ret;
	}

	wakeup_gcl_set_mic_gain(0, MIC_BMP_LEFT | MIC_BMP_RIGHT,
				wakeup_handle.params.mic_gain_a_val, 0,
				wakeup_handle.params.mic_gain_a_val, 0);
	wakeup_gcl_set_ref_gain(MIC_BMP_LEFT | MIC_BMP_RIGHT, wakeup_handle.params.ref_gain_val,
				wakeup_handle.params.ref_gain_val,
				wakeup_handle.params.ref_gain_val,
				wakeup_handle.params.ref_gain_val);

	init_callback();

	event_kid = k_thread_create(&gcs_wakeup_event_thread, event_stack,
				    K_THREAD_STACK_SIZEOF(event_stack), gcs_wakeup_event_process,
				    NULL, NULL, NULL, GCS_WAKEUP_EVENT_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(event_kid, "gcs_wakeup_event_thread");

	wakeup_handle.state = GCS_WAKEUP_STATUS_INIT;
	k_mutex_unlock(&wakeup_mutex);
	return ret;
}

void wakeup_service_gcs_deinit(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	wakeup_gcl_remove_callback(wakeup_gcl_event_cb);
	wakeup_gcl_deinit();

	k_thread_abort(event_kid);
	k_thread_join(event_kid, K_FOREVER);
	wakeup_handle.state = GCS_WAKEUP_STATUS_UNINIT;
	k_mutex_unlock(&wakeup_mutex);
}

int wakeup_service_gcs_params_set(wakeup_service_gcs_params_t *params)
{
	memcpy(&wakeup_handle.params, params, sizeof(wakeup_service_gcs_params_t));

	return 0;
}

int wakeup_service_gcs_params_get(wakeup_service_gcs_params_t *params)
{
	memcpy(params, &wakeup_handle.params, sizeof(wakeup_service_gcs_params_t));

	return 0;
}

int wakeup_service_gcs_start(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	if (wakeup_handle.state != GCS_WAKEUP_STATUS_INIT) {
		k_mutex_unlock(&wakeup_mutex);
		return -GCL_ERR_INVALID_STATE;
	}

	wakeup_gcl_prepare();
	wakeup_gcl_engine_start();
	wakeup_handle.state = GCS_WAKEUP_STATUS_RUNNING;
	k_mutex_unlock(&wakeup_mutex);
	return GCL_OK;
}

int wakeup_service_gcs_stop(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	if (wakeup_handle.state < GCS_WAKEUP_STATUS_RUNNING) {
		k_mutex_unlock(&wakeup_mutex);
		return -GCL_ERR_INVALID_STATE;
	}

	int ret = 0;
	wakeup_handle.state = GCS_WAKEUP_STATUS_INIT;

	wakeup_gcl_engine_stop();
	ret = k_sem_take(&m_sem_wait_engine_stop, K_MSEC(2000));
	if (ret != 0) {
		LOG_ERR("wakeup_service_gcs_stop failed");
	}
	k_mutex_unlock(&wakeup_mutex);
	return ret;
}

int wakeup_service_gcs_stream_pause(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	if (wakeup_handle.state != GCS_WAKEUP_STATUS_RUNNING) {
		k_mutex_unlock(&wakeup_mutex);
		return -GCL_ERR_INVALID_STATE;
	}

	wakeup_handle.state = GCS_WAKEUP_STATUS_STREAM_PAUSE;
	wakeup_gcl_stream_pause();

	k_sem_take(&m_sem_wait_engine_pause, K_FOREVER);
	k_mutex_unlock(&wakeup_mutex);
	return GCL_OK;
}

int wakeup_service_gcs_stream_resume(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	if (wakeup_handle.state != GCS_WAKEUP_STATUS_STREAM_PAUSE) {
		k_mutex_unlock(&wakeup_mutex);
		return -GCL_ERR_INVALID_STATE;
	}

	wakeup_handle.state = GCS_WAKEUP_STATUS_RUNNING;
	wakeup_gcl_stream_resume();

	k_mutex_unlock(&wakeup_mutex);
	return GCL_OK;
}

int wakeup_service_gcs_switch_engine_state_unwakeup(void)
{
	k_mutex_lock(&wakeup_mutex, K_FOREVER);
	if (wakeup_handle.state < GCS_WAKEUP_STATUS_RUNNING) {
		k_mutex_unlock(&wakeup_mutex);
		return -GCL_ERR_INVALID_STATE;
	}

	wakeup_service_gcs_stream_pause();
	wakeup_gcl_switch_engine_state_unwakeup();
	LOG_INF("wait engine mode change");
	k_sem_take(&m_sem_wait_engine_mode_changed, K_FOREVER);
	LOG_INF("engine mode changed");
	wakeup_service_gcs_stream_resume();
	k_mutex_unlock(&wakeup_mutex);

	return GCL_OK;
}

int wakeup_service_gcs_set_debug_mode(uint8_t enable)
{
	int ret;
	ret = wakeup_gcl_set_debug_mode(enable);
	if (ret != GCL_OK)
		return ret;

	wakeup_handle.debug_mode = enable;

	return ret;
}

uint8_t wakeup_service_gcs_get_debug_mode(void)
{
	return wakeup_handle.debug_mode;
}

int8_t wakeup_service_gcs_get_mic_a_gain(void)
{
	return wakeup_handle.params.mic_gain_a_val;
}

int8_t wakeup_service_gcs_set_mic_a_gain(int8_t gain)
{
	int ret;

	ret = wakeup_gcl_set_mic_gain(0, MIC_BMP_LEFT | MIC_BMP_RIGHT, gain,
				      wakeup_handle.params.mic_gain_d_val, gain,
				      wakeup_handle.params.mic_gain_d_val);
	if (ret != GCL_OK)
		return ret;

	wakeup_handle.params.mic_gain_a_val = gain;

	return ret;
}

int8_t wakeup_service_gcs_get_mic_d_gain(void)
{
	return wakeup_handle.params.mic_gain_d_val;
}

int8_t wakeup_service_gcs_set_mic_d_gain(int8_t gain)
{
	int ret;

	ret = wakeup_gcl_set_mic_gain(0, MIC_BMP_LEFT | MIC_BMP_RIGHT,
				      wakeup_handle.params.mic_gain_a_val, gain,
				      wakeup_handle.params.mic_gain_a_val, gain);
	if (ret != GCL_OK)
		return ret;

	wakeup_handle.params.mic_gain_d_val = gain;

	return ret;
}

int8_t wakeup_service_gcs_get_ref_gain(void)
{
	return wakeup_handle.params.ref_gain_val;
}

int8_t wakeup_service_gcs_set_ref_gain(int8_t gain)
{
	int ret;

	ret = wakeup_gcl_set_ref_gain(MIC_BMP_LEFT | MIC_BMP_RIGHT, gain, gain, gain, gain);
	if (ret != GCL_OK)
		return ret;

	wakeup_handle.params.ref_gain_val = gain;

	return ret;
}

void wakeup_service_gcs_stream_data_callback(wakeup_service_gcs_stream_data_cb cb)
{
	m_stream_data_cb = cb;
}

void wakeup_service_gcs_rlt_callback(wakeup_service_gcs_rlt_cb cb)
{
	m_alg_rlt_cb = cb;
}
