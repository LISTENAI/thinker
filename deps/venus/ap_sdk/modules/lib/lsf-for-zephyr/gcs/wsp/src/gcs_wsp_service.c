/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "wsp_gcl.h"
#include "gcs_wsp_service.h"
#include "errno_gcp.h"
#include "focus_mgr.h"

#include <version.h>
#if (KERNEL_VERSION_MAJOR == 3)&& (KERNEL_VERSION_MINOR == 4)
#include <zephyr/kernel.h>
#include "zephyr/sys/util_macro.h"
#include "zephyr/logging/log.h"
#else
#include <zephyr/zephyr.h>
#include "logging/log.h"
#include "sys/util_macro.h"
#endif
LOG_MODULE_REGISTER(gcs_wsp_service, CONFIG_LOG_DEFAULT_LEVEL);

#define GCS_WSP_SERVICE_TIMEOUT  2000

#define GCS_WSP_SERVICE_STREAM_DIRECTION_CAPTURE   0
#define GCS_WSP_SERVICE_STREAM_DIRECTION_PLAYBACK  1

#define GCS_WSP_SERVICE_TASK_PRIORITY  CONFIG_GCS_WSP_SERVICE_TASK_PRIORITY
#define GCS_WSP_SERVICE_TASK_STACK_SIZE  CONFIG_GCS_WSP_SERVICE_TASK_STACK_SIZE

#define EVENT_ABORT	BIT(0)

#define GCS_CSP_SERVICE_MUTEX_TIMEOUT	(K_FOREVER)

static K_THREAD_STACK_DEFINE(stack, GCS_WSP_SERVICE_TASK_STACK_SIZE);
static K_EVENT_DEFINE(m_event);

static struct k_thread gcs_wsp_thread;
static k_tid_t kid;

#define RETURN_VAL_IF_TRUE(ret_val, cond)                                                          \
	({                                                                                         \
		if ((cond)) {                                                                      \
			return (ret_val);                                                          \
		}                                                                                  \
	})

#define RETURN_IF_TRUE(cond)                                                                       \
	({                                                                                         \
		if ((cond)) {                                                                      \
			return;                                                                    \
		}                                                                                  \
	})

#define SET_RET_AND_GOTO_OUT_IF_TRUE(ret_val, cond)                                          \
	({                                                                                         \
		if ((cond)) {                                                                      \
			ret = ret_val;                                                             \
			goto out;                                                            \
		}                                                                                  \
	})



static wsp_service_gcs_spell_result_cb m_evaluate_result_cb;
static wsp_service_gcs_spell_stop_cb m_evaluate_stop_cb;
static wsp_service_gcs_spell_stop_cb m_evaluate_abort_cb;
static wsp_service_gcs_stream_vad_cb m_stream_vad_cb;
static wsp_service_gcs_stream_data_cb m_stream_data_cb;
static wsp_service_gcs_stream_write_error_cb m_stream_write_error_cb;
static bool m_has_init;
static bool m_has_stopped = true;

static K_MUTEX_DEFINE(m_mutex);
static K_SEM_DEFINE(m_sem_wait_aborted, 0, 1);
static bool m_need_wait_aborted_sem = false;

static uint8_t m_focus_index;
static bool m_use_focus_mgr;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;
static bool m_is_calling_release_actively = false;

static void release_focus(void)
{
	m_is_calling_release_actively = true;
	focus_mgr_release(m_focus_index);
	m_is_calling_release_actively = false;
}

static void wsp_gcl_event_cb(uint32_t event, void *event_data, uint32_t event_data_len, void *priv)
{
	if (event == WSP_CB_EVENT_ENGINE_STOPED) {
		wsp_gcl_reset();
		if (m_evaluate_stop_cb) {
			m_evaluate_stop_cb();
			m_evaluate_stop_cb = NULL;
		}
		if (m_use_focus_mgr) {
			release_focus();
		}
	} else if (event == WSP_CB_EVENT_ENGINE_RLT) {
		if (m_evaluate_result_cb) {
			m_evaluate_result_cb(event_data, event_data_len);
			m_evaluate_result_cb = NULL;
		}
	} else if (event == WSP_CB_EVENT_ENGINE_ABORTED) {
		wsp_gcl_reset();
		if (m_evaluate_abort_cb) {
			m_evaluate_abort_cb();
			m_evaluate_abort_cb = NULL;
		}
		if (m_use_focus_mgr) {
			release_focus();
		}
		if (m_need_wait_aborted_sem) {
			k_sem_give(&m_sem_wait_aborted);
		}
	} else if (event == WSP_CB_EVENT_ENGINE_VAD_BEGIN) {
		if (m_stream_vad_cb) {
			m_stream_vad_cb(WSP_SERVICE_GCS_STREAM_VAD_INDEX_TYPE_BEGIN,
					*(uint32_t *)event_data);
		}
	} else if (event == WSP_CB_EVENT_ENGINE_VAD_END) {
		if (m_stream_vad_cb) {
			m_stream_vad_cb(WSP_SERVICE_GCS_STREAM_VAD_INDEX_TYPE_END,
					*(uint32_t *)event_data);
		}
	} else if (event == WSP_CB_EVENT_STREAM_UPDATE) {
		if (m_stream_data_cb) {
			m_stream_data_cb((char *)event_data, event_data_len);
		}
	} else if (event == WSP_CB_EVENT_ENGINE_WR_ERR) {
		if (m_stream_write_error_cb) {
			m_stream_write_error_cb();
		}
	}
}

static void init_callback(void)
{
	int ret = 0;
	uint32_t event = WSP_CB_EVENT_STREAM_UPDATE | WSP_CB_EVENT_ENGINE_STARTED |
			 WSP_CB_EVENT_ENGINE_STARTED | WSP_CB_EVENT_ENGINE_STOPED |
			 WSP_CB_EVENT_ENGINE_ABORTED | WSP_CB_EVENT_ENGINE_RLT |
			 WSP_CB_EVENT_ENGINE_VAD_BEGIN | WSP_CB_EVENT_ENGINE_VAD_END |
			 WSP_CB_EVENT_ENGINE_WR_ERR;
	ret = wsp_gcl_add_callback(event, wsp_gcl_event_cb, NULL);
}

static int abort_in_another_task_and_wait_it_aborted(void)
{
	int ret = 0;

	m_need_wait_aborted_sem = true;
	k_event_set(&m_event, EVENT_ABORT);
	ret = k_sem_take(&m_sem_wait_aborted, K_SECONDS(1));
	m_need_wait_aborted_sem = false;
	if (ret != 0){
		LOG_ERR("abort engine failed! ret: %d, now crash", ret);
		k_panic();
	}
	return ret;
}


static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{
	//we don't need to handle this callback if user call focus_mgr_release 
	RETURN_IF_TRUE(m_is_calling_release_actively);

	if (event == FOCUS_MGR_EVENT_LOSE_FOCUS && index == m_focus_index) {
		abort_in_another_task_and_wait_it_aborted();
	}
}


static void reset_all_cb(void)
{
	m_evaluate_result_cb = NULL;
	m_stream_vad_cb = NULL;
	m_stream_data_cb = NULL;
	m_evaluate_stop_cb = NULL;
	m_evaluate_abort_cb = NULL;
}


static inline int mutex_lock(void)
{
	return k_mutex_lock(&m_mutex, GCS_CSP_SERVICE_MUTEX_TIMEOUT);
}

static inline int mutex_unlock(void)
{
	return k_mutex_unlock(&m_mutex);
}


static void task_entry(void *param, void *param2, void *param3)
{
	uint32_t got_events = 0;
	while(1) {
		got_events = k_event_wait(&m_event, EVENT_ABORT, false, K_FOREVER);
		if (got_events & EVENT_ABORT) {
			wsp_gcl_stop();
			wsp_gcl_engine_trigger_abort();
			m_has_stopped = true;
		}
		k_event_set(&m_event, 0);
	}
}

int wsp_service_gcs_init(void)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == true));

	int ret = 0;

	ret = wsp_gcl_init();
	init_callback();

	kid = k_thread_create(&gcs_wsp_thread, stack, K_THREAD_STACK_SIZEOF(stack), task_entry, NULL, NULL, NULL, GCS_WSP_SERVICE_TASK_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(kid,"gcs_wsp_thread");

	k_event_init(&m_event);

	m_has_init = true;
	return ret;
}

int wsp_service_gcs_enable_focus_mgr(uint8_t index)
{
	m_focus_index = index;
	m_use_focus_mgr = true;

	m_focus_mgr_event_listener.item_index = m_focus_index;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;
	
	focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
	return 0;
}

void wsp_service_gcs_deinit(void)
{
	m_use_focus_mgr = false;
	wsp_gcl_remove_callback(wsp_gcl_event_cb);
	wsp_gcl_deinit();
	reset_all_cb();
	focus_mgr_remove_event_listener(&m_focus_mgr_event_listener);

	k_thread_abort(kid);
	k_thread_join(kid, K_FOREVER);
	m_has_init = false;
	m_has_stopped = true;
}

int wsp_service_gcs_params_set(wsp_service_gcs_params_t *params)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	int ret = 0;
	wsp_gcl_params_t gcl_params = { 0 };
	gcl_params.alg_wsp_en = params->alg_wsp_en;
	gcl_params.alg_vad_en = params->alg_vad_en;
	gcl_params.alg_vad_threshold = params->alg_vad_threshold;
	gcl_params.alg_vad_gap = params->alg_vad_gap;
	gcl_params.adc_a_gain = params->adc_a_gain;
	gcl_params.adc_d_gain = params->adc_d_gain;
	gcl_params.stream_cut_front_ms = params->stream_cut_front_ms;
	gcl_params.stream_cut_last_ms = params->stream_cut_last_ms;
	gcl_params.stream_direction = params->stream_direction;
	gcl_params.stream_channel_index = params->stream_channel_index;

	ret = wsp_gcl_params_set(&gcl_params);

	return ret;
}

int wsp_service_gcs_params_get(wsp_service_gcs_params_t *out_params)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	int ret = 0;
	wsp_gcl_params_t gcl_params = { 0 };

	ret = wsp_gcl_params_get(&gcl_params);
	out_params->alg_wsp_en = gcl_params.alg_wsp_en;
	out_params->alg_vad_en = gcl_params.alg_vad_en;
	out_params->alg_vad_threshold = gcl_params.alg_vad_threshold;
	out_params->alg_vad_gap = gcl_params.alg_vad_gap;
	out_params->adc_a_gain = gcl_params.adc_a_gain;
	out_params->adc_d_gain = gcl_params.adc_d_gain;
	out_params->stream_cut_front_ms = gcl_params.stream_cut_front_ms;
	out_params->stream_cut_last_ms = gcl_params.stream_cut_last_ms;
	out_params->stream_direction = gcl_params.stream_direction;
	out_params->stream_channel_index = gcl_params.stream_channel_index;
	
	return ret;
}

static bool is_in_stopping_or_aborting_status(void)
{
	if (m_evaluate_stop_cb != NULL || m_evaluate_abort_cb != NULL) {
		return true;
	} else {
		return false;
	}
}



int wsp_service_gcs_spell_start(int32_t rectify_enable, wsp_service_gcs_spell_result_cb cb)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	int ret = 0;
	if (m_use_focus_mgr) {
		ret = focus_mgr_acquire(m_focus_index);
		RETURN_VAL_IF_TRUE(-GCL_ERR_BUSY, (ret != 0));
	}

	mutex_lock();
	SET_RET_AND_GOTO_OUT_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_stopped == false));
	SET_RET_AND_GOTO_OUT_IF_TRUE(-GCL_ERR_INVALID_STATE, is_in_stopping_or_aborting_status());
	

	m_evaluate_result_cb = cb;
	wsp_gcl_prepare();
	wsp_gcl_engine_trigger_start(rectify_enable);
	wsp_gcl_start();
	m_has_stopped = false;
out:
	mutex_unlock();
	if (ret != 0) {
		focus_mgr_release(m_focus_index);
	}
	return ret;
}

int wsp_service_gcs_spell_stop(wsp_service_gcs_spell_stop_cb cb)
{
	int ret = 0;
	mutex_lock();
	SET_RET_AND_GOTO_OUT_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));
	SET_RET_AND_GOTO_OUT_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_stopped));

	m_evaluate_stop_cb = cb;
	wsp_gcl_stop();
	wsp_gcl_engine_trigger_stop();
	m_has_stopped = true;

out:
	mutex_unlock();
	return ret;
}

int wsp_service_gcs_spell_abort(wsp_service_gcs_spell_abort_cb cb)
{
	int ret = 0;
	mutex_lock();
	SET_RET_AND_GOTO_OUT_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));
	SET_RET_AND_GOTO_OUT_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_stopped));

	m_evaluate_abort_cb = cb;
	wsp_gcl_stop();
	wsp_gcl_engine_trigger_abort();
	m_has_stopped = true;

out:
	mutex_unlock();
	return ret;
}

int wsp_service_gcs_stream_write(char *data, size_t len)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_stopped));

	int ret = 0;
	wsp_gcl_params_t params;
	
	wsp_gcl_params_get(&params);
	if (params.stream_direction != GCS_WSP_SERVICE_STREAM_DIRECTION_PLAYBACK) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = wsp_gcl_stream_write(data, len);

	return ret;
}

int wsp_service_gcs_stream_set_vad_callback(wsp_service_gcs_stream_vad_cb cb)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	m_stream_vad_cb = cb;
	return 0;
}

int wsp_service_gcs_stream_set_data_callback(wsp_service_gcs_stream_data_cb cb)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	m_stream_data_cb = cb;
	return 0;
}


int wsp_service_gcs_stream_set_write_error_callback(wsp_service_gcs_stream_write_error_cb cb)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	m_stream_write_error_cb = cb;
	return 0;
}



