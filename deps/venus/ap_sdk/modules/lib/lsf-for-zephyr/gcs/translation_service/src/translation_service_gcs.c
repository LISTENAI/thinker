/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "focus_mgr.h"
#include "translation_gcl.h"
#include "translation_service_gcs.h"
#include "errno_gcp.h"

#include <zephyr/logging/log.h>
#include <zephyr/zephyr.h>

LOG_MODULE_REGISTER(translation_service_gcs, CONFIG_LOG_DEFAULT_LEVEL);

#define GCS_CSP_SERVICE_TIMEOUT 2000

#define GCS_CSP_SERVICE_STREAM_DIRECTION_CAPTURE  0
#define GCS_CSP_SERVICE_STREAM_DIRECTION_PLAYBACK 1

#define GCS_CSP_SERVICE_TASK_PRIORITY	6
#define GCS_CSP_SERVICE_TASK_STACK_SIZE 2048

#define MAX_TRANSLATION_RESULT_LEN 2048

#define EVENT_ABORT	   BIT(0)
#define EVENT_TRANS_RESULT BIT(1)

#define GCS_CSP_SERVICE_MUTEX_TIMEOUT (K_FOREVER)

static K_THREAD_STACK_DEFINE(trans_service_gcs, GCS_CSP_SERVICE_TASK_STACK_SIZE);
static K_EVENT_DEFINE(m_event);

static struct k_thread thread_trans_service;
static k_tid_t kid;


#define RETURN_VAL_IF_TRUE(ret_val, cond)                                                          \
	do {                                                                                       \
		if ((cond)) {                                                                      \
			return (ret_val);                                                          \
		}                                                                                  \
	} while (0);

#define RETURN_IF_TRUE(cond)                                                                       \
	do {                                                                                       \
		if ((cond)) {                                                                      \
			return;                                                                    \
		}                                                                                  \
	} while (0);

#define SET_RET_AND_GOTO_OUT_IF_TRUE(ret_val, cond)                                                \
	do {                                                                                       \
		if ((cond)) {                                                                      \
			ret = ret_val;                                                             \
			goto out;                                                                  \
		}                                                                                  \
	} while (0);


static bool m_has_init;

static K_MUTEX_DEFINE(m_mutex);
static K_SEM_DEFINE(m_sem_wait_aborted, 0, 1);

static char m_last_trans_result[MAX_TRANSLATION_RESULT_LEN];

static uint8_t m_focus_index;
static bool m_use_focus_mgr;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;
static translation_service_gcs_cb_t m_result_cb;

static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{
	// //we don't need to handle this callback if user call focus_mgr_release
	// RETURN_IF_TRUE(m_is_calling_release_actively);

	if (event == FOCUS_MGR_EVENT_LOSE_FOCUS && index == m_focus_index) {
		translation_gcl_text_abort();
		translation_gcl_reset();
	}
}

static void send_trans_result_event(char *trans_result, uint32_t event_data_len)
{
	uint32_t copy_len;

	if (event_data_len > MAX_TRANSLATION_RESULT_LEN) {
		copy_len = MAX_TRANSLATION_RESULT_LEN;
		LOG_ERR("translation result too long");
		
	} else {
		copy_len = event_data_len;
	}
	memcpy(m_last_trans_result, trans_result, copy_len);
	if (copy_len == 0) {
		m_last_trans_result[0] = '\0';
	}

	k_event_set(&m_event, EVENT_TRANS_RESULT);
}

static void translation_event_cb(uint32_t event, void *event_data, uint32_t event_data_len,
				void *priv)
{
	if (event & TRANSLATION_SERVICE_GCS_CB_EVENT_TEXT_RESULT_FINAL) {
		if (m_result_cb) {
			send_trans_result_event((char *)event_data, event_data_len);
		}
	}
}

int translation_service_gcs_enable_focus_mgr(uint8_t focus_index)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	m_focus_index = focus_index;
	m_use_focus_mgr = true;

	m_focus_mgr_event_listener.item_index = m_focus_index;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;

	return focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
}

int translation_service_gcs_set_result_callback(translation_service_gcs_cb_t cb)
{
	uint32_t events = TRANSLATION_SERVICE_GCS_CB_EVENT_TEXT_RESULT_STREAM |
			  TRANSLATION_SERVICE_GCS_CB_EVENT_TEXT_RESULT_FINAL;

	m_result_cb = cb;

	return translation_gcl_add_callback(events, translation_event_cb, NULL);
}

int translation_service_gcs_translate(const char *text)
{
	int ret;
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	if (m_use_focus_mgr) {
		ret = focus_mgr_acquire(m_focus_index);
		RETURN_VAL_IF_TRUE(-GCL_ERR_BUSY, (ret != 0));
	}

	translation_gcl_prepare();

	translation_gcl_text(text);

	return 0;
}

static void task_entry(void *param, void *param2, void *param3)
{
	uint32_t got_events = 0;
	uint32_t wait_events = EVENT_ABORT | EVENT_TRANS_RESULT;
	while (true) {
		got_events = k_event_wait(&m_event, wait_events, false, K_FOREVER);
		if (got_events & EVENT_TRANS_RESULT) {
			m_result_cb((char *)m_last_trans_result);
			translation_gcl_reset();
			if (m_use_focus_mgr) {
				focus_mgr_release(m_focus_index);
			}
			LOG_INF("call gcs trans result: %s", m_last_trans_result);
			
		} else {
			LOG_ERR("not support events: 0x%X", got_events);
		}
		k_event_set(&m_event, 0);
	}
}

int translation_service_gcs_init(void)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == true));

	int ret = 0;
	k_event_init(&m_event);
	kid = k_thread_create(&thread_trans_service, trans_service_gcs,
			      K_THREAD_STACK_SIZEOF(trans_service_gcs), task_entry, NULL, NULL, NULL,
			      GCS_CSP_SERVICE_TASK_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(kid, "trans_service_gcs");

	ret = translation_gcl_init();

	m_has_init = true;
	return ret;
}

void translation_service_gcs_deinit(void)
{
	translation_gcl_deinit();
	focus_mgr_remove_event_listener(&m_focus_mgr_event_listener);

	k_thread_abort(kid);
	k_thread_join(kid, K_FOREVER);

	m_use_focus_mgr = false;
	m_has_init = false;
}
