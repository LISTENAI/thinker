/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "errno_gcp.h"
#include "focus_mgr.h"
#include "gcs_record_service.h"

// #include <zephyr/logging/log.h>
#include <zephyr/sys/util_macro.h>
// #include <zephyr/zephyr.h>

#include <version.h>
#if (KERNEL_VERSION_MAJOR == 3)&& (KERNEL_VERSION_MINOR == 4)
#include <zephyr/logging/log.h>
#include <zephyr/kernel.h>
#else
#include <zephyr/zephyr.h>
#include <logging/log.h>
#endif


LOG_MODULE_REGISTER(gcs_record_service, CONFIG_LOG_DEFAULT_LEVEL);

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

static uint8_t m_focus_index;
static bool m_use_focus_mgr;
struct k_sem end_sem;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;
static bool running_sta = 0;
static record_service_gcs_stream_data_cb data_cb;
static record_service_gcs_evaluate_stop_cb stop_cb;
static record_service_gcs_evaluate_start_cb start_cb;

static void release_focus(void)
{
	focus_mgr_release(m_focus_index);
}

void record_service_gcs_register_start_cb(record_service_gcs_evaluate_start_cb cb)
{
	start_cb = cb;
}
void record_service_gcs_register_stop_cb(record_service_gcs_evaluate_stop_cb cb)
{
	stop_cb = cb;
}
void record_service_gcs_register_data_cb(record_service_gcs_stream_data_cb cb)
{
	data_cb = cb;
}
static void record_gcl_event_cb(record_gcl_event_e event, void *event_data, uint32_t event_data_len,
				void *arg)
{
	switch (event) {
	case RECORD_GCL_EVENT_START: {
		if (start_cb) {
			start_cb();
		}
		running_sta = 1;
		LOG_INF("Record started");
	} break;
	case RECORD_GCL_EVENT_DATA: {
		if (data_cb) {
			data_cb((char *)event_data, event_data_len);
		}
	} break;
	case RECORD_GCL_EVENT_STOP: {
		if (stop_cb) {
			stop_cb();
		}
		LOG_INF("Record Stopped");
		k_sem_give(&end_sem);
		running_sta = 0;
	} break;
	default:
		LOG_ERR("unsupport event: %d", event);
		break;
	}
}

static int abort_in_another_task_and_wait_it_aborted(void)
{
	int ret = 0;

	ret = record_gcl_stop();
	if (ret != 0) {
		LOG_ERR("record_gcl_stop err !");
	}
	ret = k_sem_take(&end_sem, K_FOREVER);
	return ret;
}

static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{

	if (event == FOCUS_MGR_EVENT_LOSE_FOCUS && index == m_focus_index) {
		abort_in_another_task_and_wait_it_aborted();
	}
}

int record_service_gcs_init(record_gcl_config_t *config)
{

	int ret = 0;
	init_urpc_record();
	k_sem_init(&end_sem, 0, 1);
	ret = record_gcl_init(config);
	if (ret != 0) {
		LOG_ERR("record_gcl_init");
	}
	ret = record_gcl_add_callback(RECORD_GCL_EVENT_START | RECORD_GCL_EVENT_DATA |
					      RECORD_GCL_EVENT_STOP,
				      record_gcl_event_cb, NULL);
	if (ret != 0) {
		LOG_ERR("record_gcl_add_callback");
	}

	return ret;
}

int record_service_gcs_enable_focus_mgr(uint8_t index)
{
	m_focus_index = index;
	m_use_focus_mgr = true;

	m_focus_mgr_event_listener.item_index = m_focus_index;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;

	focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
	return 0;
}

int record_service_start(void)
{

	int ret = 0;
	if (m_use_focus_mgr) {
		ret = focus_mgr_acquire(m_focus_index);
		if (ret != 0) {
			return -EAGAIN;
		}
	}
	ret = record_gcl_start();

	if (ret != 0) {
		if (m_use_focus_mgr) {
			focus_mgr_release(m_focus_index);
		}
	}
	return ret;
}

int record_service_gcs_stop(void)
{
	int ret = 0;

	if (running_sta == 0) {
		goto out;
	}

	ret = record_gcl_stop();
	if (ret != 0) {
		LOG_ERR("record_gcl_stop err !");
		goto out;
	}
	ret = k_sem_take(&end_sem, K_FOREVER);
out:
	if (m_use_focus_mgr) {
		release_focus();
	}
	return ret;
}
