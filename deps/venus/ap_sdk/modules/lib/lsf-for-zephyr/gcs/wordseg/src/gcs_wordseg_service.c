/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/zephyr.h>
#include "wordseg_gcl.h"
#include "sys/util_macro.h"
#include "gcs_wordseg_service.h"
#include "errno_gcp.h"
#include "focus_mgr.h"

#include "logging/log.h"
LOG_MODULE_REGISTER(gcs_wordseg_service, CONFIG_LOG_DEFAULT_LEVEL);

#define GCS_WORDSEG_SERVICE_TASK_PRIORITY  6
#define GCS_WORDSEG_SERVICE_TASK_STACK_SIZE  20480

static K_THREAD_STACK_DEFINE(stack, GCS_WORDSEG_SERVICE_TASK_STACK_SIZE);
static K_EVENT_DEFINE(m_event);

typedef struct {
	char *text;
	int async;
	int *nResult;
	wordseg_token_t *pResult;
} wordseg_service_gcs_msg_t;

typedef struct
{
	int ret;
	int nResult;
	wordseg_token_t pResult;
} wordseg_service_result_t;

K_MSGQ_DEFINE(wsdg_msgq, sizeof(wordseg_service_gcs_msg_t), 10, 4);
K_MSGQ_DEFINE(wsdg_result_msgq, sizeof(wordseg_service_result_t), 10, 4);


// 结果信号量
static struct k_sem sync_result_sem;

static struct k_thread gcs_wordseg_thread;
static k_tid_t kid;

static bool m_has_init;
static uint8_t m_focus_index;
static bool m_use_focus_mgr;
static bool m_is_calling_release_actively = false;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;
int nResult = 0;
wordseg_token_t pResult = NULL;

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

static wordseg_service_gcs_result_cb m_evaluate_result_cb;


static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{
	//we don't need to handle this callback if user call focus_mgr_release 
	RETURN_IF_TRUE(m_is_calling_release_actively);


}
int wordseg_service_gcs_enable_focus_mgr(uint8_t index)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	m_focus_index = index;
	m_use_focus_mgr = true;

	m_focus_mgr_event_listener.item_index = m_focus_index;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;
	
	focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
	return 0;
}

static void reset_all_cb(void)
{
	m_evaluate_result_cb = NULL;
}

static void wordseg_task_entry(void *param, void *param2, void *param3)
{
	LOG_INF("wordseg_task_entry start\n");
	while(1) {
		int ret;
		wordseg_service_gcs_msg_t msg;
		k_msgq_get(&wsdg_msgq, &msg, K_FOREVER);
		char *text = msg.text;
		LOG_DBG("wordseg_task_entry text = %s", text);
		if (text != NULL){
			if (text == NULL) {
				continue;
			}
			wordseg_token_t pResult;
			int nResult;

			ret = wordseg_gcl_process(text, &nResult, &pResult);
			if (ret != 0) {
				LOG_ERR("wordseg_gcl_process failed, ret = %d\n", ret);
			}
			k_free(text);

			if (m_evaluate_result_cb && msg.async == 1)
				// 异步回调
				m_evaluate_result_cb(pResult, nResult, ret);

			if (msg.async == 0) {
				wordseg_service_result_t result_msg;
				result_msg.nResult = nResult;
				result_msg.pResult = pResult;
				result_msg.ret = ret;
				k_msgq_put(&wsdg_result_msgq, &result_msg, K_FOREVER);
			}

			if (m_use_focus_mgr) {
				m_is_calling_release_actively = true;
				focus_mgr_release(m_focus_index);
				m_is_calling_release_actively = false;
			}
		}
	}
}

int wordseg_service_gcs_init(void)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == true));

	int ret = 0;

	k_sem_init(&sync_result_sem, 0, 1);

	ret = wordseg_gcl_init();
	if (ret != 0) {
		LOG_ERR("wordseg_gcl_init failed, ret = %d\n", ret);
		return -GCL_ERR_COMM_FAIL;
	}
	kid = k_thread_create(&gcs_wordseg_thread, stack, K_THREAD_STACK_SIZEOF(stack), wordseg_task_entry, NULL, NULL, NULL, GCS_WORDSEG_SERVICE_TASK_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(kid,"gcs_wordseg_thread");

	k_event_init(&m_event);
	m_has_init = true;
	return GCL_OK;
}

void wordseg_service_gcs_deinit(void)
{
	m_use_focus_mgr = false;
	wordseg_gcl_deinit();
	reset_all_cb();
	focus_mgr_remove_event_listener(&m_focus_mgr_event_listener);

	k_thread_abort(kid);
	k_thread_join(kid, K_FOREVER);
	m_has_init = false;
}

int wordseg_service_gcs_process(const char *text)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));
	int ret = 0;
	if (m_evaluate_result_cb == NULL)
	{
		LOG_ERR("m_evaluate_result_cb is NULL\n");
		return -GCL_ERR_INVALID_STATE;
	}
	
	if (m_use_focus_mgr) {
		ret = focus_mgr_acquire(m_focus_index);
		RETURN_VAL_IF_TRUE(-GCL_ERR_BUSY, (ret != 0));
	}
	char *text_copy = k_malloc(strlen(text) + 1);
	if (text_copy == NULL) {
		return -GCL_ERR_NO_MEM;
	}
	strcpy(text_copy, text);
	wordseg_service_gcs_msg_t wdsg;
	wdsg.text = text_copy;
	wdsg.async = 1;					// 异步

	k_msgq_put(&wsdg_msgq, &wdsg, K_FOREVER);

	return GCL_OK;
}

int wordseg_service_gcs_process_sync(const char *text, int *nResult, wordseg_token_t *pResult)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));
	int ret = 0;
	if (m_use_focus_mgr) {
		ret = focus_mgr_acquire(m_focus_index);
		RETURN_VAL_IF_TRUE(-GCL_ERR_BUSY, (ret != 0));
	}
	char *text_copy = k_malloc(strlen(text) + 1);
	if (text_copy == NULL) {
		return -GCL_ERR_NO_MEM;
	}
	strcpy(text_copy, text);
	wordseg_service_gcs_msg_t wdsg;
	wdsg.text = text_copy;
	wdsg.nResult = nResult;
	wdsg.pResult = pResult;
	wdsg.async = 0;				// 同步

	k_msgq_put(&wsdg_msgq, &wdsg, K_FOREVER);

	LOG_DBG("wordseg_service_gcs_process_sync wait\n");

	wordseg_service_result_t wsdg_result;
	k_msgq_get(&wsdg_result_msgq, &wsdg_result, K_FOREVER);
	LOG_DBG("wordseg_service_gcs_process_sync get\n");
	if (wsdg_result.ret != 0) {
		LOG_ERR("wordseg_service_gcs_process_sync failed, ret = %d\n", wsdg_result.ret);
		return -GCL_ERR_INVALID_ARG;
	}
	*nResult = wsdg_result.nResult;
	*pResult = wsdg_result.pResult;
	return GCL_OK;
}

int wordseg_service_gcs_stream_set_data_callback(wordseg_service_gcs_result_cb cb)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (m_has_init == false));

	m_evaluate_result_cb = cb;
	return 0;
}
