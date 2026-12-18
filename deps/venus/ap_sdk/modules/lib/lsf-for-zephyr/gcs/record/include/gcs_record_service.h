/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once


#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#include "record_gcl.h"
typedef void (*record_service_gcs_stream_data_cb)(char *data, size_t len);
typedef void (*record_service_gcs_evaluate_stop_cb)(void);
typedef void (*record_service_gcs_evaluate_start_cb)(void);

void record_service_gcs_register_start_cb(record_service_gcs_evaluate_start_cb cb);
void record_service_gcs_register_stop_cb(record_service_gcs_evaluate_stop_cb cb);
void record_service_gcs_register_data_cb(record_service_gcs_stream_data_cb cb);
/**
 * @brief 初始化record_service
 *
 * @retval 0: 成功
 * @param -GCL_ERR_INVALID_STATE: 组件已经初始化
 */
int record_service_gcs_init(record_gcl_config_t *config);

/**
 * @brief 设置该组件的焦点index，如果不设置，record_service将不会调用任何焦点管理API.
 *
 * @param index 对应能力的index
 * @param 0: 成功
 * @param -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int record_service_gcs_enable_focus_mgr(uint8_t index);

/**
 * @brief 开始录音
 *
 * @retval 0: 成功
 */
int record_service_start(void);

/**
 * @brief 停止录音
 * @param cb: 停止成功的callback
 *
 * @retval 0: 开始停止成功
 */
int record_service_gcs_stop(void);

#ifdef __cplusplus
}
#endif
