/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once


#include <stdint.h>
#include <string.h>
#include "wordseg_gcl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*wordseg_service_gcs_result_cb)(wordseg_token_t pResult, int nResult, int ret);

/**
 * @brief 初始化wordseg_service
 * 
 * @retval 0: 成功
 */
int wordseg_service_gcs_init(void);

/**
 * @brief 逆初始化wordseg_service
 * 
 */
void wordseg_service_gcs_deinit(void);

/**
 * @brief 对文本进行分词（目前仅支持中文）(异步)
 * 
 * @param text[in] 待分词文本(要求 UTF-8 文本，以 \0 结束）
 * @retval 0: 成功
*/
int wordseg_service_gcs_process(const char *text);
/**
 * @brief 对文本进行分词（目前仅支持中文）(同步）
 * 
 * @param text[in] 待分词文本(要求 UTF-8 文本，以 \0 结束）
 * @param out_nResult[out] 分词结果的个数
 * @param out_pResult[out] 分词结果
 * @retval 0: 成功
*/
int wordseg_service_gcs_process_sync(const char *text, int *out_nResult, wordseg_token_t *out_pResult);

/**
 * @brief 设置分词完成数据回调
 * 
 * @param cb[in] 回调函数
 * @retval 0: 成功
 */
int wordseg_service_gcs_stream_set_data_callback(wordseg_service_gcs_result_cb cb);

/**
 * @brief 设置该组件的焦点index，如果不设置，wordseg_service将不会调用任何焦点管理API.
 * 
 * @param index 对应能力的index
 * @param 0: 成功
 * @param -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int wordseg_service_gcs_enable_focus_mgr(uint8_t index);

#ifdef __cplusplus
}
#endif
