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


typedef struct{

    int32_t alg_csp_en;                 /* 0-CSP OFF; 1-CSP ON */
    int32_t alg_vad_en;                 /* 0-VAD OFF; 1-VAD ON */
    int32_t alg_vad_threshold;          /* Vad门限 */
    int32_t alg_vad_gap;                /* Vad的末端点GAP */
    int32_t adc_a_gain;                 /* ADC 模块的模拟增益*/
    int32_t adc_d_gain;                 /* ADC 模块的数字增益*/
    int32_t stream_cut_front_ms;        /* 裁剪启动后音频数据的长度，单位为ms*/
    int32_t stream_cut_last_ms;         /* 裁剪停止前音频数据的长度，单位为ms*/
    int32_t stream_direction;           /* 音频流方向，0：Capture使用MIC采集音频，1：playback外部输入音频*/
    int32_t stream_channel_index;       /* 录音通道号，0:左声道有效，1：右声道有效*/
    
}__attribute__((packed)) csp_service_gcs_params_t;

typedef enum {
    CSP_SERVICE_GCS_STREAM_VAD_INDEX_TYPE_BEGIN,
    CSP_SERVICE_GCS_STREAM_VAD_INDEX_TYPE_END
} csp_service_gcs_stream_vad_index_type_e;


typedef void (*csp_service_gcs_evaluate_result_cb)(char *result, size_t len);

typedef void (*csp_service_gcs_stream_vad_cb)(csp_service_gcs_stream_vad_index_type_e type, uint32_t start_index);

typedef void (*csp_service_gcs_stream_data_cb)(char *result, size_t len);

typedef void (*csp_service_gcs_evaluate_stop_cb)(void);

typedef void (*csp_service_gcs_evaluate_abort_cb)(void);

/**
 * @brief 初始化csp_service
 * 
 * @retval 0: 成功
 * @param -GCL_ERR_INVALID_STATE: 组件已经初始化
 */
int csp_service_gcs_init(void);

/**
 * @brief 设置该组件的焦点index，如果不设置，csp_service将不会调用任何焦点管理API.
 * 
 * @param index 对应能力的index
 * @param 0: 成功
 * @param -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int csp_service_gcs_enable_focus_mgr(uint8_t index);

/**
 * @brief 逆初始化csp_service
 * 
 */
void csp_service_gcs_deinit(void);

/**
 * @brief 配置参数
 * 
 * @param params[in] 存储参数的结构体指针 
 * @retval 0: 成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int csp_service_gcs_params_set(csp_service_gcs_params_t *params);

/**
 * @brief 获取配置参数
 * 
 * @param params[out] 存储参数的结构体指针 
 * @retval 0: 成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int csp_service_gcs_params_get(csp_service_gcs_params_t *out_params);

/**
 * @brief 开始单词评测
 * @param expect_phonetic: 预期音标
 * @param cb: 评测结果的回调
 * 
 * @retval 0: 成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经START
 * @retval -GCL_ERR_BUSY: 设备忙，在停止或终止中调用了start导致。 或者是获取焦点失败导致。
 */
int csp_service_gcs_evaluate_start(const char *expect_phonetic, csp_service_gcs_evaluate_result_cb cb);

/**
 * @brief 停止单词评测，真正的停止成功在callback发生后
 * @param cb: 停止成功的callback
 * 
 * @retval 0: 开始停止成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经STOP
 */
int csp_service_gcs_evaluate_stop(csp_service_gcs_evaluate_stop_cb cb);

/**
 * @brief 终止单词评测
 * @param cb: 终止成功的回调
 * 
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经ABORT
 */
int csp_service_gcs_evaluate_abort(csp_service_gcs_evaluate_abort_cb cb);


/**
 * @brief 在外部输入音频模式下，用此函数提传入音频数据。
 * 
 * @param data[in] 指向数据的指针
 * @param len[in] 数据长度，固定为 320 bytes
 * @retval 0: 成功
 * @retval -GCL_ERR_NOT_SUPPORTED: 不在外部输入音频模式
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int csp_service_gcs_stream_write(char *data, size_t len);

/**
 * @brief 设置VAD的callback，当VAD开启后，通过此回调可以获取起始有效帧和结束有效帧的index
 * 
 * @param cb[in] 回调的函数指针
 * @retval 0: 成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int csp_service_gcs_stream_set_vad_callback(csp_service_gcs_stream_vad_cb cb);

/**
 * @brief 设置数据流的callback，回调的数据与写入csp算法中的数据是一致的。
 * 
 * @param cb[in] 回调的函数指针
 * @retval 0: 成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件
 */
int csp_service_gcs_stream_set_data_callback(csp_service_gcs_stream_data_cb cb);

#ifdef __cplusplus
}
#endif
