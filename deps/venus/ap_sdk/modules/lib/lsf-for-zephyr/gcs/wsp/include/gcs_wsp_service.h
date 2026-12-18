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

    int32_t alg_wsp_en;                 /* 0-WSP OFF; 1-WSP ON */
    int32_t alg_vad_en;                 /* 0-VAD OFF; 1-VAD ON */
    int32_t alg_vad_threshold;          /* Vad门限 */
    int32_t alg_vad_gap;                /* Vad的末端点GAP */
    int32_t adc_a_gain;                 /* ADC 模块的模拟增益*/
    int32_t adc_d_gain;                 /* ADC 模块的数字增益*/
    int32_t stream_cut_front_ms;        /* 裁剪启动后音频数据的长度，单位为ms*/
    int32_t stream_cut_last_ms;         /* 裁剪停止前音频数据的长度，单位为ms*/
    int32_t stream_direction;           /* 音频流方向，0：Capture使用MIC采集音频，1：playback外部输入音频*/
    int32_t stream_channel_index;       /* 录音通道号，0:左声道有效，1：右声道有效*/    
}__attribute__((packed)) wsp_service_gcs_params_t;

typedef enum {
    WSP_SERVICE_GCS_STREAM_VAD_INDEX_TYPE_BEGIN,
    WSP_SERVICE_GCS_STREAM_VAD_INDEX_TYPE_END
} wsp_service_gcs_stream_vad_index_type_e;


typedef void (*wsp_service_gcs_spell_result_cb)(char *result, size_t len);

typedef void (*wsp_service_gcs_stream_vad_cb)(wsp_service_gcs_stream_vad_index_type_e type, uint32_t start_index);

typedef void (*wsp_service_gcs_stream_data_cb)(char *result, size_t len);

typedef void (*wsp_service_gcs_stream_write_error_cb)(void);

typedef void (*wsp_service_gcs_spell_stop_cb)(void);

typedef void (*wsp_service_gcs_spell_abort_cb)(void);

/**
 * @brief 初始化wsp_service
 * 
 * @retval 0: 成功
 */
int wsp_service_gcs_init(void);

/**
 * @brief 设置该组件的焦点index，如果不设置，wsp_service将不会调用任何焦点管理API.
 * 
 * @param index 对应能力的index
 * @param 0: 成功
 */
int wsp_service_gcs_enable_focus_mgr(uint8_t index);

/**
 * @brief 逆初始化wsp_service
 * 
 */
void wsp_service_gcs_deinit(void);

/**
 * @brief 配置参数
 * 
 * @param params[in] 存储参数的结构体指针 
 * @retval 0: 成功
 */
int wsp_service_gcs_params_set(wsp_service_gcs_params_t *params);

/**
 * @brief 获取配置参数
 * 
 * @param params[out] 存储参数的结构体指针 
 * @retval 0: 成功
 */
int wsp_service_gcs_params_get(wsp_service_gcs_params_t *out_params);

/**
 * @brief 开始单词拼读
 * @param cb: 拼读结果的回调
 * @param rectify_enable: 拼读纠错开关，0：关闭拼读纠错;1:开启拼读纠错;
 * 
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经START
 * @retval -GCL_ERR_BUSY: 设备忙，在停止或终止中调用了start导致。 或者是获取焦点失败导致。
 */
int wsp_service_gcs_spell_start(int32_t rectify_enable, wsp_service_gcs_spell_result_cb cb);

/**
 * @brief 停止单词拼读
 * @param cb: 停止结果的callback
 * @brief 停止单词拼读，真正的停止成功在callback发生后
 * @param cb: 停止成功的callback
 * 
 * @retval 0: 开始停止成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经STOP
 */
int wsp_service_gcs_spell_stop(wsp_service_gcs_spell_stop_cb cb);

/** 
 * @brief 终止单词拼读
 * @param cb: 终止成功的回调
 * 
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经ABORT
 */
int wsp_service_gcs_spell_abort(wsp_service_gcs_spell_abort_cb cb);


/**
 * @brief 在外部输入音频模式下，用此函数提传入音频数据。
 * 
 * @param data[in] 指向数据的指针
 * @param len[in] 数据长度，固定为 320 bytes
 * @retval 0: 成功
 * @retval -GCL_ERR_INVALID_STATE: 不在外部输入音频模式
 */
int wsp_service_gcs_stream_write(char *data, size_t len);

/**
 * @brief 设置VAD的callback，当VAD开启后，通过此回调可以获取起始有效帧和结束有效帧的index
 * 
 * @param cb[in] 回调的函数指针
 * @retval 0: 成功
 */
int wsp_service_gcs_stream_set_vad_callback(wsp_service_gcs_stream_vad_cb cb);

/**
 * @brief 设置数据流的callback，回调的数据与写入wsp算法中的数据是一致的。
 * 
 * @param cb[in] 回调的函数指针
 * @retval 0: 成功
 */
int wsp_service_gcs_stream_set_data_callback(wsp_service_gcs_stream_data_cb cb);

/**
 * @brief 设置数据流的写入失败的callback。
 * 
 * @param cb[in] 回调的函数指针，当数据流写入失败时，会调用此函数。
 * @retval 0: 成功
 */
int wsp_service_gcs_stream_set_write_error_callback(wsp_service_gcs_stream_write_error_cb cb);

#ifdef __cplusplus
}
#endif
