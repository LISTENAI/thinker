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
    int8_t mic_gain_d_val;  
    int8_t mic_gain_a_val;
    int8_t ref_gain_val;
}__attribute__((packed)) wakeup_service_gcs_params_t;

typedef void (*wakeup_service_gcs_rlt_cb)(uint8_t *data, size_t len);
typedef void (*wakeup_service_gcs_stream_data_cb)(uint8_t *data, size_t len);

/**
 * @brief 初始化wakeup_service
 * 
 * @retval 0: 成功
 */
int wakeup_service_gcs_init(void);

/**
 * @brief 逆初始化wakeup_service
 * 
 */
void wakeup_service_gcs_deinit(void);

/**
 * @brief 配置参数
 * 
 * @param params[in] 存储参数的结构体指针
 * @retval 0: 成功
 */
int wakeup_service_gcs_params_set(wakeup_service_gcs_params_t *params);

/**
 * @brief 获取配置参数
 * 
 * @param params[out] 存储参数的结构体指针 
 * @retval 0: 成功
 */
int wakeup_service_gcs_params_get(wakeup_service_gcs_params_t *params);

/**
 * @brief 开启语音唤醒服务
 * 
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经START
 * @retval -GCL_ERR_BUSY: 设备忙
 */
int wakeup_service_gcs_start(void);

/**
 * @brief 停止语音唤醒服务
 * 
 * 
 * @retval 0: 停止成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经STOP
 */
int wakeup_service_gcs_stop(void);

/**
 * @brief 停止音频流传给算法引擎
 * 
 * 
 * @retval 0: 停止成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int wakeup_service_gcs_stream_pause(void);

/**
 * @brief 恢复音频流，
 * 
 * 
 * @retval 0: 停止成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int wakeup_service_gcs_stream_resume(void);

/**
 * @brief 切换引擎为未唤醒状态
 * 
 * 
 * @retval 0: 切换成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int wakeup_service_gcs_switch_engine_state_unwakeup(void);

/**
 * @brief 设置是否使能调试模式
 * 
 * @param enable[in] 0，不使能；1，使能
 * 
 * @retval 0: 设置成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int wakeup_service_gcs_set_debug_mode(uint8_t enable);

/**
 * @brief 是否使能调试模式
 * 
 * 
 * @retval 1: 使能；0: 未使能
 */
uint8_t wakeup_service_gcs_get_debug_mode(void);

/**
 * @brief 获取mic的模拟增益
 * 
 * 
 * @retval 返回mic当前的模拟增益
 */
int8_t wakeup_service_gcs_get_mic_a_gain(void);

/**
 * @brief 设置mic的模拟增益
 * 
 * @param gain[in] 要设置的增益值
 * 
 * @retval 0: 设置成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int8_t wakeup_service_gcs_set_mic_a_gain(int8_t gain);

/**
 * @brief 获取mic的数字增益
 * 
 * 
 * @retval 返回mic当前的数字增益
 */
int8_t wakeup_service_gcs_get_mic_d_gain(void);

/**
 * @brief 设置mic的数字增益
 * 
 * @param gain[in] 要设置的增益值
 * 
 * @retval 0: 设置成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int8_t wakeup_service_gcs_set_mic_d_gain(int8_t gain);

/**
 * @brief 获取ref的模拟增益
 * 
 * 
 * @retval 返回ref当前的模拟增益
 */
int8_t wakeup_service_gcs_get_ref_gain(void);

/**
 * @brief 设置ref的模拟增益
 * 
 * @param gain[in] 要设置的增益值
 * 
 * @retval 0: 设置成功
 * @retval -GCL_ERR_INVALID_STATE: 组件状态不匹配
 */
int8_t wakeup_service_gcs_set_ref_gain(int8_t gain);

/**
 * @brief 设置语音唤醒结果的回调
 * 
 * @param rlt_cb[in] 结果回调的函数指针
 */
void wakeup_service_gcs_rlt_callback(wakeup_service_gcs_rlt_cb cb);

/**
 * @brief 设置数据流的callback
 * 
 * @param cb[in] 回调的函数指针
 * @retval 0: 成功
 */
void wakeup_service_gcs_stream_data_callback(wakeup_service_gcs_stream_data_cb cb);

#ifdef __cplusplus
}
#endif
