/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <zephyr/drivers/video.h>
#include "ls_qrcode_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum{
    QRCODE_GCS_WORK_MODE_NORMAL = 0,        /* 正常模式 */
    QRCODE_GCS_WORK_MODE_DEBUG,             /* 调试模式 */
} qrcode_gcs_work_mode_e;

typedef struct{
    qrcode_gcs_work_mode_e mode;
    uint32_t frame_num;                     /* 二维码检测判定的所需的连续帧数 */
    uint32_t position_tolerance;            /* 位置公差，二维码位置信息波动允许的范围 */
    float qrcode_thres;
    float qrcode_pixesize;
    float qrcode_probthres;
    float qrcode_nsmthres;
}__attribute__((packed)) qrcode_service_gcs_params_t;

typedef struct {
	uint32_t rlt_type;
    uint32_t detect_cnt;
    ls_qrcode_detect *detect_rlt;
}__attribute__((packed)) alg_rlt_t;

typedef struct {
    uint16_t width;
    uint16_t height;
    uint8_t* data;
}__attribute__((packed)) qrcode_img_info_t;

typedef void (*qrcode_service_gcs_rlt_cb)(alg_rlt_t *rlt);
typedef void (*qrcode_service_gcs_img_info_cb)(qrcode_img_info_t img_info);

/**
 * @brief 初始化qrcode_service
 * 
 * @retval 0: 成功
 */
int qrcode_service_gcs_init(void);

/**
 * @brief 逆初始化qrcode_service
 * 
 */
void qrcode_service_gcs_deinit(void);

/**
 * @brief 设置工作模式
 * 
 * @param mode[in] 要设置的工作模式
 * @retval 0: 成功
 */
int qrcode_service_gcs_work_mode_set(qrcode_gcs_work_mode_e mode);

/**
 * @brief 配置参数
 * 
 * @param params[in] 存储参数的结构体指针
 * @retval 0: 成功
 */
int qrcode_service_gcs_params_set(qrcode_service_gcs_params_t *params);

/**
 * @brief 获取配置参数
 * 
 * @param params[out] 存储参数的结构体指针 
 * @retval 0: 成功
 */
int qrcode_service_gcs_params_get(qrcode_service_gcs_params_t *params);

/**
 * @brief 开始二维码识别
 * 
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经START
 * @retval -GCL_ERR_BUSY: 设备忙
 */
int qrcode_service_gcs_start(void);

/**
 * @brief 停止二维码识别
 * 
 * 
 * @retval 0: 开始停止成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经STOP
 */
int qrcode_service_gcs_stop(void);

/**
 * @brief 设置二维码识别结果的回调
 * 
 * @param rlt_cb[in] 结果回调的函数指针
 */
void qrcode_service_gcs_rlt_callback(qrcode_service_gcs_rlt_cb rlt_cb);

/**
 * @brief 设置二维码识别图片的回调
 * 
 * @param img_info[in] 图片信息的函数指针
 */
void qrcode_service_gcs_img_info_callback(qrcode_service_gcs_img_info_cb img_info);

#ifdef __cplusplus
}
#endif
