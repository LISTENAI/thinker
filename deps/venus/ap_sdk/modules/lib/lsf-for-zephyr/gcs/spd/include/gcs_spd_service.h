/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdint.h>
#include <string.h>
#include <zephyr/drivers/video.h>
#include "ifly_spd_param_module.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	GCS_SPD_STATUS_UNINIT = 0,
	GCS_SPD_STATUS_INIT,
	GCS_SPD_STATUS_RUNNING,
    GCS_SPD_STATUS_PAUSE,
} gcs_spd_status_e;

typedef enum{
    SPD_GCS_WORK_MODE_NORMAL = 0,        /* 正常模式 */
    SPD_GCS_WORK_MODE_DEBUG,             /* 调试模式 */
} spd_gcs_work_mode_e;

typedef enum {
    GCS_EVENT_SPD_DECISION = 0,
    GCS_EVENT_SPD_ALGO_RLT,
} spd_gcs_event_e;

typedef struct
{
    spd_gcs_event_e event;
    uint16_t len;
    void *data;
}__attribute__((packed)) spd_gcs_msg_t;

typedef struct{
    spd_gcs_work_mode_e mode;           /* 工作模式 */
    int32_t sbt_alg_en;                 /* 0-SBT OFF; 1-SBT ON (BodyTrack detect) */
	int32_t spd_alg_en;                 /* 0-SPD OFF; 1-SPD ON */
	float sbt_alg_thold;                /* 人体检测阈值 */
	float sbt_lost_count;               /* 人体跟踪允许丢失的次数 */
	float sbt_iou_thold;                /* 人体跟踪过程中融合两框的IOU阈值 */
	float sbt_pixel_thold;              /* 人体检测框像素值大小阈值 */
    float spd_hand_drop_thold;		    /* 手下垂的阈值 */
    float spd_hand_hold_face_thold;	    /* 手撑脸的阈值 */
    float spd_hand_normal_thold;		/* 手正常的阈值 */
    float spd_body_layontable_thold;	/* 趴桌的阈值 */
    float spd_body_tilted_thold;		/* 倾斜的阈值 */
    float spd_body_hunchback_thold;	    /* 驼背的阈值 */
    float spd_body_normal_thold;		/* 身体正常的阈值 */
    float spd_body_leave_thold;		    /* 离席的阈值 */
    int32_t spd_decision_time;          /* 坐姿检测判定时间 (单位：s)*/
    int32_t spd_frame_num;              /* 坐姿检测判定的图片帧数 */
    int32_t camera_exposure;            /* 摄像头曝光度 */
}__attribute__((packed)) spd_service_gcs_params_t;

typedef struct {
	cv_rect rect;
	float score;
	int detect_loss_cnt;
	int id;
	uint32_t body_count;
	int keypoints[22];
	float keypoints_score[11];
	int spd_hand_state;
	float spd_hand_probs[SPD_HAND_COUNT];
	int spd_body_state;
	float spd_body_probs[SPD_BODY_COUNT];
} spd_detect_usb_t;

typedef struct {
    uint32_t body_count;
    body_detect sit_rlt;
}__attribute__((packed)) spd_alg_rlt_t;

typedef struct {
    SPD_HAND_STAT spd_hand_state;
    SPD_BODY_STAT spd_body_state;
#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
    uint32_t img_width;
    uint32_t img_height;
    struct video_buffer *video_img;
#endif
}__attribute__((packed)) sit_pos_rlt_t;

typedef struct
{
    spd_detect_usb_t spd_rlt;
    uint32_t spd_rlt_len;
    uint8_t *img_data;
    uint32_t img_len;
} spd_gcs_alg_all_rlt_t;

typedef void (*spd_service_gcs_alg_all_rlt)(spd_gcs_alg_all_rlt_t *alg_rlt);
typedef void (*spd_service_gcs_alg_rlt)(spd_alg_rlt_t *alg_rlt);
typedef void (*spd_service_gcs_sit_pos_rlt_cb)(sit_pos_rlt_t rlt);
typedef void (*exception_handle_cb)(void);
typedef void (*spd_service_gcs_pause_complete_cb)(void);
typedef void (*spd_service_gcs_resume_complete_cb)(void);

/**
 * @brief 初始化spd_service
 * 
 * @retval 0: 成功
 */
int spd_service_gcs_init(void);

/**
 * @brief 逆初始化spd_service
 * 
 */
void spd_service_gcs_deinit(void);

/**
 * @brief 设置工作模式
 * 
 * @param mode[in] 工作模式 
 * @param cb[in] 坐姿算法实时结果回调函数指针 
 * @retval 0: 成功
 */
int spd_service_gcs_work_mode_set(spd_gcs_work_mode_e mode, spd_service_gcs_alg_rlt cb);

/**
 * @brief 配置参数
 * 
 * @param params[in] 存储参数的结构体指针 
 * @retval 0: 成功
 */
int spd_service_gcs_params_set(spd_service_gcs_params_t *params);

/**
 * @brief 获取配置参数
 * 
 * @param params[out] 存储参数的结构体指针 
 * @retval 0: 成功
 */
int spd_service_gcs_params_get(spd_service_gcs_params_t *params);

/**
 * @brief 开始进行坐姿检测
 * 
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经START
 * @retval -GCL_ERR_BUSY: 设备忙，在停止或终止中调用了start导致。 或者是获取焦点失败导致。
 */
int spd_service_gcs_start(void);

/**
 * @brief 停止坐姿检测
 * 
 * 
 * @retval 0: 开始停止成功
 * @retval -GCL_ERR_INVALID_STATE: 未初始化组件/已经STOP
 */
int spd_service_gcs_stop(void);

/**
 * @brief 暂停图片流传输给引擎，此时，dvp驱动还在工作，只是图片数据被丢掉
 * 
 * @param cb[in] 暂停完成回调的函数指针
 * 
 * @retval 0: 暂停成功
 * @retval -GCL_ERR_INVALID_STATE: 
 */
int spd_service_gcs_pause(spd_service_gcs_pause_complete_cb cb);

/**
 * @brief 恢复图片传输
 * 
 * @param cb[in] 恢复完成回调的函数指针
 * 
 * @retval 0: 恢复成功
 * @retval -GCL_ERR_INVALID_STATE: 
 */
int spd_service_gcs_resume(spd_service_gcs_resume_complete_cb cb);

/**
 * @brief 设置坐姿检测结果的回调
 * 
 * @param rlt_cb[in] 结果回调的函数指针
 */
void spd_service_gcs_sit_pos_rlt_callback(spd_service_gcs_sit_pos_rlt_cb rlt_cb);

/**
 * @brief 注册异常处理回调函数
 * 
 * @param cb[in] 异常处理回调的函数指针
 */
void spd_service_gcs_exception_handle_callback(exception_handle_cb cb);

/**
 * @brief 注册坐姿算法实时结果回调
 * 
 * @param cb[in] 结果回调的函数指针
 */
void spd_service_gcs_alg_rlt_callback(spd_service_gcs_alg_rlt cb);

/**
 * @brief 注册坐姿算法实时结果回调
 * 
 * @param cb[in] 结果回调的函数指针
 */
void spd_service_gcs_alg_all_rlt_callback(spd_service_gcs_alg_all_rlt cb);
#ifdef __cplusplus
}
#endif
