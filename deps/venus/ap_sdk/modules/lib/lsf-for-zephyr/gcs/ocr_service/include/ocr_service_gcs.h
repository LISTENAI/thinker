/*
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdbool.h>
#include <zephyr/drivers/gpio.h>

/**
 * @brief	OCR 服务初始化配置
*/
typedef struct {
	struct gpio_dt_spec *scan_status_led;  /* 扫描状态灯 gpio */
} ocr_svc_gcs_config_t;

typedef enum {
	OCR_SVC_STA_SCAN_STARTED,		/* OCR服务开始 */
	OCR_SVC_STA_SCAN_FINISHED,		/* OCR服务结束 */
	OCR_SVC_STA_SCAN_CANCELED,		/* OCR服务取消 */
	OCR_SVC_STA_DEBUG_TEST_STARTED,		/* 调试信息上传开始 */
	OCR_SVC_STA_DEBUG_TEST_FINISHED,	/* 调试信息上传结束 */
	OCR_SVC_STA_CAMERA_INIT_ERROR,		/* 摄像头初始化异常 */
	OCR_SVC_STA_CAMERA_PARSE_ERROR,		/* 摄像头解析异常 */
} ocr_svc_gcs_status_e;

/**
 * @brief	OCR 帧类型
 */
typedef enum {
	OCR_SVC_FRAME_ORIGIN =         BIT(0),    /* 原始图 */
	OCR_SVC_FRAME_STITCHED =       BIT(1),    /* 拼接后图 */
	OCR_SVC_FRAME_CUTLINE =        BIT(2),    /* 切行后图 */
	OCR_SVC_FRAME_CROPPED =        BIT(3),    /* 裁剪后图 */
} ocr_svc_gcs_frame_type_e;

/**
 * @brief	OCR 帧结构
 */
typedef struct {
	uint32_t frame_id;               /* 帧序号 */
	uint32_t width;                  /* 图像宽 */
	uint32_t height;                 /* 图像高 */
	size_t size;                     /* 图像大小 */
	uint8_t *data;                   /* 图像数据 */
} ocr_svc_gcs_frame_t;

/**
 * @brief	OCR 模式
 */
typedef enum{
	OCR_SVR_GCS_WORK_MODE_OFFLINE,           /* 离线扫描模式 */
	OCR_SVR_GCS_WORK_MODE_ONLINE,            /* 在线扫描模式 */
	OCR_SVR_GCS_WORK_MODE_ADJUST,            /* 校准模式 */
	OCR_SVR_GCS_WORK_MODE_DEBUG,             /* 调试模式 */
	OCR_SVR_GCS_WORK_MODE_TEST,              /* 测试模式 */
	OCR_SVR_GCS_WORK_MODE_AGEING,            /* 老化模式 */
} ocr_svc_gcs_work_mode_e;

/**
 * @brief	OCR 状态事件回调
 */
typedef void (*ocr_svc_gcs_status_cb_t) (ocr_svc_gcs_status_e status, void *arg);

/**
 * @brief	帧事件回调
 */
typedef void (*ocr_svc_gcs_frame_cb_t) (ocr_svc_gcs_frame_type_e frame_type, ocr_svc_gcs_frame_t *frame, void *arg);

/**
 * @brief	OCR 结果事件回调
 */
typedef void (*ocr_svc_gcs_result_cb_t) (const char* result_str, void *arg);

/**
 * @brief	OCR 服务初始化
 * 
 * @param[in] config	OCR 服务初始化配置
 *
 * @return
 * 		GCL_OK: 初始化成功
 * 		-GCL_ERR_INVALID_ARG: config 为 NULL 或 led device 为 NULL
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int ocr_service_gcs_init(ocr_svc_gcs_config_t *config);

/**
 * @brief	OCR 服务设置工作模式
 *
 * @param[in] mode	工作模式
 *
 * @return
 * 		GCL_OK: 设置成功
 * 		-GCL_ERR_INVALID_ARG: 模式错误
 * 		-GCL_ERR_NOT_SUPPORTED: 不支持的操作
 */
int ocr_service_gcs_set_work_mode(ocr_svc_gcs_work_mode_e mode);

/**
 * @brief	OCR 服务获取工作模式
 *
 * @return
 * 		工作模式
 */
ocr_svc_gcs_work_mode_e ocr_service_gcs_get_work_mode(void);

/**
 * @brief 设置摄像头坐标偏移
 * 
 * @note 只有在校准模式的扫描操作中才允许设置sensor XY偏移
 * 
 * @param abs[in]       1: 绝对地址；0：相对地址
 * @param x_shift[in]   x偏移
 * @param y_shift[in]   y偏移
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 * 			-GCL_ERR_NOT_SUPPORTED: 不支持的操作
 */
int ocr_service_gcs_set_xy_shift(bool abs, int16_t x_shift, int16_t y_shift);

/**
 * @brief 获取摄像头坐标偏移
 * 
 * @param abs[in]       1: 绝对地址；0：相对地址
 * @param x_shift[out]   x偏移
 * @param y_shift[out]   y偏移
 * 
 * @return  GCL_OK : 获取成功
 */
int ocr_service_gcs_get_xy_shift(bool abs, int16_t *x_shift, int16_t *y_shift);

/**
 * @brief 设置图像亮度
 * 
 * @note 只有在校准模式的扫描操作中才允许设置sensor 亮度
 * 
 * @param value[in] 亮度值[0:127]
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 *  	    -GCL_ERR_NOT_SUPPORTED: 不支持的操作
 */
int ocr_service_gcs_set_image_brightness(uint16_t value);

/**
 * @brief 获取设置的摄像头亮度值
 * 
 * @return  摄像头亮度值
 */
uint16_t ocr_service_gcs_get_image_brightness(void);

/**
 * @brief 设置扫描左右手模式
 * 
 * @param hand[in] 0：右手模式； 1：左手模式
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 * 			-GCL_ERR_NOT_SUPPORTED: 不支持的操作
 */
int ocr_service_gcs_set_hand_mode(uint8_t hand);

/**
 * @brief	OCR 服务扫描开始
 *
 * @return
 * 		GCL_OK:	开始成功
 * 		-GCL_ERR_INVALID_STATE: 模块未初始化或获取焦点失败
 * 		-GCL_ERR_COMM_FAIL：通信失败
 */
int ocr_service_gcs_start_scan(void);

/**
 * @brief	OCR 服务停止扫描
 *
 * @return
 * 		GCL_OK:	停止成功
 * 		-GCL_ERR_INVALID_STATE: 模块未初始化
 * 		-GCL_ERR_COMM_FAIL：通信失败
 */
int ocr_service_gcs_stop_scan(void);

/**
 * @brief	检查运行时的参数跟存储配置是否一致
 *
 * @return
 * 		GCL_OK:	参数一致
 * 		-GCL_ERR_INVALID_STATE: 参数不一致
 */
int ocr_service_gcs_runtime_params_verification(void);

/**
 * @brief	为指定模式添加 OCR 状态事件回调
 *
 * @param[in] mode		模式
 * @param[in] callback	事件回调
 * @param[in] arg		用户参数
 *
 * @return
 * 		GCL_OK:	添加成功
 * 		-GCL_ERR_INVALID_ARG: callback 为 NULL 或重复添加同一个 callback
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int ocr_service_gcs_add_status_callback(ocr_svc_gcs_work_mode_e mode, ocr_svc_gcs_status_cb_t callback, void *arg);

/**
 * @brief	删除 OCR 结果事件回调
 * 
 * @param[in] callback	事件回调
 * 
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_NOT_FOUND: 回调不存在
 */
int ocr_service_gcs_remove_status_callback(ocr_svc_gcs_status_cb_t callback);

/**
 * @brief	为指定模式添加 OCR 结果事件回调
 *
 * @param[in] mode		模式
 * @param[in] callback	事件回调
 * @param[in] arg		用户参数
 *
 * @note	只支持 离线模式、调试模式、测试模式
 *
 * @return
 * 		GCL_OK:	添加成功
 * 		-GCL_ERR_INVALID_ARG: callback 为 NULL 或重复添加同一个 callback
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int ocr_service_gcs_add_result_callback(ocr_svc_gcs_work_mode_e mode, ocr_svc_gcs_result_cb_t callback, void *arg);

/**
 * @brief	删除 OCR 结果事件回调
 * 
 * @param[in] callback	事件回调
 * 
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_NOT_FOUND: 回调不存在
 */
int ocr_service_gcs_remove_result_callback(ocr_svc_gcs_result_cb_t callback);

/**
 * @brief	为指定模式添加帧获取事件回调
 *
 * @param[in] mode			模式
 * @param[in] frame_type	帧类型
 * @param[in] callback		事件回调
 * @param[in] arg			用户参数
 *
 * @note	只支持校准模式、在线模式、调试模式、测试模式，并且不同模式只支持部分 frame_type，如下：
 * 				校准模式：支持 OCR_SVC_FRAME_ORIGIN
 * 				在线模式：支持 OCR_SVC_FRAME_CROPPED
 * 				调试模式：支持 OCR_SVC_FRAME_ORIGIN
 * 				测试模式：支持 OCR_SVC_FRAME_ORIGIN, OCR_SVC_FRAME_STITCHED, OCR_SVC_FRAME_CUTLINE
 * @return
 * 		GCL_OK:	添加成功
 * 		-GCL_ERR_INVALID_ARG: frame_type 错误; callback 为 NULL 或重复添加同一个 callback
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int ocr_service_gcs_add_frame_callback(ocr_svc_gcs_work_mode_e mode, ocr_svc_gcs_frame_type_e frame_type, ocr_svc_gcs_frame_cb_t callback, void *arg);

/**
 * @brief	删除帧获取事件回调
 * 
 * @param[in] callback	事件回调
 * 
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_NOT_FOUND: 回调不存在
 */
int ocr_service_gcs_remove_frame_callback(ocr_svc_gcs_frame_cb_t callback);

/**
 * @brief 设置该组件的焦点index，如果不设置，csp_service 将不会调用任何焦点管理API.
 * 
 * @param[in] index 对应能力的index
 * 
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_INVALID_STATE: 未初始化组件
 */
int ocr_service_gcs_enable_focus_mgr(uint8_t index);

#ifdef __cplusplus
}
#endif
