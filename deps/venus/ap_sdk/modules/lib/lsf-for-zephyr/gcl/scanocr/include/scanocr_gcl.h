/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <zephyr/sys/util.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum{
    SCANOCR_GCL_WORK_MODE_OFFLINE,           /* 离线模式 */
    SCANOCR_GCL_WORK_MODE_ADJUST,            /* 校准模式 */
    SCANOCR_GCL_WORK_MODE_ONLINE,            /* 在线模式 */
    SCANOCR_GCL_WORK_MODE_DEBUG,             /* 调试模式 */
    SCANOCR_GCL_WORK_MODE_AGEING,            /* 老化模式 */
} scanocr_gcl_work_mode_e;

typedef struct {
    scanocr_gcl_work_mode_e mode;           /* 工作模式 */
} scanocr_gcl_config_t;

typedef enum {
    SCANOCR_GCL_EVENT_OCR_RESULT = BIT(0),       /* ocr结果 */
    SCANOCR_GCL_EVENT_OCR_ABORT = BIT(1),        /* ocr中断 */
    SCANOCR_GCL_EVENT_SENSOR_STOP = BIT(2),      /* 摄像头停止 */
    SCANOCR_GCL_EVENT_INIT_RESULT = BIT(3),      /* 摄像头初始化结果 */
    SCANOCR_GCL_EVENT_ADJUST_INFO = BIT(4),      /* 校准信息 */
    SCANOCR_GCL_EVENT_STREAM_START = BIT(5),     /* 图像流开始 */
    SCANOCR_GCL_EVENT_STREAM_DATA = BIT(6),      /* 图像流数据 */
    SCANOCR_GCL_EVENT_STREAM_END = BIT(7),       /* 图像流结束 */
    SCANOCR_GCL_EVENT_DEBUG_INFO = BIT(8),       /* 调试信息 */
} scanocr_gcl_event_e;


typedef enum {
    SCANOCR_GCL_CAMERA_INIT_RESULT_OK = 0,      /* 摄像头初始化成功 */
    SCANOCR_GCL_CAMERA_INIT_RESULT_ERROR,       /* 摄像头初始化失败 */
    SCANOCR_GCL_CAMERA_INIT_NO_IMAGE,        /* 摄像头无图像 */
} scanocr_gcl_camera_init_result_e;

typedef struct {
	char *txt;                  /* 识别结果 */                
	uint32_t len;               /* 识别结果长度 */
} scanocr_gcl_ocr_result_t;

typedef struct {
	uint8_t abs_flags;          /* 是否绝对地址 */
	int16_t x_shift;            /* x偏移 */
	int16_t y_shift;            /* y偏移 */
	uint16_t height;            /* 图像高度 */
	uint16_t width;             /* 图像宽度 */
} __attribute__((__packed__)) scanocr_gcl_adjust_info_t;

typedef struct {
    uint8_t image_type;         /* 图像类型 */
    uint8_t *image_addr;        /* 图像数据位置 */
} __attribute__((__packed__)) scanocr_gcl_debug_info_t;

typedef void(*scanocr_gcl_callback_t) (uint32_t event, void *event_data, uint32_t event_data_len, void *arg);

/**
 * @brief 初始化模块
 * 
 * @param config[in] 初始化参数指针
 *
 * @return  GCL_OK : 初始化成功
 *          -GCL_ERR_INVALID_STATE: 模块已经初始化
 *          -GCL_ERR_INVALID_ARG: 参数错误
 *          -GCL_ERR_NO_MEM: 内存不足
 */
int scanocr_gcl_init(scanocr_gcl_config_t *config);

/**
 * @brief 逆初始化模块
 * 
 * @note 该函会尽量保障执行成功，如果失败会直接在函数中断言
 */
void scanocr_gcl_deinit(void);

/**
 * @brief 设置工作模式
 * 
 * @param mode[in]  工作模式
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_set_work_mode(scanocr_gcl_work_mode_e mode);

/**
 * @brief 设置摄像头坐标偏移
 * 
 * @param abs[in]       1: 绝对地址；0：相对地址
 * @param x_shift[in]   x偏移
 * @param y_shift[in]   y偏移
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_set_xy_shift(bool abs, int16_t x_shift, int16_t y_shift);

/**
 * @brief 设置左右手模式
 * 
 * @param hand[in]  0 右手模式； 1 左手模式
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_set_handmode(uint8_t hand);

/**
 * @brief 反馈调试模式图片发送状态
 * 
 * @param type[in]  0: 原图发送完成；1：拼帧图片发送完成；2: 裁剪图片发送完成
 * 
 * @return  GCL_OK : 成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_debug_ack(int type);

/**
 * @brief 启动扫描
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_scan_start(void);

/**
 * @brief 停止扫描
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_scan_stop(void);

/**
 * @brief 打断模块的工作流，并返回SCANOCR_GCL_EVENT_OCR_ABORT事件
 * 
 * @note 执行该函数后，模块的工作流会被中止，将不会返回SCANOCR_GCL_EVENT_OCR_RESULT事件
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_abort(void);

/**
 * @brief 设置图像亮度
 * 
 * @param value[in] 亮度值[0:127]
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_COMM_FAIL：通信失败
 */
int scanocr_gcl_set_image_brightness(uint16_t value);
/**
 * @brief 添加事件回调函数
 * 
 * @param event[in]     事件类型
 * @param callback[in]  回调函数
 * @param user[in]      用户数据指针
 * 
 * @note 支持并行事件回调，例如: event = SCANOCR_GCL_EVENT_RESULT | SCANOCR_GCL_EVENT_DATA
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 *          -GCL_ERR_NO_MEM: 内存不足
 */
int scanocr_gcl_add_callback(uint32_t event, scanocr_gcl_callback_t callback, void *user);

/**
 * @brief 移除事件回调函数
 * 
 * @param callback[in]  回调函数
 * 
 * @return  GCL_OK : 设置成功
 *          -GCL_ERR_INVALID_STATE: 模块未初始化
 */
int scanocr_gcl_remove_callback(scanocr_gcl_callback_t callback);


#ifdef __cplusplus
}
#endif
