/*
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stdint.h>

#include <unistd.h>

/**
 * @brief	XTTS Service 事件
 */
typedef enum {
	XTTS_SVC_EVT_SCAN_STARTED,        /* 开始 */
	XTTS_SVC_EVT_SCAN_FINISHED,       /* 结束 */
	XTTS_SVC_EVT_SCAN_CANCELED,       /* 取消完成 */
	XTTS_SVC_EVT_SCAN_CANCEL_STARTED, /* 开始取消 */
	XTTS_SVC_EVT_SCAN_PAUSED,		  /* 暂停 */
	XTTS_SVC_EVT_SCAN_RESUMED,		  /* 恢复 */
} xtts_svc_gcs_event_e;
typedef enum{
	xtts_gcs_coding_ascii = 0,
	xtts_gcs_coding_gbk,
	xtts_gcs_coding_big5,
	xtts_gcs_coding_utf16le,
	xtts_gcs_coding_utf16be,
	xtts_gcs_coding_utf8,
	xtts_gcs_coding_utf32le,
	xtts_gcs_coding_utf32be,
	xtts_gcs_coding_phonetic_plain,
	xtts_gcs_coding_iso8859_1,
}xtts_gcs_coding_e;
/**
 * @brief	XTTS Service 音频帧结构
 */
typedef struct {
	size_t size;   /* 音频大小 */
	uint8_t *data; /* 音频数据 */
} xtts_svc_gcs_frame_t;

/**
 * @brief	XTTS 事件回调
 */
typedef void (*xtts_svc_gcs_event_cb_t)(xtts_svc_gcs_event_e event, void *arg);

/**
 * @brief	帧事件回调
 */
typedef void (*xtts_svc_gcs_frame_cb_t)(xtts_svc_gcs_frame_t *frame, void *arg);

/**
 * @brief	XTTS 服务初始化
 *
 * @return
 * 		GCL_OK: 初始化成功
 * 		-GCL_ERR_INVALID_STATE: 重复初始化
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int xtts_service_gcs_init(void);

/**
 * @brief	XTTS 服务逆初始化
 */
void xtts_service_gcs_deinit(void);

/**
 * @brief	xtts 开始运行
 *
 * @param[in] text_string	文本字符串
 *
 * @return
 * 		GCL_OK:	开始成功
 * 		-GCL_ERR_INVALID_ARG: text_string 为 NULL
 * 		-GCL_ERR_INVALID_STATE: 前一次运行未结束或获取焦点失败
 * 		-GCL_ERR_INVALID_SIZE: text 字符串超长
 */
int xtts_service_gcs_start(const char *text_string);

/**
 * @brief	取消/打断 XTTS 服务运行
 *
 * @note	当取消成功时，XTTS_SVC_EVT_SCAN_CANCELED 事件会触发，但不会触发
 * XTTS_SVC_EVT_SCAN_FINISHED 事件
 *
 * @return
 *          GCL_OK: 取消成功
 *          -GCL_ERR_INVALID_STATE: XTTS 未开始运行
 *          -GCL_ERR_TIMEOUT: XTTS 取消超时(致命缺陷)
 */
int xtts_service_gcs_cancel(void);

/**
 * @brief	使能 XTTS 播放
 *
 * @param[in]	en	使能
 */
void xtts_service_gcs_play_enable(bool en);

/**
 * @brief	设置 XTTS 播放音量
 *
 * @param[in]	volume	音量
 * 
 * @note	音量范围为 [0, 10]
 *
 * @return
 * 		GCL_OK: 设置成功
 * 		-GCL_ERR_INVALID_ARG: 音量不在范围内
 */
int xtts_service_gcs_set_play_volume(uint16_t volume);

/**
 * @brief	设置 xtts 音频速度
 *
 * @param[in]	speed	速度
 *
 * @note	速度范围为 [-32768, 32767], 默认为 0
 *
 * @return
 * 		GCL_OK: 设置成功
 * 		-GCL_ERR_INVALID_ARG: 速度不在范围内
 */
int xtts_service_gcs_set_speed(int speed);

/**
 * @brief	添加 XTTS 状态事件回调
 *
 * @param[in] callback	事件回调
 * @param[in] arg		用户参数
 *
 * @return
 * 		GCL_OK:	添加成功
 * 		-GCL_ERR_INVALID_ARG: callback 为 NULL 或重复添加同一个 callback
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int xtts_service_gcs_add_event_callback(xtts_svc_gcs_event_cb_t callback, void *arg);

/**
 * @brief	删除 XTTS 状态事件回调
 *
 * @param[in] callback	事件回调
 *
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_NOT_FOUND: 回调不存在
 */
int xtts_service_gcs_remove_event_callback(xtts_svc_gcs_event_cb_t callback);

/**
 * @brief	添加 XTTS 帧回调
 *
 * @param[in] callback	帧回调
 * @param[in] arg		用户参数
 *
 * @return
 * 		GCL_OK:	添加成功
 * 		-GCL_ERR_INVALID_ARG: callback 为 NULL 或重复添加同一个 callback
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int xtts_service_gcs_add_frame_callback(xtts_svc_gcs_frame_cb_t callback, void *arg);

/**
 * @brief	删除 XTTS 帧回调
 *
 * @param[in] callback	帧回调
 *
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_NOT_FOUND: 回调不存在
 */
int xtts_service_gcs_remove_frame_callback(xtts_svc_gcs_frame_cb_t callback);

/**
 * @brief 设置该组件的焦点index，如果不设置，csp_service将不会调用任何焦点管理API.
 *
 * @param[in] index 对应能力的index
 *
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_INVALID_STATE: 未初始化组件
 */
int xtts_service_gcs_enable_focus_mgr(uint8_t index);

/**
 * @brief	暂停 XTTS 服务运行
 *
 * @return
 * 		GCL_OK:	暂停成功
 * 		-GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_service_gcs_pause(void);

/**
 * @brief	恢复 XTTS 服务运行
 *
 * @return
 * 		GCL_OK:	恢复成功
 * 		-GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_service_gcs_resume(void);

/**
 * @brief	设置 XTTS 为 cod 编码
 *
 * @return
 * 		GCL_OK: 设置成功
 * 		-GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_service_gcs_set_coding(xtts_gcs_coding_e coding);
#ifdef __cplusplus
}
#endif
