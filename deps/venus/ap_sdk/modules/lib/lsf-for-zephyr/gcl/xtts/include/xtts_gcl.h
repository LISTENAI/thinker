/*
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>

/**
 * @brief XTTS 事件
 */
typedef enum {
	XTTS_GCL_EVT_STARTED    = (1 << 0),   /* XTTS 合成/播放 开始 */
	XTTS_GCL_EVT_FINISHED   = (1 << 1),   /* XTTS 合成/播放 结束 */
	XTTS_GCL_EVT_CANCELED   = (1 << 2),   /* XTTS 合成/播放 取消 */
	XTTS_GCL_EVT_DATA       = (1 << 3),	  /* XTTS 数据流 */
	XTTS_GCL_EVT_PAUSED      = (1 << 4),   /* XTTS 暂停 */
	XTTS_GCL_EVT_RESUMED     = (1 << 5),   /* XTTS 恢复 */
} xtts_gcl_event_e;

typedef enum {
	XTTS_GCL_PLAY_VOLUME_MIN = 0,	/* XTTS 最小播音音量 */
	XTTS_GCL_PLAY_VOLUME_MAX = 10,	/* XTTS 最大播音音量 */
} xtts_gcl_play_volume_e;

typedef enum{
	xtts_coding_ascii = 0,
	xtts_coding_gbk,
	xtts_coding_big5,
	xtts_coding_utf16le,
	xtts_coding_utf16be,
	xtts_coding_utf8,
	xtts_coding_utf32le,
	xtts_coding_utf32be,
	xtts_coding_phonetic_plain,
	xtts_coding_iso8859_1,
}xtts_coding_e;
/**
 * @brief XTTS 初始化配置
 *
 * @note   暂时没有使用
 */
typedef struct {
	int dummy;
} xtts_gcl_init_config_t;

/**
 * @brief XTTS 开始配置
 */
typedef struct {
	int speed;                /* 语速 */
	bool play_en;             /* CP 播放允许 */
	const char *text_string;  /* 文本字符串 */
} xtts_gcl_start_config_t;

/**
 * @brief   XTTS 事件回调函数指针
 *
 * @note 只有当事件为 XTTS_GCL_EVT_DATA 时，data 与 data_len 参数才有内容
 */
typedef void (*xtts_gcl_event_cb_t)(xtts_gcl_event_e event, void *data, int data_len, void *arg);

/**
 * @brief   xtts_gcl 初始化
 *
 * @param config[in]    初始化配置结构体指针
 *
 * @return
 *        GCL_OK: 初始化成功
 *        -GCL_ERR_INVALID_STATE: 重复初始化
 *        -GCL_ERR_NO_MEM: 没有足够的内存
 */
int xtts_gcl_init(xtts_gcl_init_config_t *config);

/**
 * @brief   xtts_gcl 逆初始化
 */
void xtts_gcl_deinit(void);

/**
 * @brief   xtts 开始运行
 *
 * @param config[in]    XTTS 开始运行配置结构体指针
 *
 * @return
 *          GCL_OK: 运行成功
 *          -GCL_ERR_INVALID_ARG: text_string 为 NULL
 *          -GCL_ERR_INVALID_STATE: 前一次运行未结束
 *          -GCL_ERR_INVALID_SIZE: text 字符串超长
 */
int xtts_gcl_start(xtts_gcl_start_config_t *config);

/**
 * @brief   暂停 XTTS 运行
 * 
 * @note    当暂停成功时，XTTS_GCL_EVT_FINISHED 事件会触发
 * 
 * @return
 *          GCL_OK: 暂停成功
 * 		-GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_gcl_pause(void);

/**
 * @brief   恢复 XTTS 运行
 * 
 * @note    当恢复成功时，XTTS_GCL_EVT_STARTED 事件会触发
 * 
 * @return
 *          GCL_OK: 恢复成功
 * 		-GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_gcl_resume(void);

/**
 * @brief   设置 XTTS 为 cod 编码
 *
 * @return
 *          GCL_OK: 设置成功
 *          -GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_gcl_set_coding(xtts_coding_e cod);


/**
 * @brief   取消/打断 XTTS 运行
 *
 * @note    当取消成功时，XTTS_GCL_EVT_CANCELED 事件会触发，但不会触发 XTTS_GCL_EVT_FINISHED 事件
 *
 * @return
 *          GCL_OK: 取消成功
 *          -GCL_ERR_INVALID_STATE: XTTS 未开始运行
 */
int xtts_gcl_cancel(void);

/**
 * @brief   添加 XTTS 事件回调
 *
 * @param events[in]    事件
 * @param callback[in]  事件回调
 * @param arg[in]       用户参数
 *
 * @return
 *          GCL_OK: 添加成功
 *          -GCL_ERR_INVALID_ARG: events 为 0 或 callback 为 NULL
 *          -GCL_ERR_NO_MEM: 没有足够的内存
 */
int xtts_gcl_add_callback(xtts_gcl_event_e events, xtts_gcl_event_cb_t callback, void *arg);

/**
 * @brief   删除 XTTS 事件回调
 *
 * @param callback[in]  事件回调
 *
 * @return
 *          GCL_OK: 删除成功
 *          -GCL_ERR_INVALID_ARG: callback 为 NULL
 *          -GCL_ERR_NOT_FOUND: 回调不存在
 */
int xtts_gcl_remove_callback(xtts_gcl_event_cb_t callback);


/**
 * @brief 设置 XTTS 播音音量
 * 
 * @param volume[in]	播音音量
 * 
 * @note	音量范围为 [0, 10]
 * 
 * @return
 *          GCL_OK: 设置成功
 *          -GCL_ERR_INVALID_ARG: 音量不在范围内
 */
int xtts_gcl_set_play_volume(unsigned short volume);

#ifdef __cplusplus
}
#endif
