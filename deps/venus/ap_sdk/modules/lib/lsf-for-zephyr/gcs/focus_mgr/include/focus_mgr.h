/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <zephyr/kernel.h>


#define FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN        16

/**
 * @brief 遇到冲突之后的处理方式
 */
typedef enum
{
	FOCUS_MGR_ENCOUNTER_DO_NOTHING = 0,
	FOCUS_MGR_ENCOUNTER_ABORT,
	FOCUS_MGR_ENCOUNTER_BOTH_RUNNING,
	FOCUS_MGR_ENCOUNTER_MAX = 32
} focus_mgr_encounter_e;

/**
 * @brief 回调事件
 */
typedef enum
{
	FOCUS_MGR_EVENT_LOSE_FOCUS = BIT(0)	/**<丢失焦点*/
} focus_mgr_event_e;

typedef void (*focus_mgr_event_cb_t)(focus_mgr_event_e event, uint8_t index, void *arg);


/**
 * @brief the configuration for focus_mgr
 * @note This is an example:
 * ```
 * static uint8_t m_compare_table[3][3] = {
 *	{FOCUS_MGR_ENCOUNTER_ABORT, FOCUS_MGR_ENCOUNTER_DO_NOTHING, FOCUS_MGR_ENCOUNTER_DO_NOTHING},
 *	{FOCUS_MGR_ENCOUNTER_ABORT, FOCUS_MGR_ENCOUNTER_ABORT, FOCUS_MGR_ENCOUNTER_DO_NOTHING},
 *	{FOCUS_MGR_ENCOUNTER_ABORT, FOCUS_MGR_ENCOUNTER_ABORT, FOCUS_MGR_ENCOUNTER_DO_NOTHING}
 * };
 * ```
 */
typedef struct
{
	uint8_t *compare_table; /**< 二维数组的地址，它表示了各个ITEM之间的焦点冲突关系,
				   其中成员的值是在 @ref focus_mgr_encounter_e 中挑选的。*/
	uint8_t row_column_count; /**< 二维数组的行数与列数 */
} focus_mgr_init_config_t;

typedef struct {
	sys_snode_t node;	       /**< 内部使用的单向链表指针 */
	focus_mgr_event_cb_t callback; /**< 事件的回调 */
	uint32_t events;	       /**< see @ref focus_mgr_event_e */
	uint8_t item_index;	       /**< 监听指定的index的事件 */
	void *arg;		       /**< 用户自定义数据 */
} focus_mgr_event_listener_t;


/**
 * @brief 初始化focus_mgr
 * @param config 内含二维数组的地址和二维数组的行数与列数
 * @retval 0 	成功
 * @retval -EINVAL(-22)	错误的参数
 * @retval -EEXIST(-17)	已经初始化
 * @retval -ENOSR(-63)	内存不够
 * 
 */
int focus_mgr_init(focus_mgr_init_config_t *config);

/**
 * @brief 获取指定index的焦点
 * @param index 指定的index
 * @retval 0	成功
 * @retval -EINVAL(-22)	错误的参数
 * @retval -ENXIO(-6)	获取焦点失败
 * @retval -ESRCH(-3)	未初始化组件
 * @retval -EAGAIN(-11)  获取失败
 */
int focus_mgr_acquire(uint8_t index);

/**
 * @brief release指定的index
 * @param index 指定的index
 * @retval 0 	成功
 * @retval -EINVAL(-22)	错误的参数
 * @retval -ENXIO(-6)	index不在Focus状态，无需释放。
 * @retval -ESRCH(-3)	未初始化组件
 * 
 */
int focus_mgr_release(uint8_t index);

/**
 * @brief 添加listener
 * @param listener 需要添加的listener指针
 * @retval 0 	成功
 * @retval -EINVAL(-22)	错误的参数
 * @retval -ESRCH(-3)	未初始化组件
 * 
 */
int focus_mgr_add_event_listener(focus_mgr_event_listener_t *listener);

/**
 * @brief 删除指定的listener
 * @param listener 需要删除的listener指针
 * @retval 0	成功
 * @retval -EINVAL(-22)	错误的参数
 * @retval -ESRCH(-3)	未初始化组件
 * @retval -ENOENT(-2)	目标listener不存在listener list中
 * 
 */
int focus_mgr_remove_event_listener(focus_mgr_event_listener_t *listener);


/**
 * @brief  反初始化focus_mgr，释放资源
 * 
 */
void focus_mgr_deinit(void);

#ifdef __cplusplus
}
#endif
