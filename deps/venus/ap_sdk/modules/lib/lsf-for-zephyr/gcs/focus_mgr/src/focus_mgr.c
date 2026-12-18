/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "focus_mgr.h"
#include <string.h>
#include <zephyr/sys/printk.h>
#include <zephyr/kernel.h>

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(focus_mgr, CONFIG_LOG_DEFAULT_LEVEL);

K_MUTEX_DEFINE(m_mutex_change_status);
#define MUTEX_CHANGE_STATUS_TIMEOUT_S 2

#define HAS_INIT     (m_compare_table != NULL)
#define HAS_NOT_INIT (m_compare_table == NULL)

#define RETURN_VAL_IF_TRUE(ret_val, cond)                                                          \
	({                                                                                         \
		if ((cond)) {                                                                      \
			LOG_DBG("%s:%d Check failed", __FUNCTION__, __LINE__);                     \
			return (ret_val);                                                          \
		}                                                                                  \
	})

typedef enum {
	FOCUS_MGR_ITEM_STATUS_RELEASED,
	FOCUS_MGR_ITEM_STATUS_FOCUSED,
	FOCUS_MGR_ITEM_STATUS_RELEASING,
	FOCUS_MGR_ITEM_STATUS_FOCUSING,
	FOCUS_MGR_ITEM_STATUS_WAITING
} focus_mgr_item_status_e;

static uint8_t *m_compare_table = NULL;
static uint8_t m_compare_table_row_column_count;

static sys_slist_t m_listener_list;

static focus_mgr_item_status_e m_item_status_table[FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN];

static void clear_all_item_status(void)
{
	memset(m_item_status_table, FOCUS_MGR_ITEM_STATUS_RELEASED, FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN);
}

static void change_item_status(uint8_t index, focus_mgr_item_status_e status)
{
	m_item_status_table[index] = status;
}

static focus_mgr_item_status_e get_item_status(uint8_t index)
{
	return m_item_status_table[index];
}

static void get_all_focused_item(uint8_t *list, uint8_t *size)
{
	uint8_t empty_index = 0;
	for (size_t i = 0; i < FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN; i++)
	{
		if (FOCUS_MGR_ITEM_STATUS_FOCUSED == get_item_status(i)) {
			list[empty_index] = i;
			LOG_DBG("find focused item: %d", i);
			empty_index++;
		}
	}
	
	*size = empty_index;
}

static void remove_all_listener(void)
{
	sys_slist_t *list = &m_listener_list;
	focus_mgr_event_listener_t *item, *tmp;
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		sys_slist_find_and_remove(list, &(item->node));
	}
}

static void dispatch_event_callback(uint8_t index, focus_mgr_event_e events)
{
	sys_slist_t *list = &m_listener_list;
	focus_mgr_event_listener_t *cb, *tmp;
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, cb, tmp, node) {
		if (cb->events & events && cb->item_index == index) {
			LOG_DBG("dispatch_event_callback cb->events: %d, cb->item_index: %d", cb->events, cb->item_index);
			cb->callback(cb->events & events, cb->item_index, cb->arg);
		}
	}
}

static void format_print_compare_table(uint8_t *compare_table, uint8_t row_sum, uint8_t column_sum)
{	
	LOG_DBG("format_print_compare_table");
	for (size_t i = 0; i < row_sum * column_sum; i+=column_sum)
	{
		LOG_HEXDUMP_DBG(compare_table + i, column_sum, "");
	}
	LOG_DBG("end format_print_compare_table\n");
}

int focus_mgr_init(focus_mgr_init_config_t *config)
{
	RETURN_VAL_IF_TRUE(-EINVAL, (config == NULL));
	RETURN_VAL_IF_TRUE(-EINVAL, (config->row_column_count > FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN));
	RETURN_VAL_IF_TRUE(-EEXIST, (HAS_INIT));

	uint8_t byte_size = config->row_column_count * config->row_column_count;
	m_compare_table = k_malloc(byte_size);
	RETURN_VAL_IF_TRUE(-ENOSR, (m_compare_table == NULL));

	memcpy(m_compare_table, config->compare_table, byte_size);
	m_compare_table_row_column_count = config->row_column_count;
	if(sys_slist_is_empty(&m_listener_list)) {
		sys_slist_init(&m_listener_list);
	}
	format_print_compare_table(config->compare_table, config->row_column_count, config->row_column_count);
	return 0;
}

static focus_mgr_encounter_e get_encounter_status(uint8_t row_index, uint8_t column_index)
{
	uint8_t row_offset = m_compare_table_row_column_count * row_index;
	uint8_t column_offset = column_index;
	focus_mgr_encounter_e encounter_val = (focus_mgr_encounter_e)(*(m_compare_table + row_offset + column_offset));
	return encounter_val;
}

static inline bool has_index_out_of_bounds(uint8_t index)
{
	return (index >= FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN);
}

static inline bool has_index_focused(uint8_t index)
{
	return (FOCUS_MGR_ITEM_STATUS_FOCUSED == get_item_status(index));
}

int focus_mgr_acquire(uint8_t index)
{
	RETURN_VAL_IF_TRUE(-ESRCH, HAS_NOT_INIT);
	RETURN_VAL_IF_TRUE(-EINVAL, has_index_out_of_bounds(index));
	
	k_mutex_lock(&m_mutex_change_status, K_FOREVER);

	int ret = 0;
	bool acquired = false;
	focus_mgr_encounter_e encounter_status;
	int column_index = 0;
	uint8_t focused_list[FOCUS_MGR_COMPARE_TABLE_MAX_ROW_COLUMN] = { 0 };
	uint8_t focused_list_size = 0;

	column_index = index;
	get_all_focused_item(focused_list, &focused_list_size);
	LOG_DBG("focused_list_size is %d, thread_name: %s \n", focused_list_size, k_thread_name_get(k_current_get()));

	if (focused_list_size == 0) {
		change_item_status(column_index, FOCUS_MGR_ITEM_STATUS_FOCUSED);
		ret = 0;
	} else {
		acquired = true;
		for (size_t i = 0; i < focused_list_size; i++)
		{
			encounter_status = get_encounter_status(focused_list[i], column_index);
			if (encounter_status == FOCUS_MGR_ENCOUNTER_ABORT) {
				change_item_status(focused_list[i], FOCUS_MGR_ITEM_STATUS_RELEASING);
				dispatch_event_callback(focused_list[i], encounter_status);
				change_item_status(focused_list[i], FOCUS_MGR_ITEM_STATUS_RELEASED);
			}else if(encounter_status == FOCUS_MGR_ENCOUNTER_DO_NOTHING){
				acquired = false;
			}else if(encounter_status == FOCUS_MGR_ENCOUNTER_BOTH_RUNNING){

			}else{

			}
		}

		if (acquired == false) {
			ret = -EAGAIN;
			LOG_DBG("acquired == false ,ret = %d\n", ret);
		}else{
			LOG_DBG("acquired focus, column_index: %d\n", column_index);
			change_item_status(column_index, FOCUS_MGR_ITEM_STATUS_FOCUSED);
			ret = 0;
		}
	}
	k_mutex_unlock(&m_mutex_change_status);
	
	return ret;
}

int focus_mgr_release(uint8_t index)
{
	RETURN_VAL_IF_TRUE(-ESRCH, HAS_NOT_INIT);
	RETURN_VAL_IF_TRUE(-EINVAL, has_index_out_of_bounds(index));
	RETURN_VAL_IF_TRUE(-ENXIO, has_index_focused(index) == false);

	k_mutex_lock(&m_mutex_change_status, K_FOREVER);

	change_item_status(index, FOCUS_MGR_ITEM_STATUS_RELEASED);

	k_mutex_unlock(&m_mutex_change_status);

	return 0;
}


int focus_mgr_add_event_listener(focus_mgr_event_listener_t *listener)
{
	RETURN_VAL_IF_TRUE(-ESRCH, HAS_NOT_INIT);
	RETURN_VAL_IF_TRUE(-EINVAL, (listener == NULL));

	LOG_DBG("sys_slist_append, index: %d", listener->item_index);
	sys_slist_append(&m_listener_list, &(listener->node));
	
	return 0;
}


int focus_mgr_remove_event_listener(focus_mgr_event_listener_t *listener)
{
	RETURN_VAL_IF_TRUE(-ESRCH, HAS_NOT_INIT);
	RETURN_VAL_IF_TRUE(-EINVAL, (listener == NULL));

	int ret;

	LOG_DBG("sys_slist_find_and_remove, index: %d", listener->item_index);
	ret = sys_slist_find_and_remove(&m_listener_list, &(listener->node)) ? 0 : -ENOENT;
	return ret;
}

void focus_mgr_deinit(void)
{
	k_free(m_compare_table);
	m_compare_table = NULL;

	clear_all_item_status();
	remove_all_listener();
}
