/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "res_load_flow_manager.h"
#include "res_manager.h"
#include "venus_log.h"

#include <stdbool.h>


#define RES_LOAD_FLOW_TIMES 3
#define PREFETCH_RES_TYPE_MAX_SIZE 4
typedef struct {
	res_type_e types[PREFETCH_RES_TYPE_MAX_SIZE];
	uint16_t len;
} prefetch_res_item_t;

typedef struct {
	prefetch_res_item_t prefetch_res;
	res_type_e load_res;
} res_load_flow_mgr_t;


static res_load_flow_mgr_t xtts_post_flow[RES_LOAD_FLOW_TIMES];
static res_load_flow_mgr_t xtts_pre_flow[RES_LOAD_FLOW_TIMES];

static res_load_flow_manager_mode_t cur_mode;
static bool m_mode_changed = false;
static res_load_flow_manager_res_type_t m_cur_load_res_type = RES_LOAD_FLOW_MANAGER_RES_TYPE_MAX;

static res_fetch_mode_e convert_to_res_mgr_mode(res_load_flow_manager_mode_t mode) {
	res_fetch_mode_e res_mgr_mode;
	switch (mode)
	{
	case RES_LOAD_FLOW_MANAGER_MODE_OCR_TTS_TRANSLATE:
		res_mgr_mode = XTTS_PREPOSITION_MODE;
		break;
	case RES_LOAD_FLOW_MANAGER_MODE_OCR_TRANSLATE_TTS:
		res_mgr_mode = XTTS_POSTPOSITION_MODE;
		break;
	default:
		res_mgr_mode = XTTS_PREPOSITION_MODE;
		break;
	}
	return res_mgr_mode;
}

static res_type_e convert_to_res_manager_type(res_load_flow_manager_res_type_t type, res_type_e *res_mgr_type) {
	int ret = 0;

	switch (type)
	{
	case RES_LOAD_FLOW_MANAGER_RES_TYPE_OCR:
		*res_mgr_type = OCR_TOTAL;
		break;
	case RES_LOAD_FLOW_MANAGER_RES_TYPE_TTS:
		*res_mgr_type = XTTS_TOTAL;
		break;
	case RES_LOAD_FLOW_MANAGER_RES_TYPE_TRANSLATE:
		*res_mgr_type = TRANS_TOTAL;
		break;
	default:
		ret = -1;
		break;
	}
	return ret;
}

static void init_tts_pre_flow(void)
{
	xtts_pre_flow[0].load_res = OCR_TOTAL;
	xtts_pre_flow[0].prefetch_res.len = 2;
	xtts_pre_flow[0].prefetch_res.types[0] = OCR_TOTAL;
	xtts_pre_flow[0].prefetch_res.types[1] = XTTS_PARTA;

	xtts_pre_flow[1].load_res = XTTS_TOTAL;
	xtts_pre_flow[1].prefetch_res.len = 2;
	xtts_pre_flow[1].prefetch_res.types[0] = XTTS_PARTA;
	xtts_pre_flow[1].prefetch_res.types[1] = XTTS_PARTB;

	xtts_pre_flow[2].load_res = TRANS_TOTAL;
	xtts_pre_flow[2].prefetch_res.len = 1;
	xtts_pre_flow[2].prefetch_res.types[0] = TRANS_TOTAL;
}

static void init_tts_post_flow(void)
{
	xtts_post_flow[0].load_res = OCR_TOTAL;
	xtts_post_flow[0].prefetch_res.len = 2;
	xtts_post_flow[0].prefetch_res.types[0] = OCR_TOTAL;
	xtts_post_flow[0].prefetch_res.types[1] = TRANS_PARTA;

	xtts_post_flow[1].load_res = TRANS_TOTAL;
	xtts_post_flow[1].prefetch_res.len = 2;
	xtts_post_flow[1].prefetch_res.types[0] = TRANS_PARTA;
	xtts_post_flow[1].prefetch_res.types[1] = TRANS_PARTB;

	xtts_post_flow[2].load_res = XTTS_TOTAL;
	xtts_post_flow[2].prefetch_res.len = 1;
	xtts_post_flow[2].prefetch_res.types[0] = XTTS_TOTAL;
}

static res_load_flow_mgr_t* get_flow_mgr(res_load_flow_manager_mode_t mode, res_load_flow_manager_res_index_t index)
{
	res_load_flow_mgr_t* got_flow = NULL;
	if (index >= RES_LOAD_FLOW_TIMES) {
		return NULL;
	}

	switch (mode)
	{
	case RES_LOAD_FLOW_MANAGER_MODE_OCR_TTS_TRANSLATE:
		got_flow = &(xtts_pre_flow[index]);
		break;
	case RES_LOAD_FLOW_MANAGER_MODE_OCR_TRANSLATE_TTS:
		got_flow = &(xtts_post_flow[index]);
		break;
	default:
		break;
	}
	return got_flow;
}

static void init_flows(void) 
{
	init_tts_post_flow();
	init_tts_pre_flow();
}

static inline bool has_res_type_loaded(void)
{
	return m_cur_load_res_type != RES_LOAD_FLOW_MANAGER_RES_TYPE_MAX;
}

int res_load_flow_manager_set_mode(res_load_flow_manager_mode_t mode)
{
	if (cur_mode == mode) {
		return 0;
	}
	cur_mode = mode;
	m_mode_changed = true;
	if (has_res_type_loaded()) {
		return -1;
	}
	CLOGI("func:%s, set mode: %d", __FUNCTION__, mode);
#if CONFIG_PREFETCH_MANAGER
	res_manager_release_all();
	res_manager_mode_set(convert_to_res_mgr_mode(mode));
#endif
	return 0;
	
}


res_load_flow_manager_mode_t res_load_flow_manager_get_mode(void)
{
	return cur_mode;
}



int res_load_flow_manager_prefetch_res(res_load_flow_manager_res_index_t index)
{
	int ret = 0;
	res_load_flow_mgr_t *flow_mgr = get_flow_mgr(cur_mode, index);
	CLOGI("res_load_flow_manager_prefetch_res cur_mode: %d, index: %d", cur_mode, index);
	int prefetch_len = flow_mgr->prefetch_res.len;
	if (prefetch_len == 0){
		return -1;
	}
	for (size_t i = 0; i < flow_mgr->prefetch_res.len; i++)
	{
		CLOGI("res_load_flow_manager_prefetch_res prefetch type: 0x%02X", flow_mgr->prefetch_res.types[i]);
#if CONFIG_PREFETCH_MANAGER
		ret = res_manager_prefetch(flow_mgr->prefetch_res.types[i]);
		if (ret != 0) {
			CLOGW("res_load_flow_manager_prefetch_res res type 0x%02X, ret: %d", flow_mgr->prefetch_res.types[i], ret);
		}	
#endif
	}

	return 0;
}



int res_load_flow_manager_fetch_res(res_load_flow_manager_res_index_t index, uint32_t *out_res_ram_addr, uint32_t *out_res_size)
{
	int ret = 0;

	if (out_res_ram_addr == NULL || out_res_size == NULL){
		return -1;
	}
	res_load_flow_mgr_t *flow_mgr = get_flow_mgr(cur_mode, index);
	res_fetch_info_t info = {0};
	if (flow_mgr == NULL) {
		return -1;
	}



	int prefetch_len = flow_mgr->prefetch_res.len;
	if (prefetch_len == 0){
		return -1;
	}

	ret = res_manager_fetch(flow_mgr->load_res, &info);
	if (ret != 0) {
		return ret;
	}
	
	*out_res_ram_addr = info.ram_addr;
	*out_res_size = info.size;

	return 0;
}

int res_load_flow_manager_fetch_res_by_type(res_load_flow_manager_res_type_t type, uint32_t *out_res_ram_addr, uint32_t *out_res_size)
{
	int ret = 0;
	res_type_e res_type;
	if (out_res_ram_addr == NULL || out_res_size == NULL){
		return -1;
	}

	ret = convert_to_res_manager_type(type, &res_type);
	if (ret != 0) {
		return -2;
	}

	res_fetch_info_t info = {0};
#if CONFIG_PREFETCH_MANAGER
	ret = res_manager_fetch(res_type, &info);
	if (ret != 0) {
		return ret;
	}
#endif
	
	*out_res_ram_addr = info.ram_addr;
	*out_res_size = info.size;
	m_cur_load_res_type = type;

	return ret;
}

int res_load_flow_manager_init(uint32_t buf_addr, uint32_t buf_len)
{
	init_flows();

	res_manager_config_t cfg;
	cfg.buf_base = (uint32_t)buf_addr;
	cfg.buf_len = buf_len;

	return res_manager_init(&cfg);
}


int res_load_flow_manager_release(res_load_flow_manager_res_index_t index)
{
	int ret = 0;
	res_load_flow_mgr_t *flow_mgr = get_flow_mgr(cur_mode, index);

	if (flow_mgr == NULL) {
		return -1;
	}
#if CONFIG_PREFETCH_MANAGER
	ret = res_manager_release(flow_mgr->load_res);
	if (ret != 0) {
		return ret;
	}
#endif
	return 0;
}

static inline void clear_cur_load_res_type(void)
{
	m_cur_load_res_type = RES_LOAD_FLOW_MANAGER_RES_TYPE_MAX;
}

int res_load_flow_manager_release_res_by_type(res_load_flow_manager_res_type_t type)
{
	int ret = 0;
	res_type_e res_type;

	ret = convert_to_res_manager_type(type, &res_type);
	if (ret != 0) {
		return -2;
	}

#if CONFIG_PREFETCH_MANAGER
	ret = res_manager_release(res_type);
	if (ret != 0) {
		CLOGE("res_load_flow_manager_release_res_by_type res type 0x%02X, ret: %d", type, ret);
		return -1;
	}
#endif
	clear_cur_load_res_type();
	if (m_mode_changed) {
		res_manager_release_all();
		res_manager_mode_set(convert_to_res_mgr_mode(cur_mode));
		m_mode_changed = false;
	}
	

	return ret;
}




