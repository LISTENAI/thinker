/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */


#ifndef __RES_LOAD_FLOW_MANAGER_H__
#define __RES_LOAD_FLOW_MANAGER_H__

#include <stdint.h>


typedef enum {
	RES_LOAD_FLOW_MANAGER_RES_TYPE_OCR,
	RES_LOAD_FLOW_MANAGER_RES_TYPE_TTS,
	RES_LOAD_FLOW_MANAGER_RES_TYPE_TRANSLATE,
	RES_LOAD_FLOW_MANAGER_RES_TYPE_MAX,
} res_load_flow_manager_res_type_t;

/**
 * prefetch flow of mode:
 * RES_LOAD_FLOW_MANAGER_MODE_OCR_TTS_TRANSLATE: OCR->TTS->TRANSLATE
 * RES_LOAD_FLOW_MANAGER_MODE_OCR_TRANSLATE_TTS: OCR->TRANSLATE->TTS
 */
typedef enum {
	RES_LOAD_FLOW_MANAGER_MODE_OCR_TTS_TRANSLATE,
	RES_LOAD_FLOW_MANAGER_MODE_OCR_TRANSLATE_TTS,
	RES_LOAD_FLOW_MANAGER_MODE_MAX
} res_load_flow_manager_mode_t;

typedef enum {
	RES_LOAD_FLOW_MANAGER_RES_INDEX_0,
	RES_LOAD_FLOW_MANAGER_RES_INDEX_1,
	RES_LOAD_FLOW_MANAGER_RES_INDEX_2,
	RES_LOAD_FLOW_MANAGER_RES_INDEX_MAX,
} res_load_flow_manager_res_index_t;

int res_load_flow_manager_set_mode(res_load_flow_manager_mode_t mode);

res_load_flow_manager_mode_t res_load_flow_manager_get_mode(void);

int res_load_flow_manager_init(uint32_t buf_addr, uint32_t buf_len);

int res_load_flow_manager_prefetch_res(res_load_flow_manager_res_index_t index);

int res_load_flow_manager_fetch_res(res_load_flow_manager_res_index_t index, uint32_t *out_res_ram_addr, uint32_t *out_res_size);

int res_load_flow_manager_release(res_load_flow_manager_res_index_t index);

int res_load_flow_manager_fetch_res_by_type(res_load_flow_manager_res_type_t type, uint32_t *out_res_ram_addr, uint32_t *out_res_size);

int res_load_flow_manager_release_res_by_type(res_load_flow_manager_res_type_t type);

#endif // __RES_LOAD_FLOW_MANAGER_H__

