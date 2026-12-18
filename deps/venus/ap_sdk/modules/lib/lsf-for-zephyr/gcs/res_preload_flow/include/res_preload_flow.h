/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RES_PRELOAD_FLOW_MODE_OCR_TTS_TRANSLATION 0
#define RES_PRELOAD_FLOW_MODE_OCR_TRANSLATION_TTS 1

void res_preload_flow_set_mode(uint8_t mode);

void res_preload_flow_init(void);

#ifdef __cplusplus
}
#endif
