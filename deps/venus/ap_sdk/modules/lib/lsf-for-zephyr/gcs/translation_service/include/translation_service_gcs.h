/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdint.h>
#include <string.h>
#include <stddef.h>

#define TRANSLATION_SERVICE_GCS_CB_EVENT_TEXT_RESULT_STREAM BIT(0) /*流式翻译结果事件*/
#define TRANSLATION_SERVICE_GCS_CB_EVENT_TEXT_RESULT_FINAL  BIT(1) /*最后的翻译结果事件*/
#define TRANSLATION_SERVICE_GCS_CB_EVENT_TEXT_COMPLETED	    BIT(2) /*翻译完成*/

typedef void (*translation_service_gcs_cb_t)(char *result);

int translation_service_gcs_init(void);

int translation_service_gcs_enable_focus_mgr(uint8_t focus_index);

int translation_service_gcs_set_result_callback(translation_service_gcs_cb_t cb);

int translation_service_gcs_translate(const char *text);

void translation_service_gcs_deinit(void);