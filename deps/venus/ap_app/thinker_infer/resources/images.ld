/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <listenai/linker/app-res.h>

APP_RES_SECTION(venus_cp, CONFIG_FLASH_RES_CP_ADDR)

#if defined(CONFIG_CAPABILITY_THINKER)
APP_RES_SECTION(thinker_model, CONFIG_FLASH_RES_THINKER_MODEL_ADDR)
#endif /* CONFIG_CAPABILITY_THINKER */

APP_RES_SECTION(input_data, CONFIG_FLASH_RES_INPUT_DATA_ADDR)
