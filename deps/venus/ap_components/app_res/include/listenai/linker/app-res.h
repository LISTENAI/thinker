/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/linker/linker-tool.h>

#define APP_RES_SECTION(name, offset)                               \
    SECTION_PROLOGUE(.name, (CONFIG_FLASH_BASE_ADDRESS + offset), ) \
    {                                                               \
        KEEP(*(.name));                                             \
    }                                                               \
    GROUP_LINK_IN(FLASH)
