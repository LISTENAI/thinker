/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/toolchain.h>
#include <zephyr/devicetree.h>

#define APP_RES_DECLARE(name) Z_GENERIC_DOT_SECTION(name) static const unsigned char __used name[]

#define APP_RES_DT_ADDR(name) DT_REG_ADDR(DT_CHOSEN(resource_##name))
#define APP_RES_DT_SIZE(name) DT_REG_SIZE(DT_CHOSEN(resource_##name))
