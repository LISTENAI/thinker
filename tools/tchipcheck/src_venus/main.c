/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/kernel.h>
#include <zephyr/devicetree.h>
#include <zephyr/sys/util.h>
#include <stdint.h>

#include "boot_cp.h"
#include "ic_message.h"
#include "resource_load.h"
#include "thinker_infer.h"
#include <listenai/app-res.h>
#include <zephyr/device.h>
#include <zephyr/sys/util.h>

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(app, CONFIG_APP_LOG_LEVEL);

#define CP_FLASH_BASE_ADDRESS        (0x68000000)
#define FLASH_CP_IMAGE_REGION_OFFSET DT_REG_ADDR(DT_NODE_BY_FIXED_PARTITION_LABEL(cp_code))
#define CP_BOOT_ADDRESS              (CP_FLASH_BASE_ADDRESS + FLASH_CP_IMAGE_REGION_OFFSET)
#define FLASH_BASE_ADDRESS            DT_REG_ADDR(DT_NODELABEL(flash0))
#define INPUT_FLASH_ADDRESS           (FLASH_BASE_ADDRESS + CONFIG_FLASH_RES_INPUT_DATA_ADDR)

#define THINKER_INPUT_BUFFER_SIZE \
	(THINKER_INPUT_SIZE + (THINKER_INPUT_COUNT - 1) * (CONFIG_DCACHE_LINE_SIZE - 1))

static Z_GENERIC_DOT_SECTION(psram_section) __aligned(CONFIG_DCACHE_LINE_SIZE)
	int8_t input_buffer[THINKER_INPUT_BUFFER_SIZE];

static const uint32_t input_sizes[THINKER_INPUT_COUNT] = { THINKER_INPUT_SIZES };

int main(void)
{
	int ret;

	boot_cp((const void *)CP_BOOT_ADDRESS);
	ic_message_init();

// #if defined(CONFIG_GCL_COMP_RES)
	components_resource_load();
// #endif /* CONFIG_GCL_COMP_RES */

	const int8_t *input_data = (const int8_t *)INPUT_FLASH_ADDRESS;
	uint32_t source_offset = 0;
	uint32_t buffer_offset = 0;

	for (uint32_t i = 0; i < THINKER_INPUT_COUNT; i++) {
		memcpy(input_buffer + buffer_offset, input_data + source_offset,
			input_sizes[i]);
		source_offset += input_sizes[i];
		if (i + 1 < THINKER_INPUT_COUNT) {
			buffer_offset = ROUND_UP(buffer_offset + input_sizes[i],
				CONFIG_DCACHE_LINE_SIZE);
		}
	}

	thinker_infer_init();
	
	LOG_INF("Input buffer address: 0x%x, total size: %u, count: %u",
		input_buffer, THINKER_INPUT_SIZE, THINKER_INPUT_COUNT);
	ret = thinker_infer_run(input_buffer, input_sizes, THINKER_INPUT_COUNT);
	if (ret < 0) {
		LOG_ERR("Thinker forward failed: %d", ret);
		return ret;
	}

	LOG_INF("Forward done, exiting...");

	return 0;
}
