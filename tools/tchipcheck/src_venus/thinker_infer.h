/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdint.h>

int thinker_infer_init(void);

int thinker_infer_run(const int8_t *input_data, const uint32_t *input_sizes,
	uint32_t input_count);
