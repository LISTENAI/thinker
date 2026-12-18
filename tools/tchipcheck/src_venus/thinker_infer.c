/*
 * Copyright (c) 2023 Anhui Listenai Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "thinker_infer.h"

#include <errno.h>

#include <zephyr/types.h>
#include <zephyr/toolchain.h>
#include <zephyr/sys/util.h>

#include "cache.h"
#include "gcs_thinker_service.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(thinker_infer, CONFIG_APP_LOG_LEVEL);

int thinker_infer_init(void)
{
	thinker_service_gcs_init();
	thinker_service_gcs_start();

	return 0;
}

int thinker_infer_run(const int8_t *input_data, const uint32_t *input_sizes,
	uint32_t input_count)
{
	tData inputs[THINKER_INPUT_COUNT] = {0};
	uint32_t input_offset = 0;
#if THINKER_DYNAMIC_SHAPE
	static const uint16_t input_dtypes[THINKER_INPUT_COUNT] = { THINKER_INPUT_DTYPES };
	static const uint32_t input_ndims[THINKER_INPUT_COUNT] = { THINKER_INPUT_NDIMS };
	static const uint32_t input_shapes[THINKER_INPUT_COUNT * 7] = {
		THINKER_INPUT_SHAPES
	};
#endif

	if (input_data == NULL || input_sizes == NULL || input_count == 0 ||
		input_count > THINKER_INPUT_COUNT) {
		LOG_ERR("invalid input arguments");
		return -EINVAL;
	}

	for (uint32_t i = 0; i < input_count; i++) {
		inputs[i].dptr_ = (void *)(input_data + input_offset);
#if THINKER_DYNAMIC_SHAPE
		if (input_ndims[i] == 0 || input_ndims[i] > 7) {
			LOG_ERR("invalid input[%u] rank: %u", i, input_ndims[i]);
			return -EINVAL;
		}
		inputs[i].dtype_ = input_dtypes[i];
		inputs[i].shape_.ndim_ = input_ndims[i];
		memcpy(inputs[i].shape_.dims_, &input_shapes[i * 7],
			sizeof(inputs[i].shape_.dims_));
#endif
		dcache_clean_range((unsigned long)inputs[i].dptr_,
			(unsigned long)inputs[i].dptr_ + input_sizes[i]);
		if (i + 1 < input_count) {
			input_offset = ROUND_UP(input_offset + input_sizes[i],
				CONFIG_DCACHE_LINE_SIZE);
		}
	}

	tData *output;
	uint32_t output_cnt;
	int ret;

#if THINKER_DYNAMIC_SHAPE
	ret = thinker_service_gcs_forward_ex(inputs, input_count, &output, &output_cnt,
		THINKER_GCS_FORWARD_UPDATESHAPE);
#else
	ret = thinker_service_gcs_forward(inputs, input_count, &output, &output_cnt);
#endif
	if (ret < 0) {
		LOG_ERR("thinker forward failed: %d", ret);
		return ret;
	}

	LOG_INF("Forward done, output count: %u", output_cnt);

	return 0;
}
