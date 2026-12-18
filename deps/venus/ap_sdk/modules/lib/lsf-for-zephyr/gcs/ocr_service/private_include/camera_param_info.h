/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	int16_t x_shift;
	int16_t y_shift;
	uint16_t height;
	uint16_t width;
	uint8_t handmode;
	uint16_t version;
	uint16_t brightness;
} camera_hardinfo_t;


int camera_save_param_info(camera_hardinfo_t *camera_param);

int camera_get_param_info(camera_hardinfo_t *camera_param);

#ifdef __cplusplus
}
#endif
