/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SCANSTREAM_FRAMETYPE_ERROR = 0,
    SCANSTREAM_FRAMETYPE_BEGIN_OF_STREAM,
    SCANSTREAM_FRAMETYPE_NORMAL,
    SCANSTREAM_FRAMETYPE_END_OF_STREAM,
};

void ocr_stream_init(void);
int ocr_stream_release_frame(void *frame);
int ocr_stream_acquire_frame(void **frame);
int ocr_stream_check_frametype(void *pFrame, int *out_frameType);

#ifdef __cplusplus
}
#endif
