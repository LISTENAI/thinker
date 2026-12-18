/*
* SPDX-License-Identifier: Apache-2.0
*/

#pragma once

#include <stdint.h>
#include <stddef.h>

#define GCL_HEAP_MALLOC_SRAM                (1 << 0)
#define GCL_HEAP_MALLOC_PSRAM               (1 << 1)
#define GCL_HEAP_MALLOC_32BYTE              (1 << 2)
#define GCL_HEAP_MALLOC_NOCACHE             (1 << 3)

#ifdef __cplusplus
extern "C" {
#endif

void *gcl_heap_caps_malloc(size_t size, uint32_t caps);
void *gcl_heap_caps_calloc(size_t n, size_t size, uint32_t caps);
void *gcl_heap_caps_realloc(void *mem, size_t new_size, uint32_t caps);
void gcl_heap_free(void *ptr);
size_t gcl_heap_caps_free_size(uint32_t caps);

static inline void *gcl_heap_malloc(size_t size)
{
    return gcl_heap_caps_malloc(size, GCL_HEAP_MALLOC_PSRAM);
}

static inline void *gcl_heap_calloc(size_t n, size_t size)
{
    return gcl_heap_caps_calloc(n, size, GCL_HEAP_MALLOC_PSRAM);
}

static inline void *gcl_heap_realloc(void *ptr, size_t bytes)
{
    return gcl_heap_caps_realloc(ptr, bytes, GCL_HEAP_MALLOC_PSRAM);
}

#ifdef __cplusplus
}
#endif
