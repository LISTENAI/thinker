#pragma once

#include <stddef.h>

#define pvPortMalloc(xSize) csk6_os_malloc(xSize)
#define vPortFree(pv)       csk6_os_free(pv)

void *csk6_os_malloc(size_t size);
void csk6_os_free(void *ptr);
void *csk6_os_calloc(size_t nmemb, size_t size);
