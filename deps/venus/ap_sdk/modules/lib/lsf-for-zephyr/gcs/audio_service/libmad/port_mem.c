#include "gcl_heap.h"

void *port_mem_malloc(size_t size)
{
    return gcl_heap_malloc(size);
}

void *port_mem_calloc(size_t n, size_t size)
{
    return gcl_heap_calloc(n, size);
}

void port_mem_free(void *ptr)
{
    return gcl_heap_free(ptr);
}
