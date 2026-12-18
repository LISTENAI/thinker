#ifndef __COMP_MEM_H__
#define __COMP_MEM_H__

#include <stdint.h>

void *comp_mem_alloc_by_id(uint8_t id, uint32_t size);
void comp_mem_free_by_id(uint8_t id, void *ptr);

#endif
