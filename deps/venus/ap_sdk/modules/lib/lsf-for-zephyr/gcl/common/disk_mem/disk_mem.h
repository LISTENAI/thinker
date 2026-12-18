#ifndef __DISK_MEM_H__
#define __DISK_MEM_H__

int disk_memcpy(void *dst, void *src, uint32_t size);

#define DISK_MEM_BREAK_ANY_ONE 0xFFFFFFFF
void disk_mem_break_current_operate(uint32_t target);

enum {
	DISK_MEM_ERR_NONE = 0,
	DISK_MEM_ERR_BREAKED = -1,
	DISK_MEM_ERR_ACCESS_FAILED = -2,
	DISK_MEM_ERR_DMA_FAILED = -3,
};

void disk_mem_urpc_init(void);

#endif
