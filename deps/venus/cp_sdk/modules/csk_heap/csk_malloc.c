/*
 *
 * SPDX-License-Identifier: Apache-2.0
 */


#include <string.h>
#include "autoconf.h"
#include <xtensa/xos.h>
#include "sys_heap/sys_heap.h"
#include "sys_heap/heap.h"

#define HEAP_BYTES (CONFIG_CSK_HEAP_MEM_POOL_SIZE)
#define CSK_HEAP_ALIGN_BYTES_DEFAULT  (4)

static struct sys_heap csk_malloc_heap;
static struct XosMutex csk_heap_mutex;
static char csk_malloc_heap_mem[HEAP_BYTES];

#define CSK_HEAP_LOCK() xos_mutex_lock(&csk_heap_mutex)
#define CSK_HEAP_UNLOCK() xos_mutex_unlock(&csk_heap_mutex)


void csk_heap_prepare(void){

	sys_heap_init(&csk_malloc_heap, csk_malloc_heap_mem, sizeof(csk_malloc_heap_mem));
	xos_mutex_create(&csk_heap_mutex, 0,0);
}

void *csk_aligned_malloc(size_t size,uint32_t align)
{
	void *ret;
	CSK_HEAP_LOCK();
	ret = sys_heap_aligned_alloc(&csk_malloc_heap,align,size);
	CSK_HEAP_UNLOCK();

	return ret;
}

void *csk_aligned_calloc(size_t nmemb, size_t size,uint32_t align)
{
	void *ret;
	ret = csk_aligned_malloc(size,align);

	if (ret != NULL) {
		(void)memset(ret, 0, size);
	}	

	return ret;
}

void *csk_aligned_realloc(void *ptr, uint32_t requested_size,uint32_t align)
{
	void *ret;
	CSK_HEAP_LOCK();
	ret = sys_heap_aligned_realloc(&csk_malloc_heap, ptr,align,requested_size);

	CSK_HEAP_UNLOCK();

	return ret;
}

void *csk_malloc(size_t size)
{
	return csk_aligned_malloc(size,CSK_HEAP_ALIGN_BYTES_DEFAULT);
}

void *csk_calloc(size_t nmemb, size_t size)
{
	return csk_aligned_calloc(nmemb,size,CSK_HEAP_ALIGN_BYTES_DEFAULT);
}

void *csk_realloc(void *ptr, uint32_t requested_size)
{
	return csk_aligned_realloc(ptr,requested_size,CSK_HEAP_ALIGN_BYTES_DEFAULT);
}

void csk_free(void *ptr)
{
	CSK_HEAP_LOCK();
	
	sys_heap_free(&csk_malloc_heap, ptr);

	CSK_HEAP_UNLOCK();
}


void csk_heap_info(void)
{
	sys_heap_print_info(&csk_malloc_heap,0);

}

