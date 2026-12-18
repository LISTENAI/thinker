#include <string.h>

#include <zephyr/device.h>
#include <zephyr/sys/sys_heap.h>
#include <zephyr/sys/mutex.h>

#include "gcl_heap.h"
#include "heap.h"

//#define SRAM_BASE DT_REG_ADDR(DT_CHOSEN(zephyr_sram))
//#define SRAM_SIZE DT_REG_SIZE(DT_CHOSEN(zephyr_sram))
//#define PSRAM_BASE DT_REG_ADDR(DT_NODELABEL(psram_ap))
//#define PSRAM_SIZE DT_REG_SIZE(DT_NODELABEL(psram_ap))

#define GCL_HEAP_SRAM_SIZE                  CONFIG_GCL_HEAP_SRAM_SIZE
#define GCL_HEAP_PSRAM_SIZE                 CONFIG_GCL_HEAP_PSRAM_SIZE
#define GCL_HEAP_SRAM_NOCACHE_SIZE          CONFIG_GCL_HEAP_SRAM_NOCACHE_SIZE
#define GCL_HEAP_PSRAM_NOCACHE_SIZE         CONFIG_GCL_HEAP_PSRAM_NOCACHE_SIZE

Z_GENERIC_SECTION(.gcl_sram_heap) static char heap_sram_buffer[GCL_HEAP_SRAM_SIZE];
Z_GENERIC_SECTION(.gcl_psram_heap) static char heap_psram_buffer[GCL_HEAP_PSRAM_SIZE];
Z_GENERIC_SECTION(.gcl_sram_heap_nocache) static char heap_sram_buffer_nocache[GCL_HEAP_SRAM_NOCACHE_SIZE];
Z_GENERIC_SECTION(.gcl_psram_heap_nocache) static char heap_psram_buffer_nocache[GCL_HEAP_PSRAM_NOCACHE_SIZE];

static struct sys_heap gcl_heap_sram_cache;
static struct sys_heap gcl_heap_psram_cache;
static struct sys_heap gcl_heap_sram_nocahce;
static struct sys_heap gcl_heap_psram_nocache;
static struct sys_mutex gcl_heap_mutex;

extern char __gcl_sram_cache_start[];
extern char __gcl_sram_cache_end[];
extern char __gcl_psram_cache_start[];
extern char __gcl_psram_cache_end[];

extern char __gcl_sram_nocache_start[];
extern char __gcl_sram_nocache_end[];
extern char __gcl_psram_nocache_start[];
extern char __gcl_psram_nocache_end[];

static int gcl_heap_prepare(void)
{
    sys_mutex_init(&gcl_heap_mutex);
    sys_heap_init(&gcl_heap_sram_cache, heap_sram_buffer, GCL_HEAP_SRAM_SIZE);
    sys_heap_init(&gcl_heap_psram_cache, heap_psram_buffer, GCL_HEAP_PSRAM_SIZE);
    sys_heap_init(&gcl_heap_sram_nocahce, heap_sram_buffer_nocache, GCL_HEAP_SRAM_NOCACHE_SIZE);
    sys_heap_init(&gcl_heap_psram_nocache, heap_psram_buffer_nocache, GCL_HEAP_PSRAM_NOCACHE_SIZE);
    return 0;
}

static inline bool size_mul_overflow(size_t a, size_t b, size_t *result)
{
	return __builtin_mul_overflow(a, b, result);
}

static inline struct sys_heap *get_heap_by_addr(void *addr)
{
    if(addr >= (void*)&__gcl_sram_cache_start &&
        addr < (void *)&__gcl_sram_cache_end) {
        return &gcl_heap_sram_cache;
    } else if (addr >= (void*)&__gcl_psram_cache_start &&
                addr < (void *)&__gcl_psram_cache_end) {
        return &gcl_heap_psram_cache;
    } else if (addr >= (void*)&__gcl_sram_nocache_start &&
                addr < (void*)&__gcl_sram_nocache_end) {
        return &gcl_heap_sram_nocahce;
    } else if (addr >= (void*)&__gcl_psram_nocache_start &&
                addr < (void*)&__gcl_psram_nocache_end) {
        return &gcl_heap_psram_nocache;
    } else {
        return NULL;
    }
}

static inline struct sys_heap *get_heap_by_caps(uint32_t caps)
{
    if (caps & GCL_HEAP_MALLOC_SRAM) {
        if (caps & GCL_HEAP_MALLOC_NOCACHE) {
            return &gcl_heap_sram_nocahce;
        } else {
            return &gcl_heap_sram_cache;
        }
    } else if (caps & GCL_HEAP_MALLOC_PSRAM) {
        if (caps & GCL_HEAP_MALLOC_NOCACHE) {
            return &gcl_heap_psram_nocache;
        } else {
            return &gcl_heap_psram_cache;
        }
    } else {
        return NULL;
    }
}

static inline size_t get_align_by_caps(uint32_t caps)
{
    if (caps & GCL_HEAP_MALLOC_32BYTE) {
        return 32;
    } else {
        return 4;
    }
}

static void *heap_align_allocate(struct sys_heap *heap, size_t align, size_t size)
{
    sys_mutex_lock(&gcl_heap_mutex, K_FOREVER);
    void *ret = sys_heap_aligned_alloc(heap, align, size);
    __ASSERT(ret,"heap_align_allocate size %d failed, called by: 0x%08lx\n",
             size, (intptr_t)__builtin_return_address(0) - 2);
    if (ret == NULL && size != 0) {
        errno = ENOMEM;
    }
    sys_mutex_unlock(&gcl_heap_mutex);
    return ret;
}

static void *heap_align_reallocate(struct sys_heap *heap, void *ptr, size_t align, size_t size)
{
    sys_mutex_lock(&gcl_heap_mutex, K_FOREVER);
    void *ret = sys_heap_aligned_realloc(heap, ptr, align, size);
    __ASSERT(ret,"heap_align_reallocate size %d failed, called by: 0x%08lx\n",
             size, (intptr_t)__builtin_return_address(0) - 2);
    if (ret == NULL && size != 0) {
        errno = ENOMEM;
    }
    sys_mutex_unlock(&gcl_heap_mutex);
    return ret;
}

static void heap_free(void *ptr)
{
    sys_mutex_lock(&gcl_heap_mutex, K_FOREVER);
    sys_heap_free(get_heap_by_addr(ptr), ptr);
    sys_mutex_unlock(&gcl_heap_mutex);
}

static void get_alloc_info(struct z_heap *h, size_t *alloc_bytes,
			   size_t *free_bytes)
{
	chunkid_t c;

	*alloc_bytes = 0;
	*free_bytes = 0;

	for (c = right_chunk(h, 0); c < h->end_chunk; c = right_chunk(h, c)) {
		if (chunk_used(h, c)) {
			*alloc_bytes += chunksz_to_bytes(h, chunk_size(h, c));
		} else if (!solo_free_header(h, c)) {
			*free_bytes += chunksz_to_bytes(h, chunk_size(h, c));
		}
	}
}

void *gcl_heap_caps_malloc(size_t size, uint32_t caps)
{
    void *ret_ptr = NULL;
    size_t align = 0;
    struct sys_heap *heap = NULL;

    heap = get_heap_by_caps(caps);
    align = get_align_by_caps(caps);
    size = (size + align - 1) & ~(align - 1);
    ret_ptr = heap_align_allocate(heap, align, size);
    return ret_ptr;
}

void *gcl_heap_caps_calloc(size_t n, size_t size, uint32_t caps)
{
    size_t bounds;
	if (size_mul_overflow(n, size, &bounds)) {
		return NULL;
	}
    void *ptr = gcl_heap_caps_malloc(n * size, caps);
	if (ptr != NULL) {
		(void)memset(ptr, 0, bounds);
	}
	return ptr;
}

void *gcl_heap_caps_realloc(void *mem, size_t new_size, uint32_t caps)
{
    void *p = NULL;
    size_t align = 0;
    struct sys_heap *heap = NULL;

    heap = get_heap_by_caps(caps);
    align = get_align_by_caps(caps);
    new_size = (new_size + align - 1) & ~(align - 1);
    p = heap_align_reallocate(heap, mem, align, new_size);
    return p;
}

void gcl_heap_free(void *ptr)
{
    heap_free(ptr);
}

size_t gcl_heap_caps_free_size(uint32_t caps)
{
    size_t alloc_bytes, free_bytes = 0;
    struct sys_heap *heap = get_heap_by_caps(caps);
    get_alloc_info(heap->heap, &alloc_bytes, &free_bytes);
    return free_bytes;
}

SYS_INIT(gcl_heap_prepare, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
