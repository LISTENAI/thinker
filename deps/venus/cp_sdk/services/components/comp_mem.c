#include <stddef.h>
#include <stdint.h>

static uint8_t comp_mem_pool[CONFIG_COMPONENT_MEM_SIZE] __attribute__((section (".res_mgr.data"), aligned(32))) = {0};

void *comp_mem_alloc_by_id(uint8_t id, uint32_t size)
{
    (void)id;

    if (size > sizeof(comp_mem_pool)) {
        return NULL;
    }

    return comp_mem_pool;
}

void comp_mem_free_by_id(uint8_t id, void *ptr)
{
    (void)ptr;
}
