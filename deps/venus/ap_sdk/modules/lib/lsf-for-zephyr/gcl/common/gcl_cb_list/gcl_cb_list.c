#include <zephyr/kernel.h>

#include "errno_gcp.h"
#include "gcl_heap.h"
#include "gcl_cb_list.h"

struct gcl_cb {
    sys_slist_t cb_list;
    struct k_mutex mutex;
};

typedef struct {
    sys_snode_t node;
    gcl_event_cb_t cb;
    uint32_t events;
    void *arg;
} gcl_cb_list_item_t;

static inline gcl_cb_list_item_t *item_create(uint32_t events, gcl_event_cb_t cb, void *arg)
{
    gcl_cb_list_item_t *new_item = gcl_heap_caps_malloc(sizeof(gcl_cb_list_item_t), GCL_HEAP_MALLOC_SRAM);
    if (!new_item) {
        return NULL;
    }
    new_item->cb = cb;
    new_item->arg = arg;
    new_item->events = events;
    return new_item;
}

static inline void item_delete(gcl_cb_list_item_t *item)
{
    gcl_heap_free(item);
}

gcl_cb_list_t gcl_cb_list_create(void)
{
    struct gcl_cb *gcl_cb = gcl_heap_caps_malloc(sizeof(struct gcl_cb), GCL_HEAP_MALLOC_SRAM);
    if (gcl_cb == NULL) {
        return NULL;
    }
    sys_slist_init(&gcl_cb->cb_list);
    k_mutex_init(&gcl_cb->mutex);
    return (gcl_cb_list_t)gcl_cb;
}

int gcl_cb_event_dispatch(gcl_cb_list_t gcl_cb_list, uint32_t event, void *event_data, uint32_t event_data_len)
{
    int ret = -GCL_ERR_NOT_FOUND;
    struct gcl_cb *gcl_cb = gcl_cb_list;
    sys_slist_t *list = &gcl_cb->cb_list;
    gcl_cb_list_item_t *item, *tmp;

    k_mutex_lock(&gcl_cb->mutex, K_FOREVER);
    SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
        if (item->events & event) {
            item->cb(item->events & event, event_data, event_data_len, item->arg);
            ret = 0;
        }
    }
    k_mutex_unlock(&gcl_cb->mutex);
    return ret;
}

int gcl_cb_list_add_callback(gcl_cb_list_t gcl_cb_list, uint32_t events, gcl_event_cb_t callback, void *arg)
{
    struct gcl_cb *gcl_cb = gcl_cb_list;

    gcl_cb_list_item_t *new_cb = item_create(events, callback, arg);
    if (!new_cb) {
        return -GCL_ERR_NO_MEM;
    }
    k_mutex_lock(&gcl_cb->mutex, K_FOREVER);
    sys_slist_prepend(&gcl_cb->cb_list, &new_cb->node);
    k_mutex_unlock(&gcl_cb->mutex);
    return GCL_OK;
}

int gcl_cb_list_remove_callback(gcl_cb_list_t gcl_cb_list, gcl_event_cb_t callback)
{
    int ret = -GCL_ERR_NOT_FOUND;
    struct gcl_cb *gcl_cb = gcl_cb_list;
    sys_slist_t *list = &gcl_cb->cb_list;
    gcl_cb_list_item_t *item, *tmp;

    k_mutex_lock(&gcl_cb->mutex, K_FOREVER);
    SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
        if (item->cb == callback) {
            sys_slist_find_and_remove(list, &item->node);
            item_delete(item);
            ret = 0;
            break;
        }
    }
    k_mutex_unlock(&gcl_cb->mutex);
    return ret;
}

void gcl_cb_list_clean_callbacks(gcl_cb_list_t gcl_cb_list)
{
    struct gcl_cb *gcl_cb = gcl_cb_list;
    sys_slist_t *list = &gcl_cb->cb_list;
    gcl_cb_list_item_t *item, *tmp;

    k_mutex_lock(&gcl_cb->mutex, K_FOREVER);
    SYS_SLIST_FOR_EACH_CONTAINER_SAFE(list, item, tmp, node) {
        sys_slist_find_and_remove(list, &item->node);
        item_delete(item);
    }
    k_mutex_unlock(&gcl_cb->mutex);
}

void gcl_cb_list_delete(gcl_cb_list_t gcl_cb_list)
{
    gcl_cb_list_clean_callbacks(gcl_cb_list);
    gcl_heap_free(gcl_cb_list);
}
