#include <string.h>
#include "component.h"
#include "../ipc/comp_ipc.h"
#define CLOG_LEVEL              CLOG_LEVEL_VBS
#include "venus_log.h"

struct comp_context {
    
    struct comp_driver_list comp_drivers;
    struct comp_device_list comp_devices;
};


static struct comp_context comp_context;

static struct comp_context* comp_context_get(void){
    return &comp_context;
}

struct comp_driver_list* comp_drivers_get(void){
    return &comp_context_get()->comp_drivers;
}


struct comp_device_list* comp_devices_get(void){
    return &comp_context_get()->comp_devices;
}

int comp_register(struct comp_driver_info *drv)
{
	struct comp_driver_list *drivers = comp_drivers_get();

	spin_lock(&drivers->lock);
	list_item_prepend(&drv->list, &drivers->list);
	spin_unlock(&drivers->lock);

	return 0;
}

void comp_unregister(struct comp_driver_info *drv)
{
	struct comp_driver_list *drivers = comp_drivers_get();

	spin_lock(&drivers->lock);
	list_item_del(&drv->list);
	spin_unlock(&drivers->lock);
}

static inline void sys_component_module_init(void){
	extern intptr_t _comp_module_init_start;
	extern intptr_t _comp_module_init_end;
	intptr_t *module_init = (intptr_t *)(&_comp_module_init_start);

	for (; module_init < (intptr_t *)&_comp_module_init_end; ++module_init){ 
		((void(*)(void))(*module_init))();
	}		
}

void sys_comp_init(void* unused)
{
    struct comp_context* context;
	
	CLOGD("[%s %d]system components init.\n",__FUNCTION__,__LINE__); 

    context = comp_context_get();
    
	memset(context,0,sizeof(struct comp_context));

	list_init(&context->comp_drivers.list);
	spinlock_init(&context->comp_drivers.lock);

	list_init(&context->comp_devices.list);
	spinlock_init(&context->comp_devices.lock);
    sys_component_module_init();
	comp_resource_init();
#if (CONFIG_COMPONENT_IPC)
	comp_ipc_init();
#endif
}
