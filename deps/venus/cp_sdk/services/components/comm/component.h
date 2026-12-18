#ifndef __COMPONENT_H_
#define __COMPONENT_H_
#include <stddef.h>
#include <stdint.h>
#include "../utils/list.h"
#include "comp_res.h"
#include "xtensa/xos.h"
#include "../ipc/comp_ipc.h"

#define DECLARE_COMP_MODULE(init) __attribute__((__used__)) \
	__attribute__((section(".module_init"))) static void(*f##init)(void) = init


struct comp_control{
    int cmd;
};
typedef enum{
    COMP_DRIVER_TYPE_UNKNOWN = 0,
    COMP_DRIVER_TYPE_CSP,
    COMP_DRIVER_TYPE_WSP,
    COMP_DRIVER_TYPE_TRANSLATION,
    COMP_DRIVER_TYPE_SPD,
    COMP_DRIVER_TYPE_CSPS,
    COMP_DRIVER_TYPE_OCR,
    COMP_DRIVER_TYPE_XTTS,
    COMP_DRIVER_TYPE_WAKEUP,
    COMP_DRIVER_TYPE_FD,
    COMP_DRIVER_TYPE_THINKER,
    COMP_DRIVER_TYPE_HSD,
    COMP_DRIVER_TYPE_QRCODE,
}comp_driver_type_t;



typedef void (*comp_callbacks_t) (int type,void* data,uint32_t length,void* priv);

struct comp_driver_ops {
	struct comp_device *(*create)(void);
    int (*destroy)(struct comp_device* dev);
    int (*ipc)(struct comp_device* dev,void* ipc);
    int (*start)(struct comp_device* dev);
    int (*stop)(struct comp_device* dev);
    int (*prepare)(struct comp_device* dev,comp_res_info_t* res);
    int (*reset)(struct comp_device* dev);
    int (*params)(struct comp_device* dev,comp_ipc_params_t* params);
    int (*write)(struct comp_device* dev,uint8_t* data,uint32_t len);
    int (*buf_release)(struct comp_device* dev,uint32_t address);
    int (*read)(struct comp_device* dev,uint8_t* buffer,size_t size);
    int (*control)(struct comp_device* dev,comp_ipc_control_t* control);
    int (*register_cb)(struct comp_device* dev,int event,comp_callbacks_t cb,void* priv); 
};

struct comp_driver{
    comp_driver_type_t type;
    struct comp_driver_ops ops;
    struct comp_device* dev;
};

struct comp_ipc{
    int service_id;
    void (*send_sync)(struct comp_device* dev,int cmd,int comp_cmd,uint8_t flags,void* data,uint16_t len);
    XosSem complete_sem;
};

struct comp_device {
    int initialized;
    int idx;
    struct list_item list; /**< list of component device */
    struct comp_driver *driver;
    void *comp_data;
    struct comp_ipc* ipc_comp;
};

#define spin_lock(lock)
#define spin_unlock(lock)
#define spinlock_init(lock)
#define spinlock_t void*

struct comp_driver_list {
	struct list_item list;	/**< list of component drivers */
	spinlock_t lock;	/**< list lock */
};

struct comp_driver_info {
	struct comp_driver* driver;	/**< pointer to component driver */
	struct list_item list;		/**< list of component drivers */
};

struct comp_device_list {
	struct list_item list;	/**< list of component drivers */
	spinlock_t lock;	/**< list lock */
};


extern struct comp_driver_list* comp_drivers_get(void);
extern struct comp_device_list* comp_devices_get(void);
extern void sys_comp_init(void*);
extern int comp_register(struct comp_driver_info *drv);
extern void comp_unregister(struct comp_driver_info *drv);
#endif

