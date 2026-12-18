#include "algo_lib.h"
#include "luna.h"
#include "res_app.h"

void sys_init(void)
{
    res_init();			// 资源管理器初始化

    // uint32_t dontChange = xos_disable_interrupts();
    // int ret = xos_register_interrupt_handler(5, luna_int_handler, NULL);
    // ASSERT(XOS_OK == ret, "xos_register_interrupt_handler(%d)", ret);
    // xos_restore_interrupts(dontChange);

    dma_init();
    luna_init();
    CLOGI("luna version:0x%x", luna_version());
}

int luna_printf(const char *fmt, ...)
{
    return 0;
}
