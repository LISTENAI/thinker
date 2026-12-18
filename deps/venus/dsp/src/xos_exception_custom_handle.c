
#define XOS_INCLUDE_INTERNAL 1
#include "xos.h"
#include "xos_internal.h"
#include "stdint.h"

static char *xtensa_exccause(unsigned int cause_code)
{
	switch (cause_code) {
	case 0:
		return "illegal instruction";
	case 1:
		return "syscall";
	case 2:
		return "instr fetch error";
	case 3:
		return "load/store error";
	case 4:
		return "level-1 interrupt";
	case 5:
		return "alloca";
	case 6:
		return "divide by zero";
	case 8:
		return "privileged";
	case 9:
		return "load/store alignment";
	case 12:
		return "instr PIF data error";
	case 13:
		return "load/store PIF data error";
	case 14:
		return "instr PIF addr error";
	case 15:
		return "load/store PIF addr error";
	case 16:
		return "instr TLB miss";
	case 17:
		return "instr TLB multi hit";
	case 18:
		return "instr fetch privilege";
	case 20:
		return "inst fetch prohibited";
	case 24:
		return "load/store TLB miss";
	case 25:
		return "load/store TLB multi hit";
	case 26:
		return "load/store privilege";
	case 28:
		return "load prohibited";
	case 29:
		return "store prohibited";
	case 32:
	case 33:
	case 34:
	case 35:
	case 36:
	case 37:
	case 38:
	case 39:
		return "coprocessor disabled";
	default:
		return "unknown/reserved";
	}
}

static void xos_custom_exception_handler(XosExcFrame *arg)
{
	XosThread *thread = xos_thread_id();
	const char *errmsg = "unhandled";
	extern void tfp_printf(const char *fmt, ...);

#if XOS_OPT_STACK_CHECK
	if (((void *)(&thread) < thread->stack_base) || ((void *)(&thread) >= thread->stack_end)) {
		errmsg = "possible stack overrun";
	}
#endif
	xos_disable_interrupts();
	extern void log_uart_flush(void);

	log_uart_flush();
	tfp_printf("\r\n");
    tfp_printf("\r\n");
	tfp_printf("** ERROR: exception (%x) in thread '%s' (%s) **\r\n", arg->exccause,
		   thread->name, errmsg);
	char *exccause = xtensa_exccause(arg->exccause);

	tfp_printf("***************EXCEPTION INFO***************\r\n");
	tfp_printf("exccause:%s\r\n", exccause);
	tfp_printf("pc:%x\r\n", arg->pc);
	tfp_printf("a0:%x\r\n", arg->a0);
	tfp_printf("ps:%x\r\n", arg->ps);
	tfp_printf("a2:%x\r\n", arg->a2);
	tfp_printf("a3:%x\r\n", arg->a3);
	tfp_printf("a4~a7:%x, %x, %x, %x\r\n", arg->areg[0], arg->areg[1], arg->areg[2],
		   arg->areg[3]);
	tfp_printf("\r\n");
	while (1) {
	}
}

void xos_exception_custom_handle_init(void)
{
	uint32_t i;
	for (i = 0; i < XCHAL_EXCCAUSE_NUM; i++) {
		xos_register_exception_handler(i, xos_custom_exception_handler);
	}
}
