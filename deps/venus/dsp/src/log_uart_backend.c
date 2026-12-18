/*
 * uart_print.c
 *
 *  Created on: Sept. 4, 2020
 *
 */
#include "ClockManager.h"
#include "IOMuxManager.h"
#include "tinyprintf.h"
#include "venus_log.h"

#include "dw_uart_reg_venus.h"
#include "cmn_iomux_reg_venus.h"
#include "aon_iomux_reg_venus.h"
#include "cmn_sysctrl_reg_venus.h"

#include "venus_cp.h"

#include <stdio.h>
#include <stdarg.h>
#include <errno.h>
#include <sys/reent.h>

static DW_UART_RegDef *UART_Reg = NULL;

static inline float uart_compute_div(uint32_t baudrate, uint32_t clk)
{
	uint32_t tmp = 16 * baudrate;
	// 获得整数部分
	uint32_t div_i = clk / tmp;
	// 获得小数部分
	float div_f = ((float)clk / (float)tmp) - div_i;
	float div1 = div_i + (float)((uint32_t)(div_f * 16)) / 16.0;
	float div2 = div_i + (float)((uint32_t)(div_f * 16) + 1) / 16.0;

	int32_t err = clk - div1 * tmp;
	int32_t err2 = div2 * tmp - clk;
	if (err2 < 0) {
		err2 = err2 * (-1);
	}

	return err > err2 ? div2 : div1;
}

//static void stdout_putf(void *unused, char c)
static void uart_putf(void *unused, char c)
{
	UART_Reg->REG_THR.all = c;

	while (!UART_Reg->REG_LSR.bit.TEMT);
}

static void log_uart_backend_set_errno(struct _reent *r, int err)
{
	if (r) {
		r->_errno = err;
	}
	errno = err;
}

static uint32_t log_uart_backend_lock(void)
{
	return xos_disable_interrupts();
}

static void log_uart_backend_unlock(uint32_t interrupt_state)
{
	xos_restore_interrupts(interrupt_state);
}

static void log_uart_backend_putc(void *unused, char c)
{
	uint32_t interrupt_state;

	(void)unused;
	interrupt_state = log_uart_backend_lock();
	uart_putf(NULL, c);
	log_uart_backend_unlock(interrupt_state);
}

int printf(const char *format, ...)
{
	va_list args;

	va_start(args, format);
	logDbg2(format, args);
	va_end(args);

	return 0;
}

int puts(const char *str)
{
	logDbg("%s\n", str);
	return 0;
}

int _write_r(struct _reent *r, int fd, const void *buf, size_t len)
{
	if (fd != 1 && fd != 2) {
		log_uart_backend_set_errno(r, EBADF);
		return -1;
	}

	return logWrite(buf, len);
}

int fputc(int c, FILE *stream)
{
	(void)stream;

	unsigned char ch = c;
	return logWrite(&ch, 1) == 1 ? ch : EOF;
}

void log_uart_backend_init(putcf *putcf_ptr, int dbg, uint32_t baudrate)
{
	float div, div_f;
	uint32_t div_i;

	uint32_t uart_clock = 0;
	{
		// uartx tx iomux config
		// enable uartx clock & divider m/n == 1/1
#define IO_MUX ((CMN_IOMUX_RegDef *)CMN_IOMUX_BASE)
#define AON_IO_MUX ((AON_IOMUX_RegDef *)AON_IOMUX_BASE)
#define SYSTEM_CLK ((SYSCFG_RegDef *)CMN_SYSCTRL_BASE)

#define UART0_TX_IO_MUX_FUNC_SEL (0x2)
#define UART1_TX_IO_MUX_FUNC_SEL (0x3)
#define UART2_TX_IO_MUX_FUNC_SEL (0x3)
#define UART3_TX_IO_MUX_FUNC_SEL (0x4)

		switch (dbg) {
		case 0:
			IO_MUX->REG_PAD_GPIOB_10.bit.PAD_GPIOB_10_FSEL = UART0_TX_IO_MUX_FUNC_SEL;
			IO_MUX->REG_PAD_GPIOB_11.bit.PAD_GPIOB_11_FSEL = UART0_TX_IO_MUX_FUNC_SEL;

			SYSTEM_CLK->REG_UART_SDIO_CLK.bit.ENA_UART0_CLK = 0x1;
			UART_Reg = (DW_UART_RegDef *)UART0_BASE;
			uart_clock = CRM_GetUart0Freq();
			break;
		case 1:
			IO_MUX->REG_PAD_GPIOA_04.bit.PAD_GPIOA_04_FSEL = UART1_TX_IO_MUX_FUNC_SEL;

			SYSTEM_CLK->REG_UART_CLK_CFG.bit.ENA_UART1_CLK = 0x1;
			UART_Reg = (DW_UART_RegDef *)UART1_BASE;
			uart_clock = CRM_GetUart1Freq();
			break;
		case 2:
			IO_MUX->REG_PAD_GPIOB_10.bit.PAD_GPIOB_10_FSEL = UART2_TX_IO_MUX_FUNC_SEL;
			IO_MUX->REG_PAD_GPIOB_11.bit.PAD_GPIOB_11_FSEL = UART2_TX_IO_MUX_FUNC_SEL;

			SYSTEM_CLK->REG_UART_CLK_CFG.bit.ENA_UART2_CLK = 0x1;
			UART_Reg = (DW_UART_RegDef *)UART2_BASE;
			uart_clock = CRM_GetUart2Freq();
			break;
		case 3:
			IO_MUX->REG_PAD_GPIOA_12.bit.PAD_GPIOA_12_FSEL = UART3_TX_IO_MUX_FUNC_SEL;
			__HAL_CRM_UART3_CLK_ENABLE();

			UART_Reg = (DW_UART_RegDef *)CMN_UART_BASE;
			uart_clock = CRM_GetUart3Freq();
			break;
		case 4:
			IO_MUX->REG_PAD_GPIOA_07.bit.PAD_GPIOA_07_FSEL = CSK_IOMUX_FUNC_ALTER5;
			__HAL_CRM_UART3_CLK_ENABLE();

			UART_Reg = (DW_UART_RegDef *)CMN_UART_BASE;
			uart_clock = CRM_GetUart3Freq();
			break;
		}
	}

	// disable all
	UART_Reg->REG_IER.all = 0x0;

	UART_Reg->REG_LCR.bit.DLAB = 1;
	div = uart_compute_div(baudrate, uart_clock);
	div_i = (uint32_t)div;
	div_f = (div - div_i) * 16;

	UART_Reg->REG_LCR.all |= 0x80;

	UART_Reg->REG_DLL.all = (div_i >> 0) & 0xff;
	UART_Reg->REG_DLH.all = (div_i >> 8) & 0xff;
	UART_Reg->REG_DLF.bit.DLF = div_f;

	UART_Reg->REG_LCR.all &= (~0x80);

	UART_Reg->REG_LCR.bit.DLAB = 0;

	// disable parity
	UART_Reg->REG_LCR.bit.PEN = 0x0;

	// 8bit
	UART_Reg->REG_LCR.bit.DLS = 0x3;

	// one stop bit
	UART_Reg->REG_LCR.bit.STOP = 0x0;

	// set tx threshold
	UART_Reg->REG_FCR.all = (0x2 << 4);

	// enable fifo
	UART_Reg->REG_FCR.all |= 0x1;

	*putcf_ptr = log_uart_backend_putc;
}
