/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>
#include <gcl_cb_list.h>
#include <qrcode_gcl.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IS_IN_FLASH_AP(addr) (((uint32_t)addr >= 0x18000000) && ((uint32_t)addr < 0x18000000 + 32*1024*1024))
#define IS_IN_PSRAM_AP(addr) (((uint32_t)addr >= 0x30000000) && ((uint32_t)addr < 0x30000000 + 8*1024*1024))
#define IS_IN_RAM_AP(addr)   (((uint32_t)addr >= 0x80000) && ((uint32_t)addr < 0x80000 + 320*1024))

#define IS_IN_FLASH_CP(addr) (((uint32_t)addr >= 0x68000000) && ((uint32_t)addr < 0x68000000 + 32*1024*1024))
#define IS_IN_PSRAM_CP(addr) (((uint32_t)addr >= 0x60000000) && ((uint32_t)addr < 0x60000000 + 8*1024*1024))
#define IS_IN_RAM_CP(addr)   (((uint32_t)addr >= 0x20080000) && ((uint32_t)addr < 0x20080000 + 320*1024))

#define AP2CP_ADDRESS(addr) (IS_IN_PSRAM_AP(addr)?((uint32_t)addr + 0x30000000):(IS_IN_FLASH_AP(addr)?((uint32_t)addr + 0x50000000):(IS_IN_RAM_AP(addr)?((uint32_t)addr + 0x20000000):(addr))))
#define CPAP_ADDRESS(addr)  (IS_IN_PSRAM_CP(addr)?((uint32_t)addr - 0x30000000):(IS_IN_FLASH_CP(addr)?((uint32_t)addr - 0x50000000):(IS_IN_RAM_CP(addr)?((uint32_t)addr - 0x20000000):(addr))))

typedef enum {
    QRCODE_GCL_STATE_UNINIT = 0,
    QRCODE_GCL_STATE_INIT,
    QRCODE_GCL_STATE_PREPARE,
    QRCODE_GCL_STATE_START,
    QRCODE_GCL_STATE_STOP,
    QRCODE_GCL_STATE_RESET = QRCODE_GCL_STATE_INIT,
} qrcode_gcl_state_e;

typedef struct {
    qrcode_gcl_state_e state;
    qrcode_gcl_params_t params;
    gcl_cb_list_t event_callbacks;
} qrcode_gcl_handle_t;

#ifdef __cplusplus
}
#endif
