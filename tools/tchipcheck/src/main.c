#include <stdio.h>
#include <string.h>

#include "log_print.h"
#include "chip.h"

#include "PowerManager.h"
#include "ClockManager.h"
#include "core_feature_base.h"
#include "luna.h"
#include "PSRAMManager.h"
#include "test_thinker.h"

#ifdef THINKER_USE_VENUSA
#include "venusa_ap.h"
#include "cache.h"
#else
#include "arcs_ap.h"
#include "opi_cpy/opi_psram_cpy.h"
#endif

#ifndef CONFIG_TEST_THINKER_INPUT_ADDR
#define CONFIG_TEST_THINKER_INPUT_ADDR 0
#endif
#ifndef CONFIG_TEST_THINKER_INPUT_SIZE
#define CONFIG_TEST_THINKER_INPUT_SIZE 0
#endif

int main(void)
{
#ifndef THINKER_USE_VENUSA
    /* Stop the AP watchdog: a long tForward would otherwise trigger a reset
     * mid-inference (the SDK boot stage stops it; bare metal must too). */
    IP_AP_WDT->REG_WREN.all = 0x5AA5;
    IP_AP_WDT->REG_CTRL.bit.EN = 0;

    /* Stop the always-on AON watchdog as well. */
    IP_AON_WDT->REG_STOP_PROTECT.all = 0x0;
    while (IP_AON_WDT->REG_AON_WDTTIMER_CTRL.bit.STOP_PROTECTED) {}
    IP_AON_WDT->REG_AON_WDTTIMER_CTRL.bit.STOP = 0x1;
    while (IP_AON_WDT->REG_AON_WDTTIMER_CTRL.bit.WDENABLED) {}
    IP_AON_WDT->REG_STOP_PROTECT.all = 0x1;
#endif

    __HAL_PMU_LUNA_RST_ENABLE();
    __HAL_CRM_LUNA_CLK_ENABLE();
    enable_GINT();
#ifdef CONFIG_TEST_THINKER_LOG_BAUD
    logInit(0, CONFIG_TEST_THINKER_LOG_BAUD);
#else
    logInit(0, 115200);
#endif

#ifdef THINKER_USE_VENUSA
    uint32_t psram_read_delay = 32;
    uint32_t psram_write_delay = 87;
    PSRAM_Initialize(&psram_read_delay, &psram_write_delay, 0);

    luna_init();
    /* This board's PSRAM hangs on long burst writes issued by D-cache
     * line evictions (memset/memcpy of multi-KB buffers deadlocks the AHB
     * path). The PSRAM controller itself was already trained by
     * PSRAMUnified_Initialize in _premain_init, so run the inference with
     * D-cache off: every PSRAM access is then a short direct AHB
     * transaction. */
    DisableDCache();
    __RWMB();
#else
    uint32_t psram_read_delay = 18;
    uint32_t psram_write_delay = 22;
    PSRAM_Initialize(&psram_read_delay, &psram_write_delay, 1);
    CLOGD("PSRAM_Initialize done");

    luna_init();
    dma_init(ALG_DMA_CH);
    EnableDCache();
    /* Match SDK startup: discard any PSRAM cache lines before inference. */
    HAL_InvalidateDCache_by_Addr((uint32_t *)0x28000000U, 0x800000U);
    __RWMB();
#endif

    CLOGD("Hello world, luna_init done, version=0x%08x luna_freq=%u",
          luna_version(), CRM_GetLunaFreq());

    thinker_generic_test(
        "test_thinker", (int8_t *)(uintptr_t)CONFIG_TEST_THINKER_MODEL_ADDR,
        CONFIG_TEST_THINKER_MODEL_SIZE,
        (const int8_t *)(uintptr_t)CONFIG_TEST_THINKER_INPUT_ADDR,
        CONFIG_TEST_THINKER_INPUT_SIZE, 1);

    while (1) {
    }
}
