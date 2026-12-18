#include "appinc.h"
#include "task_stream.h"
// #include "task_algo.h"
#include "comm_service.h"

#include "ic_service.h"
#include "ic_message.h"
#include "res_service.h"

#include <xtensa/xtutil.h>
#include "autoconf.h"
#include "comp_context.h"

#include "ic_message.h"
#include "venus_cp.h"

#include "audio.h"

// #include <stdio.h>


#if CONFIG_PREFETCH_MANAGER
#include "res_load_flow_manager.h"
#include "res_manager.h"
#endif

#if defined(CONFIG_XTTS) || defined(CONFIG_SCANSERVICE) || defined(CONFIG_COMPONENT_TRANSLATION)
#include "service_manager.h"
#endif

#if CONFIG_XTTS
#include "xtts_service.h"
#endif

#if CONFIG_SCANSERVICE
#include "camera_probe.h"
#include "scan_service.h"
#include "scan_stream.h"
#include "scan_adjust_stream.h"
#endif

#if CONFIG_AUDIO_SERVICE
#include "AudioHardwareVenus.h"
#include "audio_server.h"
#include "lsf.h"
#endif /* CONFIG_AUDIO_SERVICE */

#if CONFIG_DISK_MEM
#include "disk_mem.h"
#endif

#include "comp_res.h"
#include "csk_malloc.h"
#include "auth.h"

#include "xos.h"
#include "xos_internal.h"

#if CONFIG_PREFETCH_MANAGER
static ALIGN(32) uint8_t res_manager_buf[FETCH_BUF_SIZE] __attribute__((section (".res_mgr.data"), aligned(4)));
#elif CONFIG_XTTS
ALIGN(32) uint8_t res_manager_buf[4301808] __attribute__((section (".res_mgr.data"), aligned(4)));
#endif

#if CONFIG_SCANSERVICE_DEBUG_MODE_DEDICATED_PSRAM
static ALIGN(32) uint8_t debug_mode_space[CONFIG_SCANSERVICE_DEBUG_MODE_DEDICATED_PSRAM_SIZE] __attribute__((section (".res_mgr.data")));
#endif

#if CONFIG_AUDIO_SERVICE
extern void AudioFlinger_prepareICStream(void);

AudioStreamOutVenus AudioStreamOutVenus_instance;
AudioStreamInVenus AudioStreamInVenus_instance;
#endif /* CONFIG_AUDIO_SERVICE */

static XosThread ics_c2a_tcb, ics_a2c_tcb, boot_task_tcb, algo_task_tcb, ac_comm_tcb, scan_task_tcb;
static ALIGN(4) uint8_t boot_task_stk[XCHAL_TOTAL_SA_SIZE + 0x2000];
static ALIGN(4) uint8_t ics_a2c_stk[XCHAL_TOTAL_SA_SIZE + 0x600];
static ALIGN(4) uint8_t ics_c2a_stk[XCHAL_TOTAL_SA_SIZE + 0x600];
static ALIGN(4) uint8_t algo_task_stk[XCHAL_TOTAL_SA_SIZE + 0x600];
static ALIGN(4) uint8_t ac_comm_task_stk[XCHAL_TOTAL_SA_SIZE + 0x600];
static ALIGN(4) uint8_t scan_task_stk[XCHAL_TOTAL_SA_SIZE + 0x600];

__attribute__((__noreturn__))
void _Assert(const char *file_line_expr, const char *func)
{
    CLOGE("assert@%s:%s", func, file_line_expr);
    while (1);
}

__attribute__((__noreturn__))
void XosFatalProc(int32_t code, const char *msg)
{
    CLOGE("os-fatal: code=%#x(%d) task=%s", (uint16_t)code, code, xos_thread_get_name(XOS_THREAD_SELF));
    while (1);
}

int32_t XosPrintProc(void *arg, const char *fmt, ...)
{
    extern void tfp_vprintf(const char *fmt, va_list ap);
    va_list ap;
    va_start(ap, fmt);
    tfp_vprintf(fmt, ap);
    va_end(ap);
    return XOS_OK;
}

extern void _init_reent_bss(void);

int32_t xosPrintf(void * arg, const char * fmt, ...)
{
    extern void tfp_vprintf(const char *fmt, va_list ap);
    va_list ap;
    va_start(ap, fmt);
    tfp_vprintf(fmt, ap);
    va_end(ap);
    return XOS_OK;
}

static int32_t app_boot_task(void *arg, int32_t wake)
{
    static XosEvent sysevt;
	int ret = -1;
	
    CLOGI("\r\n");
      _init_reent_bss();
    xos_event_create(&sysevt, EVT_ALL_MASK, 0);
    sys_init();
    auth_init();

#if CONFIG_AUDIO_SERVICE
    AudioStreamOutVenus_ctor(&AudioStreamOutVenus_instance);
    AudioStreamInVenus_ctor(&AudioStreamInVenus_instance);
#else /* CONFIG_AUDIO_SERVICE */
	audio_adc_init();
    audio_dac_init();
#endif /* CONFIG_AUDIO_SERVICE */

#if CONFIG_SCANSERVICE
    camera_probe_init();
#endif

    lsf_init();  // 内部已包含 ic_message_init()

#if CONFIG_AUDIO_SERVICE
    AudioFlinger_prepareICStream();
#endif /* CONFIG_AUDIO_SERVICE */

    lsf_connect();

#if CONFIG_AUDIO_SERVICE
    AudioServer_initialize();
    AudioServer_start();
#endif /* CONFIG_AUDIO_SERVICE */
#if CONFIG_SCANSERVICE
    unittest_icstream_producer_init();  // init IC scan stream
    scan_adjust_stream_producer_init(); // adjust image
#endif //#if CONFIG_SCANSERVICE

#if CONFIG_XTTS
    XttsService_prepareICStream(); // init xtts audio cp2ap stream
#endif

#if defined(CONFIG_XTTS) || defined(CONFIG_SCANSERVICE) || defined(CONFIG_COMPONENT_TRANSLATION)
    service_manager_queue_init();
#endif
    // // 1. init rcp handle
    // RPC_Server_init();  // rpc初始化, 以便挂接handler, 不启动

    // // 2. fill eps handle
    comp_context_init();
#ifdef CONFIG_RES_SERVICE
    res_service_init();
#endif

    IC_Service_init();   // 初始化服务, 共享对象放进去, 初始化内置rpc机制, 注册到rpc, 以便接收调用  // urpc_server_attach ep1 handle
    comm_service_init(); // 初始化＆间消息通信  // urpc_server_attach ep5 handle
    
#if CONFIG_SCANSERVICE
    scanservice_init(); // urpc_server_attach ep4
#endif //#if CONFIG_SCANSERVICE

    // // 3. init ic stream
#if CONFIG_AUDIO_PLAY_RECORD
    #if CONFIG_AUDIO_SERVICE
    #error "CONFIG_AUDIO_PLAY_RECORD and CONFIG_AUDIO_SERVICE can not be defined at the same time"
    #endif /* CONFIG_AUDIO_SERVICE */
    aus_stream_init();  // 初始化 IC audio stream
#endif

    // // 4. server accept
    // RPC_Server_Start(); // rpc启动, 并与client同步
#if CONFIG_PREFETCH_MANAGER
    res_load_flow_manager_set_mode(RES_LOAD_FLOW_MANAGER_MODE_OCR_TTS_TRANSLATE);
    res_manager_config_t cfg;
    cfg.buf_base = (uint32_t)res_manager_buf;
    cfg.buf_len = FETCH_BUF_SIZE;
    res_load_flow_manager_init(cfg.buf_base, cfg.buf_len);

    res_load_flow_manager_prefetch_res(RES_LOAD_FLOW_MANAGER_RES_INDEX_0);
#endif

    // _TransService_connectICStream();
    /*wait resource upate*/
#if CONFIG_RES_SYNC_BY_AP
    comp_resource_wait_for_update();
#endif

    // ret = xos_thread_create(&algo_task_tcb, 0, algo_proc_task, (void *)&sysevt
    //     , "algo", algo_task_stk, sizeof(algo_task_stk), TASK_PRIO_NORMAL, NULL, 0);
    // ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);
    ret = xos_thread_create(&ics_a2c_tcb, 0, ics_a2c_task, (void *)&sysevt
        , "ap2cp", ics_a2c_stk, sizeof(ics_a2c_stk), TASK_PRIO_ABOVE_NORMAL, NULL, 0);
    ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);

#if (!defined(CONFIG_COMPONENT_CSP)) && (!defined(CONFIG_COMPONENT_WSP)&& (!defined(CONFIG_COMPONENT_WAKEUP)))
    ret = xos_thread_create(&ics_c2a_tcb, 0, ics_c2a_task, (void *)&sysevt
        , "cp2ap", ics_c2a_stk, sizeof(ics_c2a_stk), TASK_PRIO_NORMAL, NULL, 0);
    ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);
#endif

    ret = xos_thread_create(&ac_comm_tcb, 0, ac_comm_task, (void *)&sysevt
        , "accom", ac_comm_task_stk, sizeof(ac_comm_task_stk), TASK_PRIO_NORMAL, NULL, 0);
    ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);

#if defined(CONFIG_XTTS) || defined(CONFIG_SCANSERVICE) || defined(CONFIG_COMPONENT_TRANSLATION)
    ret = xos_thread_create(&scan_task_tcb, 0, service_manager_task, (void *)&sysevt
        , "scan", scan_task_stk, sizeof(scan_task_stk), TASK_PRIO_ABOVE_NORMAL, NULL, 0);
    ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);
#endif

#if CONFIG_COMPONENT_OCR
    xos_event_set(&sysevt, EVT_RPC_RDY);
    xos_event_wait_all(&sysevt, EVT_SCAN_SERVICE_RDY);
    xos_event_set(&sysevt, EVT_SYS_RDY);

#if CONFIG_SCANSERVICE
    ScanService_initialize();
    ScanService_start();  //main to scandone: 44ms
#endif //#if CONFIG_SCANSERVICE
    comm_service_notify_event(COMM_SVC_EVT_SCAN_DONE, NULL, 0);
#endif

#if CONFIG_COMPONENT_SPD
    // xos_event_set(&sysevt, EVT_RPC_RDY);
    // xos_event_set(&sysevt, EVT_SYS_RDY);
#endif

#if CONFIG_AUDIO_PLAY_RECORD
    xos_event_set(&sysevt, EVT_RPC_RDY);
    xos_event_set(&sysevt, EVT_SYS_RDY);
#endif
    tfp_printf("ready!!!\n");

#if CONFIG_XTTS
    XttsService_initialize();
#endif

#if CONFIG_COMPONENT_OCR
#if CONFIG_SCANSERVICE_DEBUG_MODE
#if CONFIG_SCANSERVICE_DEBUG_MODE_NORMAL
    scanservice_debug_mode_init(res_manager_buf, FETCH_BUF_SIZE);
#elif CONFIG_SCANSERVICE_DEBUG_MODE_4M_PSRAM
    uint8_t *buf = (uint8_t *)(0x60000000 + 4 * 1024 * 1024);
    scanservice_debug_mode_init(buf, 4 * 1024 * 1024);
#elif CONFIG_SCANSERVICE_DEBUG_MODE_DEDICATED_PSRAM
    scanservice_debug_mode_init(debug_mode_space, CONFIG_SCANSERVICE_DEBUG_MODE_DEDICATED_PSRAM_SIZE);
#endif
#endif
#endif
    xos_thread_delete(XOS_THREAD_SELF);
    return 0;
}

#if defined(WITHOUT_BUILD_TIME)

#define APP_BANNER_DESC                                                                            \
	"==========APPLICTION INFO==========\r\n"                                                  \
	"board   :" APP_VER_BRANCH "\r\n"                                                          \
	"version :" APP_VER_STRING "." APP_VER_TYPE "\r\n"                                         \
	"commit  :" APP_VER_COMMIT
#else
#define APP_BANNER_DESC                                                                            \
	"==========APPLICTION INFO==========\r\n"                                                  \
	"board   :" APP_VER_BRANCH "\r\n"                                                          \
	"version :" APP_VER_STRING "." APP_VER_TYPE "\r\n"                                         \
	"date    :" __DATE__ "." __TIME__ "\r\n"                                                   \
	"commit  :" APP_VER_COMMIT
#endif

static const char __sysinfo__[] = APP_BANNER_DESC;

static void app_banner()
{
    TRACE("%s", __sysinfo__);
}

int main(void)
{
#if CONFIG_SCANPEN_CAMERA_HAS_POWER
    /**
     * TODO:
     * since hardware developers want to turn on the power as soon as possible,
     * they have to configure IO here
     */
    IOMuxManager_PinConfigure(CAM_SEN_PWR_EN_PAD_GRP, CAM_SEN_PWR_EN_PIN, CAM_SEN_PWR_EN_FUNC);
    GPIO_SetDir(GPIOA(), GPIO_BIT(CAM_SEN_PWR_EN_PIN), CSK_GPIO_DIR_OUTPUT);
    GPIO_PinWrite(GPIOA(), GPIO_BIT(CAM_SEN_PWR_EN_PIN), 1);
#endif

#if CONFIG_CSK_HEAP
    csk_heap_prepare();
#endif
    /* See at xos_exception_custom_handle.c */
    extern void xos_exception_custom_handle_init(void);
    xos_exception_custom_handle_init();

    //ap main --> cp main: 38.7ms
    xthal_set_cache_prefetch(XTHAL_DCACHE_PREFETCH_OFF);
    __HAL_CRM_NPU_CLK_ENABLE();
    if (IP_SYSCTRL->REG_SW_RESET_NPU.all) IP_SYSCTRL->REG_SW_RESET_NPU.all = 0xCAFE000C;

 // set PSRAM priorities for all masters
    // IP_PSRAMC->REG_PRIO_CTRL.all = 0xF; // NPU INST & DATA, CP core, CP DMAC first

    xos_set_clock_freq(CRM_GetCpFreq());
    xos_register_fatal_error_handler(XosFatalProc);

    logInit(CONFIG_LOG_UART_INDEX, CONFIG_LOG_UART_BAUD_RATE); // UART0:GPA3 UART1:GPA4 UART2:GPB6
    app_banner();
    // setbuf(stdout, NULL);
    // setbuf(stderr, NULL);

    int ret = xos_thread_create(&boot_task_tcb, 0, app_boot_task, 0
        , "boot", boot_task_stk, sizeof(boot_task_stk), TASK_PRIO_ABOVE_NORMAL, NULL, 0);
    ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);

    xos_start_system_timer(0, xos_get_clock_freq() / 100);
    xos_start(0);

    return -1; // should never get here
}
