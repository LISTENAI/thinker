#ifndef __VENUS_CP_APPLICATION_INCLUDE_HEADER__
#define __VENUS_CP_APPLICATION_INCLUDE_HEADER__

#include "sdkdef.h"
#include "sdkinc.h"

#include "ic_common.h"
#include "urpc_api.h"
#include "ic_stream.h"
// #include "ic_proxy.h"
#include "rpc_server.h"

#include "algo_lib.h"
#include "app_utils.h"
// #include "res_app.h"
#include "venus_log.h"
#include "assert.h"
#include "app_constants.h"
#include "version.h"

#define APP_VER_BRANCH          CMAKE_TARGET_BOARD

#define APP_VER_COMMIT          CMAKE_PROJECT_GIT_COMMIT
#define APP_VER_STRING          CMAKE_PROJECT_VERSION_FULL
#define APP_VER_TYPE            CMAKE_PROJECT_BUILD_TYPE
#define APP_VER_MAJOR		    CMAKE_PROJECT_VERSION_MAJOR
#define APP_VER_MINOR		    CMAKE_PROJECT_VERSION_MINOR
#define APP_VER_RESVE		    CMAKE_PROJECT_VERSION_RESVE
#define APP_VER_BUILD		    CMAKE_PROJECT_VERSION_BUILD

#define NSTR(R)				    #R
#define N2STR(R)			    NSTR(R)
#define BIT(NB)				    (1<<(NB))
#define BITS(HB,LB)			    ((2<<(HB))-(1<<(LB)))
#define ARRSIZE(arr)            (sizeof(arr) / sizeof(arr[0]))
#define ATALSECT(sect,align)    __attribute__((section(sect), aligned(align)))
#define ATSECT(sect)            __attribute__((section(sect)))
#define ALIGN(align)            __attribute__((aligned(align)))
#define __at_sys_info__         __attribute__((section(".sys.info"), used))

#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)

#define EVT_SYS_RDY 	        BIT(0)
#define EVT_A2C_RDY 	        BIT(1)
#define EVT_C2A_RDY 	        BIT(2)
#define EVT_RPC_RDY 	        BIT(3)
#define EVT_ACCOMM_RDY 	        BIT(4)
#define EVT_ALGO_RDY   	        BIT(5)
#define EVT_SCAN_SERVICE_RDY 	BIT(6)

#define EVT_RDY_MASK (EVT_A2C_RDY | EVT_C2A_RDY | EVT_RPC_RDY  | EVT_ACCOMM_RDY | EVT_ALGO_RDY | EVT_SCAN_SERVICE_RDY)
#define EVT_ALL_MASK			BITS(6, 0)

#define EN_ALGO_PROC_TASK  (0)

#endif//__VENUS_CP_APPLICATION_INCLUDE_HEADER__
