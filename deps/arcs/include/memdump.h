/**
 ****************************************************************************************
 *
 * @file memdump.h
 *
 * @brief Memory dump modules
 *
 * Copyright (C) Listenai.com 2023
 *
 *
 ****************************************************************************************
 */

#ifndef _MEM_DUMP_H_
#define _MEM_DUMP_H_

/**
 ****************************************************************************************
 * @addtogroup MEMDUMP
 * @{
 * @name mem dump api
 * @{
 ****************************************************************************************
 */

/*
 * INCLUDE FILES
 ****************************************************************************************
 */
#include "chip.h"

/*
 * MACRO DEFINITIONS
 ****************************************************************************************
 */
#ifndef _EXT_RAM
#define _EXT_RAM __attribute__ ((section (".ramcode")))
#endif
#define DEV_FLASH_SIZE             0x200000
#define MEM_DUMP_SIZE              (CMN_RAM0_REGION_SIZE + CMN_RAM1_REGION_SIZE + \
                                    WIFI_RAM_REGION_SIZE)

#define FLASH_MDUMP_BASE    (CMN_FLASH_REGION + DEV_FLASH_SIZE - MEM_DUMP_SIZE)
#define MAX_MDUMP_ENTY      (3)

#define BUNDLE_SIZE_IN_LOG2 3
#define MAGIC_PATTERN (0xd47f2583)

/*
 * DEFINES
 ****************************************************************************************
 */
typedef enum {
    MDUMP_PATH_UART = 0,        // dump memory via UART
    MDUMP_PATH_FLASH,           // dump memory via FLASH
    MDUMP_PATH_SDIO,            // dump memory via SDIO
    MDUMP_PATH_USB,             // dump memory via USB
} MDUMP_PATH;

/*
 * TYPE DEFINITIONS
 ****************************************************************************************
 */

typedef struct {
    uint32_t src;
    uint32_t dst;
    uint32_t len;
} MDUMP_ENTRY;
/*@TRACE*/
/*
 * GLOBAL VARIABLE DEFINITIONS
 ****************************************************************************************
 */

/*
 * FUNCTION DEFINITIONS
 ****************************************************************************************
 */
int32_t memdump_process(MDUMP_PATH path);
/// @} mem dump api
/// @} MEMDUMP

#endif // _MEM_DUMP_H_
