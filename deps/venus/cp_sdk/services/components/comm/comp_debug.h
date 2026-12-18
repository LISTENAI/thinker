#ifndef __COMP_DEBUG__H__
#define __COMP_DEBUG__H__

#include <crc32_sw.h>

#if defined(CONFIG_COMPONENT_DEBUG_STREAM_DATA_CRC32)

#define CRC32_INIT(crc)  static uint32_t g_debug_crc32_##crc = 0
#define CRC32_RESET(crc)   {g_debug_crc32_##crc = 0;}
#define CRC32_UPDATE(crc,data,len)   {g_debug_crc32_##crc = crc32_ieee_update(g_debug_crc32_##crc,data,len);}
#define CRC32_GET_RESULT_WITH_INF(crc,func,prefix) { func("%s crc32 0x%x",prefix,g_debug_crc32_##crc);}

#else

#define CRC32_INIT(crc)  
#define CRC32_RESET(crc) 
#define CRC32_UPDATE(crc,data,len)
#define CRC32_GET_RESULT_WITH_INF(crc,func,prefix)
#endif

#endif