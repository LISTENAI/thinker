#ifndef _LS_QRCODE_DEFINES_H_
#define _LS_QRCODE_DEFINES_H_

#if defined(WIN32) || defined(linux)
#define USE_DEBUG				(0)
#define USE_CRC32				(1)
#define USE_PERF				(0)
#define USE_FAST_EXP			(0)
#else 
#define USE_DEBUG				(0)
#define USE_CRC32				(1)
#define USE_PERF				(0)
#define USE_FAST_EXP			(1)
#endif

#define MAX_QRCODE_RES_NUMS (5)
#define MAX_QRCODE_RES_TYPE (5)
#define QRCODE_MAX_PAYLOAD	(8896)

#endif //_IFR_DEFINES_H_
