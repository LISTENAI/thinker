/*
 * venus_log.h
 *
 *  Created on: 2020.10.27
 *      Author: USER
 */

#ifndef INCLUDE_DEBUG_VENUS_LOG_H_
#define INCLUDE_DEBUG_VENUS_LOG_H_

#include "xos.h"

#include <stdint.h>
#include <stdio.h>

extern void logInit(int dbg, uint32_t baudrate);
extern void logDbg(const char *format, ...);
extern void logDbg2(const char *format, va_list va);
extern size_t logWrite(const void *data, size_t len);

extern void tfp_printf(const char *fmt, ...);
#define TRACE(fmt, ...) tfp_printf(fmt "\r\n", ##__VA_ARGS__)
#define CLOG(fmt, ...) logDbg(fmt "\r\n", ##__VA_ARGS__)

#define CLOG_LEVEL_NONE 0
#define CLOG_LEVEL_ERROR 1
#define CLOG_LEVEL_WARN 2
#define CLOG_LEVEL_INFO 3
#define CLOG_LEVEL_DEBUG 4
#define CLOG_LEVEL_VERBOSE 5

#define CLOG_LEVEL_ERR CLOG_LEVEL_ERROR
#define CLOG_LEVEL_WRN CLOG_LEVEL_WARN
#define CLOG_LEVEL_INF CLOG_LEVEL_INFO
#define CLOG_LEVEL_DBG CLOG_LEVEL_DEBUG
#define CLOG_LEVEL_VBS CLOG_LEVEL_VERBOSE


#ifndef CLOG_LEVEL

#if defined(CONFIG_VENUS_LOG_LEVEL_NONE)
#define CLOG_LEVEL CLOG_LEVEL_NONE
#endif

#if defined(CONFIG_VENUS_LOG_LEVEL_ERROR)
#define CLOG_LEVEL CLOG_LEVEL_ERROR
#endif

#if defined(CONFIG_VENUS_LOG_LEVEL_WARN)
#define CLOG_LEVEL CLOG_LEVEL_WARN
#endif

#if defined(CONFIG_VENUS_LOG_LEVEL_INFO)
#define CLOG_LEVEL CLOG_LEVEL_INFO
#endif

#if defined(CONFIG_VENUS_LOG_LEVEL_DEBUG)
#define CLOG_LEVEL CLOG_LEVEL_DEBUG
#endif

#if defined(CONFIG_VENUS_LOG_LEVEL_VERBOSE)
#define CLOG_LEVEL CLOG_LEVEL_DEBUG
#endif

#endif

#ifndef CLOG_LEVEL
#define CLOG_LEVEL CLOG_LEVEL_INFO
#endif

#ifdef CONFIG_VENUS_LOG_OUTPUT_TAG
#if defined(CLOG_TAG)
#define CLOG_TAG_STRING CLOG_TAG ": "
#elif defined(LOG_TAG)
#define CLOG_TAG_STRING LOG_TAG ": "
#else
#define CLOG_TAG_STRING "undefined: "
#endif
#else
#define CLOG_TAG_STRING
#endif

#ifdef CONFIG_VENUS_LOG_OUTPUT_COLOR

#define CLOG_NONE_COLOR         "\e[0m" /* reset */
#define CLOG_ERROR_COLOR        "\e[0;31m" /* red */
#define CLOG_WARN_COLOR         "\e[0;33m" /* yellow */
#define CLOG_INFO_COLOR         "\e[0m" /* reset */
#define CLOG_DEBUG_COLOR        "\e[0;32m" /* green */
#define CLOG_VERBOSE_COLOR      "\e[0m" /* reset */

#else
#define CLOG_NONE_COLOR
#define CLOG_ERROR_COLOR
#define CLOG_WARN_COLOR
#define CLOG_INFO_COLOR
#define CLOG_DEBUG_COLOR
#define CLOG_VERBOSE_COLOR
#endif

#ifdef CONFIG_VENUS_LOG_OUTPUT_LEVEL
#define CLOG_LOG_LEVEL_NONE_STRING " [NON] "
#define CLOG_LOG_LEVEL_ERROR_STRING " [ERR] "
#define CLOG_LOG_LEVEL_WARN_STRING " [WRN] "
#define CLOG_LOG_LEVEL_INFO_STRING " [INF] "
#define CLOG_LOG_LEVEL_DEBUG_STRING " [DBG] "
#define CLOG_LOG_LEVEL_VERBOSE_STRING " [VBS] "
#else
#define CLOG_LOG_LEVEL_NONE_STRING
#define CLOG_LOG_LEVEL_ERROR_STRING 
#define CLOG_LOG_LEVEL_WARN_STRING
#define CLOG_LOG_LEVEL_INFO_STRING 
#define CLOG_LOG_LEVEL_DEBUG_STRING 
#define CLOG_LOG_LEVEL_VERBOSE_STRING
#endif

#if defined(CONFIG_VENUS_LOG_TIMESTAMP)
#define CLOG_(lvl, fmt, ...)                                                             \
	do {                                                                                 \
		if (CLOG_LEVEL >= lvl) {                                                         \
			uint32_t timestamp = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles()); \
			uint32_t msec = timestamp % 1000;                                            \
			timestamp /= 1000;                                                           \
			uint8_t sec = timestamp % 60;                                                \
			uint8_t min = timestamp / 60 % 60;                                           \
			uint32_t h = timestamp / 3600;                                               \
			CLOG("[%02d:%02d:%02d.%03d]" fmt, h, min, sec, msec, ##__VA_ARGS__);         \
		}                                                                                \
	} while (0)
#else
#define CLOG_(lvl, fmt, ...)                             \
	do {                                                 \
		if (CLOG_LEVEL >= lvl) CLOG(fmt, ##__VA_ARGS__); \
	} while (0)

#endif

#define CLOGE(fmt, ...)                                                                   \
	CLOG_(CLOG_LEVEL_ERR,                                                                 \
		CLOG_ERROR_COLOR CLOG_LOG_LEVEL_ERROR_STRING CLOG_TAG_STRING fmt CLOG_NONE_COLOR, \
		##__VA_ARGS__)
#define CLOGW(fmt, ...)                                                                 \
	CLOG_(CLOG_LEVEL_WRN,                                                               \
		CLOG_WARN_COLOR CLOG_LOG_LEVEL_WARN_STRING CLOG_TAG_STRING fmt CLOG_NONE_COLOR, \
		##__VA_ARGS__)
#define CLOGI(fmt, ...)                                                                 \
	CLOG_(CLOG_LEVEL_INF,                                                               \
		CLOG_INFO_COLOR CLOG_LOG_LEVEL_INFO_STRING CLOG_TAG_STRING fmt CLOG_NONE_COLOR, \
		##__VA_ARGS__)
#define CLOGD(fmt, ...)                                                                   \
	CLOG_(CLOG_LEVEL_DBG,                                                                 \
		CLOG_DEBUG_COLOR CLOG_LOG_LEVEL_DEBUG_STRING CLOG_TAG_STRING fmt CLOG_NONE_COLOR, \
		##__VA_ARGS__)
#define CLOGV(fmt, ...)                                                                       \
	CLOG_(CLOG_LEVEL_VBS,                                                                     \
		CLOG_VERBOSE_COLOR CLOG_LOG_LEVEL_VERBOSE_STRING CLOG_TAG_STRING fmt CLOG_NONE_COLOR, \
		##__VA_ARGS__)

#endif /* INCLUDE_DEBUG_VENUS_LOG_H_ */
