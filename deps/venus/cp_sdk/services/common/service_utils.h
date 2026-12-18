#pragma once

#include "venus_log.h"

/**
 * @brief 计算数组元素个数
 * @param x 数组
 * @return 数组元素个数
 */
#ifndef COUNT
#define COUNT(x) (sizeof(x) / sizeof(x[0]))
#endif

#ifndef ASSERT
#define ASSERT(a)                      \
	if ((a) != true) {                 \
		CLOGD("ASSERT: %s", __func__); \
		while (1)                      \
			;                          \
	}
#endif
