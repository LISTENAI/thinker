/*
 *  Created on: Jan 26, 2019
 *      Author: Mrain
 */

#ifndef _APP_UTILS_H_
#define _APP_UTILS_H_

#include <stdbool.h>

#include "venus_log.h"

#define APP_ASSERT(a) \
    if ((a) != true) { \
        CLOGD("Error: assert: %s %d\r\n", __func__, __LINE__); \
        while(1); \
    }

#endif /* _APP_UTILS_H_ */
