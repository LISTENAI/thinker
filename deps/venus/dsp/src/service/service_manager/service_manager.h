#ifndef __APP_BOOT_TASK_H
#define __APP_BOOT_TASK_H

#include "stdint.h"

#ifdef __cplusplus
extern "C" {
#endif

#include <string.h>
#include <stdio.h>

#include <xtensa/xos.h>

typedef struct {
    uint32_t msg; // 消息标识
    uint32_t param; // 消息参数
    uint32_t param2; // 消息参数
} ctrl_msg_t;

typedef enum {
    e_service_null_step,
    e_service_scan_step,
    e_service_xtts_step,
    e_service_urpc_scan_step,
    e_service_xtts_stop_step,
    e_service_trans_stop_step,
    e_service_max_step,
} service_step_e;

typedef enum {
    e_service_state_fetchinit,
    e_service_state_ocr,
    e_service_state_xtts,
    e_service_state_trans,
    e_service_state_idle,
    e_service_state_max,
} service_status_e;

int32_t service_manager_task(void * arg, int32_t unused);

void service_manager_queue_init(void);

int scan_switch_request(ctrl_msg_t msg, uint32_t tick);

service_status_e work_service_status(service_status_e new);

#ifdef __cplusplus
}
#endif

#endif


