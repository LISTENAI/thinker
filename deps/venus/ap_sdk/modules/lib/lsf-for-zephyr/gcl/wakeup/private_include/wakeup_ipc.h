/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once

#include <stdint.h>
#include <wakeup_gcl.h>
#include <gcl_cb_list.h>

#ifdef __cplusplus
extern "C" {
#endif

#define _CACHE_LINE_BYTES  (32)

/*components global commands  AP <-> CP*/
#define COMP_CONTEXT_IPC_GLB_REPLY   (0x00)

/*components global commands  AP ->  CP*/
#define COMP_CONTEXT_IPC_GLB_NEW     (0x01)
#define COMP_CONTEXT_IPC_GLB_FREE    (0x02)
#define COMP_CONTEXT_IPC_GLB_CONTROL (0x03)

/*components global commands  CP ->  AP*/
#define COMP_CONTEXT_IPC_GLB_NOTIFY   (0x01)

/*components commands  AP ->  CP*/
#define COMP_IPC_CMD_PREPARE             (0x00)  /*load resource ,init memory ...*/
#define COMP_IPC_CMD_RESET               (0x01)  /*free resource ,free memory ...*/
#define COMP_IPC_CMD_START               (0x02)  
#define COMP_IPC_CMD_STOP                (0x03)
#define COMP_IPC_CMD_PARAMS              (0x04)
#define COMP_IPC_CMD_STREAM_WR           (0x05)
#define COMP_IPC_CMD_STREAM_BUF_RELEASE  (0x06)
#define COMP_IPC_CMD_CONTROL             (0x07)

/*components commands  CP ->  AP*/
#define WAKEUP_IPC_CMD_NOTIFY_STARTED      (0x01)
#define WAKEUP_IPC_CMD_NOTIFY_STOPED       (0x02)
#define WAKEUP_IPC_CMD_NOTIFY_ABORTED      (0x03)
#define WAKEUP_IPC_CMD_NOTIFY_STREAM_EVENT (0x04)
#define WAKEUP_IPC_CMD_NOTIFY_RESULT       (0x05)
#define WAKEUP_IPC_CMD_NOTIFY_PAUSED       (0x06)
#define WAKEUP_IPC_CMD_NOTIFY_RESUMED      (0x07)
#define WAKEUP_IPC_CMD_NOTIFY_MODE_CHANGED (0x08)

/*components ipc flash define*/
#ifndef BIT
#define BIT(x)                 (1<<x)
#endif
#define IPC_HEADER_REQ_REPALY        BIT(4)
#define IPC_HEADER_GLB_CMD(cmd)      (cmd & 0x0f)

#define WAKEUP_CONTROL_ENGINE_PAUSE (3)
#define WAKEUP_CONTROL_ENGINE_RESUME (4)
#define WAKEUP_CONTROL_ENGINE_CHANGE_MODE (5)
#define WAKEUP_CONTROL_ENGINE_MIC_GAIN (6)
#define WAKEUP_CONTROL_ENGINE_REF_GAIN (7)
#define WAKEUP_CONTROL_ENGINE_DEBUG_MODE_EN (8)

#define WAKEUP_CONTROL_ENGINE_MODE_RECOGNITION (0)
#define WAKEUP_CONTROL_ENGINE_MODE_WAKEUP      (1)
#define WAKEUP_CONTROL_ENGINE_MODE_WAKEUP_CAE_RECOGNITION (2)

typedef struct {
	union{
		uint8_t glb_cmd;
		struct{
			uint8_t cmd:4; 			/*global cmd*/
			uint8_t req_reply:1; 	/*request global reply*/
			uint8_t reserved:3;  	/*reserved*/
		}hdr;
	};

	uint8_t comp_type;
	uint8_t comp_cmd;
    union {
        struct{
            uint8_t flags;
        }req;
        struct{
            uint8_t err;
        }reply;
    };
	
	uint16_t len;
	uint32_t address;
} __attribute__((packed)) ipc_components_message_t;

typedef struct {
	int control;
	uint32_t len;
	uint8_t data[0];
} __attribute__((packed))wakeup_ipc_control_t;

typedef struct {
	uint32_t flags;
	uint32_t len;
	uint8_t data[0];
} __attribute__((packed))wakeup_ipc_params_t;

typedef struct {
	int event;
	uint32_t len;
	uint8_t data[0];
} __attribute__((packed))wakeup_ipc_notify_t;

int wakeup_ipc_init(gcl_cb_list_t callbacks);
int wakeup_ipc_comp_create(void);
int wakeup_ipc_comp_destroy(void);
int wakeup_ipc_comp_prepare(void);
int wakeup_ipc_comp_reset(void);
int wakeup_ipc_comp_start(void);
int wakeup_ipc_comp_stop(void);
int wakeup_ipc_comp_control(wakeup_ipc_control_t *control);
int wakeup_ipc_comp_params(wakeup_ipc_params_t *params);

#ifdef __cplusplus
}
#endif
