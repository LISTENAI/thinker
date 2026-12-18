/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once

#include <stdint.h>
#include <csps_gcl.h>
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

/*components global commands  CP ->  aP*/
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
#define COMP_IPC_CMD_NOTIFY_STARTED             (0x01)
#define COMP_IPC_CMD_NOTIFY_STOPED              (0x02)
#define COMP_IPC_CMD_NOTIFY_ABORTED             (0x03)
#define COMP_IPC_CMD_NOTIFY_STREAM_EVENT        (0x04)
#define COMP_IPC_CMD_NOTIFY_RESULT              (0x05)
#define COMP_IPC_CMD_NOTIFY_VAD_BEGIN           (0x06)
#define COMP_IPC_CMD_NOTIFY_VAD_END             (0x07)
#define COMP_IPC_CMD_NOTIFY_WR_ERR              (0x08)

/*components ipc flash define*/
#ifndef BIT
#define BIT(x)                 (1<<x)
#endif
#define IPC_HEADER_REQ_REPALY        BIT(4)
#define IPC_HEADER_GLB_CMD(cmd)      (cmd & 0x0f)


typedef union{
    uint8_t glb_cmd;
    struct{
        uint8_t cmd:4; 			/*global cmd*/
        uint8_t req_reply:1; 	/*request global reply*/
        uint8_t resp:1;  	    /*resp 0:成功，1：失败*/
        uint8_t reserved:2; 
    }hdr;
} __attribute__((packed)) comp_ipc_header_t;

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
    ipc_components_message_t ipc;
}__attribute__((aligned(4))) ipc_components_message_container_t;


#define CSPS_CONTROL_ENGINE_START         (0)
#define CSPS_CONTROL_ENGINE_ABORT         (1)
#define CSPS_CONTROL_ENGINE_STOP          (2)
#define CSPS_CONTROL_ENGINE_FLUSH_RLT     (3)
#define CSPS_CONTROL_ENGINE_READ_TYPE     (4)

typedef struct{
	int control;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed,aligned(_CACHE_LINE_BYTES)))csps_ipc_control_t;

typedef struct{
	uint32_t flags;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed,aligned(_CACHE_LINE_BYTES)))csps_ipc_params_t;

typedef struct{
	int event;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed))csps_ipc_notify_t;





int csps_ipc_init(gcl_cb_list_t callbacks);
int csps_ipc_comp_create(void);
int csps_ipc_comp_destroy(void);
int csps_ipc_comp_prepare(void);
int csps_ipc_comp_reset(void);
int csps_ipc_comp_start(void);
int csps_ipc_comp_stop(void);
int csps_ipc_comp_control(csps_ipc_control_t *control);
int csps_ipc_comp_params(csps_ipc_params_t *params);
int csps_ipc_comp_stream_write(uint8_t* data,uint32_t len);


#ifdef __cplusplus
}
#endif
