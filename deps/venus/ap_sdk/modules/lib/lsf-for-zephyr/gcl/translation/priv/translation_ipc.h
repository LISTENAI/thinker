/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once

#include <stdint.h>
#include <translation_gcl.h>
#include <gcl_cb_list.h>

#ifdef __cplusplus
extern "C" {
#endif
#define _CACHE_LINE_BYTES  (32)
#define COMP_ALIGN(size,bytes) ((size) + ((bytes) - (size)%(bytes)))
#define CACHE_ALIGN(size) ((size) + ((_CACHE_LINE_BYTES) - (size)%(_CACHE_LINE_BYTES)))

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
#define COMP_IPC_CMD_NOTIFY_TEXT_RESULT_STREAM   (0)   /*流式翻译结果事件*/
#define COMP_IPC_CMD_NOTIFY_TEXT_RESULT_FINAL    (1)   /*最后的翻译结果事件*/
#define COMP_IPC_CMD_NOTIFY_TEXT_COMPLETED       (2)   /*翻译完成*/
#define COMP_IPC_CMD_NOTIFY_RES_EMB_REQUEST      (3)   /*请求EMB资源*/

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


#define TRANSLATION_CONTROL_ENGINE_TEXT_START         (0)
#define TRANSLATION_CONTROL_ENGINE_TEXT_ABORT         (1)


typedef struct{
	int control;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed,aligned(_CACHE_LINE_BYTES)))translation_ipc_control_t;

typedef struct{
	int event;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed))translation_ipc_notify_t;

typedef struct {
	void *in_tokens;
    uint32_t in_tokens_size;
	void *in_positions;
    uint32_t in_positions_size;

	void *out_tokens;
    uint32_t out_tokens_size;
	void *out_positions;
    uint32_t out_positions_size;

} __attribute__((packed,aligned(_CACHE_LINE_BYTES))) translation_ipc_requst_emb_res_t;



int translation_ipc_init(gcl_cb_list_t callbacks);
int translation_ipc_comp_create(void);
int translation_ipc_comp_destroy(void);
int translation_ipc_comp_prepare(void);
int translation_ipc_comp_reset(void);
int translation_ipc_comp_control(translation_ipc_control_t *control);


#ifdef __cplusplus
}
#endif
