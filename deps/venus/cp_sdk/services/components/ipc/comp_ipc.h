#ifndef __COMP_IPC_H_
#define __COMP_IPC_H_

#include "xtensa/xos.h"
#include "../comp_context.h"
#include "../comm/component.h"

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


typedef struct {

    comp_ipc_header_t hdr;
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
} __attribute__((packed)) comp_ipc_message_t;


typedef struct {
    struct comp_device* dev;
    comp_ipc_message_t ipc_msg;
}__attribute__((aligned(4))) comp_ipc_message_container_t;


typedef struct{
	int control;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed))comp_ipc_control_t;

typedef struct{
	uint32_t flags;
	uint32_t len;
	uint8_t data[0];
}__attribute__((packed))comp_ipc_params_t;

typedef struct{
	int event;
	uint32_t len;
	uint8_t data[];
}__attribute__((packed,aligned(32)))comp_ipc_notify_t;



#define COMP_IPC_NOTIFY_DATA_ALIGN(len) COMP_IPC_ALIGN(offsetof(comp_ipc_notify_t,data)+ len)

extern int comp_ipc_init(void);
extern int comp_ipc(struct comp_device* dev,void* ipc_data);

extern void comp_ipc_build_frame_send_sync(struct comp_device* ipc_comp,int cmd,int comp_cmd,uint8_t flags,void* data,uint16_t len);

#endif
