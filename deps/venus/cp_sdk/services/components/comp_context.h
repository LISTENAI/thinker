#ifndef __COMP_CONTEXT_H__
#define __COMP_CONTEXT_H__

#include <stdint.h>

typedef union{
    uint8_t glb_cmd;
    struct{
        uint8_t cmd:4; 			/*global cmd*/
        uint8_t req_reply:1; 	/*request global reply*/
        uint8_t resp:1;  	    /*resp 0:成功，1：失败*/
        uint8_t reserved:2; 
    }hdr;
}__attribute__((packed)) comp_ipc_header_t;

/*components global commands  AP <-> CP*/
#define COMP_CONTEXT_IPC_GLB_REPLY   (0x00)

/*components global commands  AP ->  CP*/
#define COMP_CONTEXT_IPC_GLB_NEW     (0x01)
#define COMP_CONTEXT_IPC_GLB_FREE    (0x02)
#define COMP_CONTEXT_IPC_GLB_CONTROL (0x03)

/*components global commands  CP ->  aP*/
#define COMP_CONTEXT_IPC_GLB_NOTIFY   (0x01)


/*components ipc flash define*/
#ifndef BIT
#define BIT(x)                 (1<<x)
#endif
#define IPC_HEADER_REQ_REPALY        BIT(4)
#define IPC_HEADER_GLB_CMD(cmd)      (cmd & 0x0f)


#define COMP_CACHE_LINE_SIZE   (32)
#define COMP_ALIGN(size,bytes) ((size) + ((bytes) - (size)%(bytes)))
#define COMP_IPC_ALIGN(size) COMP_ALIGN(size,COMP_CACHE_LINE_SIZE)

extern void comp_context_init(void);

#endif /* __COMP_CONTEXT_H__ */
