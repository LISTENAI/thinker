#include <string.h>
#include <errno.h>
#include "assert.h"
#include <urpc_api.h>
#include "ic_message.h"
#include <xtensa/hal.h>
#include "../comm/component.h"
#include "../comp_context.h"
#include "../comm/comp_res.h"
#include "comp_ipc.h"

#define CLOG_LEVEL              CLOG_LEVEL_VBS
#include "venus_log.h"

#define COMPONENTS_IPC_NUMBER  (32)
#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)
#define IPC_TIMOUT_MS (500)
static int comp_ipc_handler_async(struct comp_device* dev,comp_ipc_message_t* ipc_msg);

// 不这么写这玩意竟然会报非对齐访问，你说神奇不神奇
#define COMP_IPC_QUEUE_SIZE XOS_MSGQ_SIZE(COMPONENTS_IPC_NUMBER, sizeof(comp_ipc_message_container_t))
static __attribute__((aligned(4))) uint8_t comp_ipc_queue_mem[COMP_IPC_QUEUE_SIZE];
static XosMsgQueue *comp_ipc_queue = (XosMsgQueue *)comp_ipc_queue_mem;

static __attribute__((aligned(4))) uint8_t comp_ipc_thread_stk[XCHAL_TOTAL_SA_SIZE + 0x6000];
static int32_t comp_ipc_process(void *arg, int32_t wake);
int comp_ipc_init(void){


    static XosThread _tcb;
    int ret;

	ret = xos_msgq_create(comp_ipc_queue, COMPONENTS_IPC_NUMBER, sizeof(comp_ipc_message_container_t), 0);
	ASSERT(XOS_OK == ret, "xos_msgq_create ret%d,%d",ret, sizeof(comp_ipc_message_container_t));

    ret = xos_thread_create(&_tcb, 0, comp_ipc_process,NULL
        , "comp_ipc_process", comp_ipc_thread_stk, sizeof(comp_ipc_thread_stk), 6, NULL, 0);
    ASSERT(XOS_OK == ret, "xos_thread_create(%d)", ret);

    return ret;
}


int comp_ipc(struct comp_device* dev,void* ipc_data){

	struct comp_ipc* ipc_comp = (struct comp_ipc*)dev->ipc_comp;
    comp_ipc_message_t* ipc_msg = (comp_ipc_message_t*)ipc_data;
    if(ipc_msg->hdr.hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY){
        int iret = xos_sem_put(&ipc_comp->complete_sem);

    }
	comp_ipc_handler_async(dev,ipc_msg);
	return 0;
}


void comp_ipc_build_frame_send_sync(struct comp_device* dev,int cmd,int comp_cmd,uint8_t flags,void* data,uint16_t len)
{
    comp_ipc_message_t ipc_msg;
    struct comp_ipc* ipc_comp = dev->ipc_comp; 
    uint8_t* pdata;
    int ret;

    ipc_msg.hdr.glb_cmd = cmd;
    ipc_msg.comp_type = 0;
    ipc_msg.comp_cmd = comp_cmd;
    ipc_msg.req.flags = flags;
    ipc_msg.len = len;
    ipc_msg.address = (uint32_t)data;

    if((data != NULL)&&(len > 0)){
        ASSERT(!(((uint32_t)data%32)&&(len%32)),"comp ipc buffer not aligned cache line(32)");
        xthal_dcache_region_writeback((void *)data, len);
        #pragma flush_memory
    }
    pdata =(uint8_t*) &ipc_msg;
    ic_message_msg_send_by_id(ipc_comp->service_id,IC_MESSAGE_MSG_TYPE_CMD, (uint8_t*)&ipc_msg, sizeof(comp_ipc_message_t));

    if ((ipc_msg.hdr.hdr.cmd != COMP_CONTEXT_IPC_GLB_REPLY) && (ipc_msg.hdr.hdr.req_reply))
    {  
        ret = xos_sem_get_timeout(&ipc_comp->complete_sem, xos_msecs_to_cycles(IPC_TIMOUT_MS));
        if (ret != 0)
        {
            CLOGE("[%s %d]urpc_send_async_client hdr(0x%x) timeout(%d),ret %d !\n", __FUNCTION__, __LINE__, ipc_msg.hdr.glb_cmd ,IPC_TIMOUT_MS,ret);
        }
    }

}

static int comp_ipc_handler_async(struct comp_device* dev,comp_ipc_message_t* ipc_msg){
    struct comp_data* comp_data = dev->comp_data;
    struct comp_ipc* ipc_comp;  
    int ret;

    ipc_comp =  dev->ipc_comp;
 
    if(xos_msgq_full(comp_ipc_queue)){
        return -ENOMSG;
    }

    comp_ipc_message_container_t container;
    container.dev = dev;
    memcpy(&container.ipc_msg,ipc_msg,sizeof(comp_ipc_message_t));

	return xos_msgq_put(comp_ipc_queue, (uint32_t *)&container);
}

static int ipc_comp_start(struct comp_device* dev,comp_ipc_message_t* ipc_msg){

    int ret = 0;

    if(NULL != dev->driver->ops.start){
       ret = dev->driver->ops.start(dev);
    }

    return ret;
}

static int ipc_comp_stop(struct comp_device* dev,comp_ipc_message_t* ipc_msg){

    int ret = 0;

    if(NULL !=dev->driver->ops.stop){
       ret = dev->driver->ops.stop(dev);
    }

    return ret;
}

static int ipc_comp_prepare(struct comp_device* dev,comp_ipc_message_t* ipc_msg){

    int ret = 0;
    comp_res_info_t resource;
    if(NULL !=dev->driver->ops.prepare){

        // comp_get_resource(&resource);

        ret = dev->driver->ops.prepare(dev,&resource);
    }

    return ret;
}

static int ipc_comp_reset(struct comp_device* dev,comp_ipc_message_t* ipc_msg){

    int ret = 0;
    if(NULL !=dev->driver->ops.reset){
        ret = dev->driver->ops.reset(dev);
    }

    return ret;

}

static int ipc_comp_stream_write(struct comp_device* dev,comp_ipc_message_t* ipc_msg){
    
    int ret = 0;

    if(NULL !=dev->driver->ops.write){
        if(ipc_msg->address != NULL){
            xthal_dcache_region_invalidate((void*)ipc_msg->address,ipc_msg->len);
            #pragma flush_memory
        }
        ret = dev->driver->ops.write(dev,(uint8_t*)ipc_msg->address,ipc_msg->len);
    }
    return ret;
}

static int ipc_comp_control(struct comp_device* dev,comp_ipc_message_t* ipc_msg){
    
    int ret = 0;

    if(NULL !=dev->driver->ops.control){
        comp_ipc_control_t* ipc_control;
        ipc_control = (comp_ipc_control_t*)ipc_msg->address;
        // xthal_dcache_region_writeback((void *)data, len);
        if(ipc_control != NULL){
            xthal_dcache_region_invalidate((void*)ipc_control,ipc_msg->len);
            #pragma flush_memory
        }
        ret = dev->driver->ops.control(dev,ipc_control);  
    }

    return ret;
}

static int ipc_comp_stream_buf_release(struct comp_device* dev,comp_ipc_message_t* ipc_msg){
    int ret = 0;

    if(NULL !=dev->driver->ops.buf_release){
        uint32_t address = ipc_msg->address;
        ret = dev->driver->ops.buf_release(dev,address);  
    }

    return ret;
}

static int ipc_comp_params(struct comp_device* dev,comp_ipc_message_t* ipc_msg){
    
    int ret = 0;
    comp_ipc_params_t* ipc_params = (comp_ipc_params_t*)ipc_msg->address;

    if(ipc_params != NULL){
        xthal_dcache_region_invalidate((void*)ipc_params,ipc_msg->len);
        #pragma flush_memory

        if(NULL !=dev->driver->ops.params){
            ret = dev->driver->ops.params(dev,ipc_params);
        }
    }

    return ret;
}

static int32_t comp_ipc_process(void *arg, int32_t wake)
{

    struct comp_device* dev = (struct comp_device*)arg;
    struct comp_ipc* ipc_comp;
    comp_ipc_message_t* ipc_msg;
    comp_ipc_message_container_t ipc_container;
    int iret;

    
	int32_t ret = -1;

	int cnt = 0;
    while (true) {
        ret = xos_msgq_get(comp_ipc_queue, (uint32_t *)&ipc_container);
        if(ret < 0){
            continue;
        }
 
        ipc_msg = &ipc_container.ipc_msg;
        dev = ipc_container.dev;

        ipc_comp = (struct comp_ipc*)dev->ipc_comp;

        if(ipc_msg->hdr.hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY){
            /*do none*/
        }
        else if(ipc_msg->hdr.hdr.cmd == COMP_CONTEXT_IPC_GLB_CONTROL){
            switch(ipc_msg->comp_cmd){
                case COMP_IPC_CMD_START:
                    iret = ipc_comp_start(dev,ipc_msg);
                    break;
                case COMP_IPC_CMD_STOP:
                    iret = ipc_comp_stop(dev,ipc_msg);
                    break;
                case COMP_IPC_CMD_PREPARE:
                    iret = ipc_comp_prepare(dev,ipc_msg);
                    break;
                case COMP_IPC_CMD_RESET:
                    iret = ipc_comp_reset(dev,ipc_msg);
                    break;
                case COMP_IPC_CMD_PARAMS:
                    iret = ipc_comp_params(dev,ipc_msg);
                    break;
                case COMP_IPC_CMD_STREAM_WR:
                    iret = ipc_comp_stream_write(dev,ipc_msg);
                    break;
                case COMP_IPC_CMD_CONTROL:
                    iret = ipc_comp_control(dev,ipc_msg);
                    break;	
                case COMP_IPC_CMD_STREAM_BUF_RELEASE:
                    iret = ipc_comp_stream_buf_release(dev,ipc_msg);
                    break;
                default:
                    break;
            }

            if(ipc_msg->hdr.hdr.req_reply){
 
                comp_ipc_build_frame_send_sync(dev,COMP_CONTEXT_IPC_GLB_REPLY,ipc_msg->comp_cmd,iret,NULL,0);
            }
        }
	}
    return 0;
}
