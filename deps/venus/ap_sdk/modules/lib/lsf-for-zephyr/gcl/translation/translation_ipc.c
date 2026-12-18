#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <zephyr.h>
#include <ic_message.h>
#include <gcl_heap.h>
#include <errno_gcp.h>
#include <translation_gcl.h>
#include <priv_translation.h>
#include "translation_ipc.h"


#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(translation_ipc, LOG_LEVEL_INF);

#define COMPONENT_TRANSLATION_TYPE (1)
#define IPC_TIMOUT_MS (1000)


extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

static K_SEM_DEFINE(ipc_reply_sem, 0, 1);
struct translation_ipc_handle{
    int initialized;
    k_thread_stack_t* ipc_transfer_thread_stack;
    struct k_thread  ipc_transfer_thread;

    gcl_cb_list_t callbacks;
};
struct translation_ipc_handle s_translation_ipc_handle = {
    .initialized = 0,
};


static int translation_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len);
static int translation_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len);
static int translation_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,ipc_components_message_t* message);
static int translation_ipc_frame_send(ipc_components_message_t* message);

static int32_t translation_ipc_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t* msg_info)
{
    (void)handle_info;

    uint32_t address;
    ipc_components_message_t *ipc_comp =(ipc_components_message_t *)&((uint8_t *)msg_info->msg)[0];

    if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY)
    {
        k_sem_give(&ipc_reply_sem);
        return 0;

    }
    else if(ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_NOTIFY){

        
        if ((ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_TEXT_RESULT_STREAM)&&((s_translation_ipc_handle.callbacks != NULL)))
        {
            address = CP2AP_ADDRESS(ipc_comp->address);
            translation_ipc_notify_t *ipc_notify = (translation_ipc_notify_t *)address;

            dcache_invalidate_range((unsigned long)address,(unsigned long)(address + CACHE_ALIGN(ipc_comp->len)));
            gcl_cb_event_dispatch(s_translation_ipc_handle.callbacks, TRANSLATION_GCL_CB_EVENT_TEXT_RESULT_STREAM, ipc_notify->data, ipc_notify->len);
        }
        else if ((ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_TEXT_RESULT_FINAL)&&((s_translation_ipc_handle.callbacks != NULL)))
        {
            address = CP2AP_ADDRESS(ipc_comp->address);
            translation_ipc_notify_t *ipc_notify = (translation_ipc_notify_t *)address;

            dcache_invalidate_range((unsigned long)address,(unsigned long)(address + CACHE_ALIGN(ipc_comp->len)));
            gcl_cb_event_dispatch(s_translation_ipc_handle.callbacks, TRANSLATION_GCL_CB_EVENT_TEXT_RESULT_FINAL, ipc_notify->data, ipc_notify->len);
        }
        else if(ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_RES_EMB_REQUEST){
     
        }
        else{
            LOG_ERR("Unknow translation event type:0x%x",ipc_comp->comp_cmd);
        }

        if (ipc_comp->hdr.req_reply){
            translation_ipc_build_frame_send_async(COMP_CONTEXT_IPC_GLB_REPLY, ipc_comp->comp_cmd, 0,NULL, 0);
        }
    }

    return 0;
}


// #define K_MSGQ_DEFINE(q_name, q_msg_size, q_max_msgs, q_align)	
K_MSGQ_DEFINE(translation_ipc_send_msgq, sizeof(ipc_components_message_t), 10, 4);

static void ipc_transfer_thread(void *param, void *param2, void *param3)
{
    ipc_components_message_t message;

	while(1) {
        
        if(0 < k_msgq_get(&translation_ipc_send_msgq, &message, K_FOREVER)){
            continue;
        }
        translation_ipc_frame_send(&message);

    }
}

int translation_ipc_init(gcl_cb_list_t callbacks)
{

    static struct k_thread thread;
    #define TRANSLATION_STACK_SIZE  (4*1024)

    s_translation_ipc_handle.callbacks = callbacks;

    if(s_translation_ipc_handle.initialized){
        return 0;
    }

    
    ic_message_register_by_id(IC_MESSAGE_ID_TRANS, translation_ipc_wrap, NULL);

    s_translation_ipc_handle.ipc_transfer_thread_stack = gcl_heap_caps_malloc(TRANSLATION_STACK_SIZE,GCL_HEAP_MALLOC_SRAM|GCL_HEAP_MALLOC_32BYTE);
    k_thread_create(&s_translation_ipc_handle.ipc_transfer_thread, s_translation_ipc_handle.ipc_transfer_thread_stack,
                    TRANSLATION_STACK_SIZE,
                    ipc_transfer_thread, NULL, NULL, NULL,
                    1, 0,
                    K_NO_WAIT);

    
    k_thread_name_set(&thread, "translation_ipc_transfer");
    s_translation_ipc_handle.initialized = 1;
    return 0;
}

int translation_ipc_deinit(void){

    s_translation_ipc_handle.callbacks = NULL;
    return 0;
}

int translation_ipc_comp_create(void)
{
    int ret = 0;

    if (0 != (ret = translation_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_NEW|IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int translation_ipc_comp_destroy(void)
{
    int ret = 0;

    if (0 != (ret = translation_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_FREE|IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int translation_ipc_comp_prepare(void)
{
    int ret;

    if (0 != (ret = translation_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PREPARE, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int translation_ipc_comp_reset(void)
{
    int ret;

    if (0 != (ret = translation_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_RESET, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int translation_ipc_comp_control(translation_ipc_control_t *control)
{
    int len;
    int ret;

    len = sizeof(translation_ipc_control_t) + control->len;

    if (0 != (ret = translation_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_CONTROL, 0, control, len))){
        return -GCL_ERR_TIMEOUT;     
    }
    return 0;
}

static int translation_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len)
{
    ipc_components_message_t message;
    int ret;

    if (0 != (ret = translation_ipc_frame_build(header,comp_cmd,flags,data,len,&message))){
        return -GCL_ERR_TIMEOUT;                 
    }

    if(0 != k_msgq_put(&translation_ipc_send_msgq,&message,K_FOREVER)){
        return GCL_ERR_INVALID_STATE;
    }

    return 0;
    
}


static int translation_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len)
{
    ipc_components_message_t message;
    int ret;

    translation_ipc_frame_build(header,comp_cmd,flags,data,len,&message);

    if (0 != (ret = translation_ipc_frame_send(&message))){
        return -GCL_ERR_TIMEOUT;            
    }
    return 0;
}


static int translation_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,ipc_components_message_t* message)
{
    message->glb_cmd = header;
    message->comp_cmd = comp_cmd;
    message->comp_type = COMPONENT_TRANSLATION_TYPE;
    message->req.flags = flags;
    message->len = len;
    message->address = (uint32_t)data;

    return 0;
}


static int translation_ipc_frame_send(ipc_components_message_t* message)
{
    int ret;

    if ((message->address != 0) && (message->len > 0))
    {     
        if(!IS_IN_FLASH_AP(message->address)){
            dcache_clean_range((unsigned long)message->address,(unsigned long)(message->address + message->len));
        }
    }
    
    message->address = AP2CP_ADDRESS((uint32_t)message->address);

    ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_TRANS, IC_MESSAGE_MSG_TYPE_CMD, (uint8_t*)message, sizeof(ipc_components_message_t));
    if (ret != 0)
    {
        LOG_ERR("[%s %d]urpc_send_async_client faild(%d) !\n", __FUNCTION__, __LINE__, ret);
        return -GCL_ERR_TIMEOUT;
    }

    if ((message->hdr.cmd != COMP_CONTEXT_IPC_GLB_REPLY) && (message->hdr.req_reply))
    {
        ret = k_sem_take(&ipc_reply_sem, K_MSEC(IPC_TIMOUT_MS));
        if (ret != 0)
        {
            LOG_ERR("[%s %d]urpc_send_async_client hdr(0x%x) timeout(%d) !\n", __FUNCTION__, __LINE__, message->glb_cmd ,IPC_TIMOUT_MS);
            return -GCL_ERR_TIMEOUT;
        }
    }

    return 0;
}
