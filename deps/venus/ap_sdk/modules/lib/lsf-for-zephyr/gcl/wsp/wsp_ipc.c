#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <zephyr/kernel.h>
#include <ic_message.h>
#include <comm_service.h>
#include <gcl_heap.h>
#include <errno_gcp.h>
#include <wsp_gcl.h>
#include <priv_wsp.h>
#include "wsp_ipc.h"


#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(wsp_urpc, LOG_LEVEL_INF);

#define WSP_RPC_CLIENT_ENDPOINT RPC_CLIENT_EP_13
#define COMPONENT_WSP_TYPE (1)
#define IPC_TIMOUT_MS (1000)
#define EIPCTIMEOUT (200)

#define WSP_STACK_SIZE  CONFIG_WSP_IPC_THREAD_STACK

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

static K_SEM_DEFINE(ipc_reply_sem, 0, 1);
struct wsp_ipc_handle{
    int initialized;
    k_thread_stack_t* ipc_transfer_thread_stack;
    struct k_thread  ipc_transfer_thread;

    gcl_cb_list_t callbacks;
};
struct wsp_ipc_handle s_wsp_ipc_handle = {
    .initialized = 0,
};


static int wsp_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len);
static int wsp_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len);
static int wsp_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,ipc_components_message_t* message);
static int wsp_ipc_frame_send(ipc_components_message_t* message);




static int32_t wsp_ipc_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t* msg_info)
{
    uint32_t address;
    ipc_components_message_t *ipc_comp =(ipc_components_message_t *)&((uint8_t *)msg_info->msg)[0];

    if(s_wsp_ipc_handle.callbacks == NULL){
        return 0;
    }

    if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY)
    {
        k_sem_give(&ipc_reply_sem);
        return 0;

    }
    else if(ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_NOTIFY){

        if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STREAM_EVENT)
        {
            address = CPAP_ADDRESS(ipc_comp->address);
            dcache_invalidate_range((unsigned long)address,(unsigned long)((char *)address + ipc_comp->len));
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_STREAM_UPDATE, (void *)address, ipc_comp->len);
            wsp_ipc_build_frame_send_async(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_STREAM_BUF_RELEASE, 0, (void*)ipc_comp->address, 0);
           
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STARTED)
        {
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_STARTED, NULL, 0);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STOPED)
        {
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_STOPED, NULL, 0);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_ABORTED)
        {
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_ABORTED, NULL, 0);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_RESULT)
        {
            address = CPAP_ADDRESS(ipc_comp->address);
            wsp_ipc_notify_t *ipc_notify = (wsp_ipc_notify_t *)address;

            dcache_invalidate_range((unsigned long)address,(unsigned long)(address + ipc_comp->len));
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_RLT, ipc_notify->data, ipc_notify->len);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_VAD_BEGIN)
        {
            address = CPAP_ADDRESS(ipc_comp->address);
            wsp_ipc_notify_t *ipc_notify = (wsp_ipc_notify_t *)address;

            dcache_invalidate_range((unsigned long)address,(unsigned long)(address + ipc_comp->len));
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_VAD_BEGIN, ipc_notify->data, ipc_notify->len);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_VAD_END)
        {
            address = CPAP_ADDRESS(ipc_comp->address);
            wsp_ipc_notify_t *ipc_notify = (wsp_ipc_notify_t *)address;

            dcache_invalidate_range((unsigned long)address,(unsigned long)(address + ipc_comp->len));
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_VAD_END, ipc_notify->data, ipc_notify->len);
        }        
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_WR_ERR)
        {
            gcl_cb_event_dispatch(s_wsp_ipc_handle.callbacks, WSP_CB_EVENT_ENGINE_WR_ERR, NULL, 0);
        }
        else{
            LOG_WRN("Unknown notify command:0x%x",ipc_comp->comp_cmd);
        }

        if (ipc_comp->hdr.req_reply){
            wsp_ipc_build_frame_send_async(COMP_CONTEXT_IPC_GLB_REPLY, ipc_comp->comp_cmd, 0,NULL, 0);
        }
    }

    return 0;
}


// #define K_MSGQ_DEFINE(q_name, q_msg_size, q_max_msgs, q_align)	
K_MSGQ_DEFINE(wsp_ipc_send_msgq, sizeof(ipc_components_message_t), 10, 4);

static void ipc_transfer_thread(void *param, void *param2, void *param3)
{
    ipc_components_message_t message;

	while(1) {
        
        if(0 < k_msgq_get(&wsp_ipc_send_msgq, &message, K_FOREVER)){
            continue;
        }
        wsp_ipc_frame_send(&message);

    }
}

int wsp_ipc_init(gcl_cb_list_t callbacks)
{
    s_wsp_ipc_handle.callbacks = callbacks;

    if(s_wsp_ipc_handle.initialized){
        return 0;
    }

    
    ic_message_register_by_id(IC_MESSAGE_ID_WSP, wsp_ipc_wrap,NULL);

    s_wsp_ipc_handle.ipc_transfer_thread_stack = gcl_heap_caps_malloc(WSP_STACK_SIZE,GCL_HEAP_MALLOC_SRAM|GCL_HEAP_MALLOC_32BYTE);
    k_thread_create(&s_wsp_ipc_handle.ipc_transfer_thread, s_wsp_ipc_handle.ipc_transfer_thread_stack,
                    WSP_STACK_SIZE,
                    ipc_transfer_thread, NULL, NULL, NULL,
                    1, 0,
                    K_NO_WAIT);

    
    k_thread_name_set(&s_wsp_ipc_handle.ipc_transfer_thread, "wsp_ipc_transfer");
    s_wsp_ipc_handle.initialized = 1;
    return 0;
}

int wsp_ipc_deinit(void){

    s_wsp_ipc_handle.callbacks = NULL;
    return 0;
}

int wsp_ipc_comp_create(void)
{
    int ret = 0;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_NEW|IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int wsp_ipc_comp_destroy(void)
{
    int ret = 0;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_FREE|IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int wsp_ipc_comp_prepare(void)
{
    int ret;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PREPARE, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int wsp_ipc_comp_reset(void)
{
    int ret;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_RESET, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int wsp_ipc_comp_start(void)
{
    int ret;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_START, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int wsp_ipc_comp_stop(void)
{
    int ret;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_STOP, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int wsp_ipc_comp_control(wsp_ipc_control_t *control)
{
    int len;
    int ret;

    len = sizeof(wsp_ipc_control_t) + control->len;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_CONTROL, 0, control, len))){
        return -GCL_ERR_TIMEOUT;     
    }
    return 0;
}


int wsp_ipc_comp_params(wsp_ipc_params_t *params)
{
    int len;
    int ret;
    len = sizeof(wsp_ipc_params_t) + params->len;

    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PARAMS, 0, params, len))){
        return -GCL_ERR_TIMEOUT;        
    }
    return 0;
}


int wsp_ipc_comp_stream_write(uint8_t* data,uint32_t len)
{
    int ret;
    if (0 != (ret = wsp_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_STREAM_WR, 0, data, len))){
        return -GCL_ERR_TIMEOUT;             
    }
    return 0;
}

static int wsp_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len)
{
    ipc_components_message_t message;
    int ret;

    if (0 != (ret = wsp_ipc_frame_build(header,comp_cmd,flags,data,len,&message))){
        return -GCL_ERR_TIMEOUT;                 
    }

    if(0 != k_msgq_put(&wsp_ipc_send_msgq,&message,K_FOREVER)){
        return GCL_ERR_INVALID_STATE;
    }

    return 0;
    
}


static int wsp_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len)
{
    ipc_components_message_t message;
    int ret;

    wsp_ipc_frame_build(header,comp_cmd,flags,data,len,&message);

    if (0 != (ret = wsp_ipc_frame_send(&message))){
        return -GCL_ERR_TIMEOUT;            
    }
    return 0;
}


static int wsp_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,ipc_components_message_t* message)
{
    message->glb_cmd = header;
    message->comp_cmd = comp_cmd;
    message->comp_type = COMPONENT_WSP_TYPE;
    message->req.flags = flags;
    message->len = len;
    message->address = (uint32_t)data;

    return 0;
}


static int wsp_ipc_frame_send(ipc_components_message_t* message)
{
    int ret;

    if ((message->address != 0) && (message->len > 0))
    {     
        if(!IS_IN_FLASH_AP(message->address)){
            dcache_clean_range((unsigned long)message->address,(unsigned long)(message->address + message->len));
        }
    }
    
    message->address = AP2CP_ADDRESS((uint32_t)message->address);

    ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_WSP, IC_MESSAGE_MSG_TYPE_CMD, (uint8_t*)message, sizeof(ipc_components_message_t));
    if (ret != URPC_SUCCESS)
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
