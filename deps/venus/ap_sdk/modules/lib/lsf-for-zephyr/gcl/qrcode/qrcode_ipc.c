#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <zephyr/kernel.h>
#include <ic_message.h>
#include <comm_service.h>
#include <gcl_heap.h>
#include <errno_gcp.h>
#include <qrcode_gcl.h>
#include <qrcode_priv.h>
#include "qrcode_ipc.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(qrcode_urpc, LOG_LEVEL_INF);

#define COMPONENT_QRCODE_TYPE (1)
#define IPC_TIMOUT_MS (1000)
#define EIPCTIMEOUT (200)

#define QRCODE_STACK_SIZE  CONFIG_QRCODE_IPC_THREAD_STACK

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
extern void dcache_clean_range(unsigned long start, unsigned long end);

typedef struct {
    int initialized;
    k_thread_stack_t* ipc_transfer_thread_stack;
    struct k_thread  ipc_transfer_thread;
    gcl_cb_list_t callbacks;
} qrcode_ipc_handle;

qrcode_ipc_handle s_qrcode_ipc_handle = {
    .initialized = 0,
};

static K_SEM_DEFINE(ipc_reply_sem, 0, 1);
K_MSGQ_DEFINE(qrcode_ipc_send_msgq, sizeof(ipc_components_message_t), 10, 4);

static int qrcode_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len);

static int32_t qrcode_ipc_wrap(ic_message_handle_info_t *handle_info, ic_message_msg_info_t *msg_info)
{
    uint32_t address;
    ipc_components_message_t *ipc_comp = (ipc_components_message_t *)&((uint8_t *)msg_info->msg)[0];

    if (s_qrcode_ipc_handle.callbacks == NULL) {
        return 0;
    }

    if (ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_REPLY)
    {
        k_sem_give(&ipc_reply_sem);
        return 0;
    }
    else if(ipc_comp->hdr.cmd == COMP_CONTEXT_IPC_GLB_NOTIFY){
        if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STARTED)
        {
            gcl_cb_event_dispatch(s_qrcode_ipc_handle.callbacks, QRCODE_CB_EVENT_ENGINE_STARTED, NULL, 0);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STOPED)
        {
            gcl_cb_event_dispatch(s_qrcode_ipc_handle.callbacks, QRCODE_CB_EVENT_ENGINE_STOPED, NULL, 0);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_STREAM_EVENT)
        {
            gcl_cb_event_dispatch(s_qrcode_ipc_handle.callbacks, QRCODE_CB_EVENT_ENGINE_STREAM_EVENT, NULL, 0);
        }
        else if (ipc_comp->comp_cmd == COMP_IPC_CMD_NOTIFY_RESULT)
        {
            address = CPAP_ADDRESS(ipc_comp->address);
            qrcode_ipc_notify_t *ipc_notify = (qrcode_ipc_notify_t*)address;
        
            dcache_invalidate_range((unsigned long)address,(unsigned long)(address + ipc_comp->len));
            gcl_cb_event_dispatch(s_qrcode_ipc_handle.callbacks, QRCODE_CB_EVENT_ALGO_RLT, ipc_notify->data, ipc_notify->len);
        }

        if (ipc_comp->hdr.req_reply){
            qrcode_ipc_build_frame_send_async(COMP_CONTEXT_IPC_GLB_REPLY, ipc_comp->comp_cmd, 0,NULL, 0);
        }
    }

    return 0;
}

static int qrcode_ipc_frame_build(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len,ipc_components_message_t* message)
{
    message->glb_cmd = header;
    message->comp_cmd = comp_cmd;
    message->comp_type = COMPONENT_QRCODE_TYPE;
    message->req.flags = flags;
    message->len = len;
    message->address = (uint32_t)data;

    return 0;
}

static int qrcode_ipc_frame_send(ipc_components_message_t* message)
{
    int ret;

    if ((message->address != 0) && (message->len > 0))
    {
        if(!IS_IN_FLASH_AP(message->address)) {
            dcache_clean_range((unsigned long)message->address,(unsigned long)(message->address + message->len));
        }
    }

    message->address = AP2CP_ADDRESS((uint32_t)message->address);

    ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_QRCODE, IC_MESSAGE_MSG_TYPE_CMD, (uint8_t*)message, sizeof(ipc_components_message_t));
    if (ret != URPC_SUCCESS)
    {
        LOG_ERR("[%s %d]urpc_send_sync_client faild(%d) !\n", __FUNCTION__, __LINE__, ret);
        return -GCL_ERR_TIMEOUT;
    }

    if ((message->hdr.cmd != COMP_CONTEXT_IPC_GLB_REPLY) && (message->hdr.req_reply))
    {
        ret = k_sem_take(&ipc_reply_sem, K_MSEC(IPC_TIMOUT_MS));
        if (ret != 0)
        {
            LOG_ERR("[%s %d]urpc_send_sync_client hdr(0x%x) timeout(%d) !\n", __FUNCTION__, __LINE__, message->glb_cmd ,IPC_TIMOUT_MS);
            return -GCL_ERR_TIMEOUT;
        }
    }

    return 0;
}

static void ipc_transfer_thread(void *param, void *param2, void *param3)
{
    ipc_components_message_t message;

	while(1) {
        if(0 < k_msgq_get(&qrcode_ipc_send_msgq, &message, K_FOREVER)){
            continue;
        }
        qrcode_ipc_frame_send(&message);
    }
}

static int qrcode_ipc_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len)
{
    ipc_components_message_t message;
    int ret;

    qrcode_ipc_frame_build(header, comp_cmd, flags, data, len, &message);

    if (0 != (ret = qrcode_ipc_frame_send(&message))) {
        return -GCL_ERR_TIMEOUT;            
    }
    return 0;
}

static int qrcode_ipc_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, void *data, uint16_t len)
{
    ipc_components_message_t message;
    int ret;

    if (0 != (ret = qrcode_ipc_frame_build(header, comp_cmd, flags, data, len, &message))){
        return -GCL_ERR_TIMEOUT;                 
    }

    if(0 != k_msgq_put(&qrcode_ipc_send_msgq, &message, K_FOREVER)){
        return GCL_ERR_INVALID_STATE;
    }

    return 0;
}

int qrcode_ipc_init(gcl_cb_list_t callbacks)
{    
    if (s_qrcode_ipc_handle.initialized) {
        return 0;
    }

    s_qrcode_ipc_handle.callbacks = callbacks;
    ic_message_register_by_id(IC_MESSAGE_ID_QRCODE, qrcode_ipc_wrap, NULL);

    s_qrcode_ipc_handle.ipc_transfer_thread_stack = gcl_heap_caps_malloc(QRCODE_STACK_SIZE, GCL_HEAP_MALLOC_SRAM|GCL_HEAP_MALLOC_32BYTE);
    k_thread_create(&s_qrcode_ipc_handle.ipc_transfer_thread, 
                    s_qrcode_ipc_handle.ipc_transfer_thread_stack,
                    QRCODE_STACK_SIZE,
                    ipc_transfer_thread, NULL, NULL, NULL,
                    1, 0, K_NO_WAIT);

    k_thread_name_set(&s_qrcode_ipc_handle.ipc_transfer_thread, "qrcode_ipc_transfer");
    s_qrcode_ipc_handle.initialized = 1;

    return 0;
}

int qrcode_ipc_deinit(void)
{
    s_qrcode_ipc_handle.callbacks = NULL;

    return 0;
}

int qrcode_ipc_comp_create(void)
{
    int ret = 0;

    if(0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_NEW|IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int qrcode_ipc_comp_destroy(void)
{
    int ret = 0;

    if (0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_FREE|IPC_HEADER_REQ_REPALY, 0, 0, NULL, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int qrcode_ipc_comp_prepare(void)
{
    int ret;

    if (0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PREPARE, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int qrcode_ipc_comp_reset(void)
{
    int ret;

    if (0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_RESET, 0, 0, 0)))
    {
        return -GCL_ERR_TIMEOUT;
    }

    return 0;
}

int qrcode_ipc_comp_control(qrcode_ipc_control_t *control)
{
    int len;
    int ret;

    len = sizeof(qrcode_ipc_control_t) + control->len;

    if (0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_CONTROL, 0, control, len))){
        return -GCL_ERR_TIMEOUT;     
    }
    return 0;
}

int qrcode_ipc_comp_params(qrcode_ipc_params_t *params)
{
    int len;
    int ret;
    len = sizeof(qrcode_ipc_params_t) + params->len;

    if (0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_PARAMS, 0, params, len))){
        return -GCL_ERR_TIMEOUT;        
    }
    return 0;
}

int qrcode_ipc_comp_stream_write(uint8_t* data, uint32_t len)
{
    int ret;
    if (0 != (ret = qrcode_ipc_build_frame_send_sync(COMP_CONTEXT_IPC_GLB_CONTROL|IPC_HEADER_REQ_REPALY, COMP_IPC_CMD_STREAM_WR, 0, data, len))){
        return -GCL_ERR_TIMEOUT;             
    }
    return 0;
}
