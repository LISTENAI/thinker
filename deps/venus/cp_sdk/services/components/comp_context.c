
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>

#include "ic_message.h"
#include <urpc_api.h>
#include "comm/component.h" 
#include "comm/comp_res.h" 
#include "comp_context.h"
#include "ipc/comp_ipc.h"
#include "csk_malloc.h"
#include "utils/list.h"
#include "auth.h"

#define CLOG_LEVEL              CLOG_LEVEL_VBS
#include "venus_log.h"

typedef struct comp_context_ipc_msg{
    uint8_t glb_cmd;
    uint8_t data[];
}__attribute__((packed)) comp_context_ipc_msg_t;

static comp_driver_type_t comp_driver_type_get_by_service_id(int ipc_service_id){
    if(IC_MESSAGE_ID_CSP == ipc_service_id){
        return COMP_DRIVER_TYPE_CSP;
    }
    else if(IC_MESSAGE_ID_WSP == ipc_service_id){
        return COMP_DRIVER_TYPE_WSP;
    }
    else if(IC_MESSAGE_ID_TRANS == ipc_service_id){
        return COMP_DRIVER_TYPE_TRANSLATION;
    }
    else if(IC_MESSAGE_ID_SPD == ipc_service_id){
        return COMP_DRIVER_TYPE_SPD;
    }
    
    else if(IC_MESSAGE_ID_CSPS == ipc_service_id){
        return COMP_DRIVER_TYPE_CSPS;
    }
    else if (IC_MESSAGE_ID_WAKEUP == ipc_service_id) {
        return COMP_DRIVER_TYPE_WAKEUP;
    }
    else if (IC_MESSAGE_ID_FD == ipc_service_id) {
        return COMP_DRIVER_TYPE_FD;
    }
    else if (IC_MESSAGE_ID_THINKER == ipc_service_id) {
        return COMP_DRIVER_TYPE_THINKER;
    }
    else if (IC_MESSAGE_ID_HSD == ipc_service_id) {
        return COMP_DRIVER_TYPE_HSD;
    }
    else if(IC_MESSAGE_ID_QRCODE == ipc_service_id){
        return COMP_DRIVER_TYPE_QRCODE;
    }
    return COMP_DRIVER_TYPE_UNKNOWN;
}

static int comp_context_dev_append(struct comp_device* dev)
{
	struct comp_device_list *devices = comp_devices_get();

	spin_lock(&devices->lock);
	list_item_prepend(&dev->list, &devices->list);
	spin_unlock(&devices->lock);
    
    return 0;
}
void ipc_glb_build_frame_send_reply(int err,uint8_t *cmd, uint32_t len,uint8_t service_id)
{ 
    uint8_t payload[10];
    comp_ipc_header_t* pHeader;
    memset(payload,0,sizeof(payload));

    pHeader = (comp_ipc_header_t*)&payload[0];
    pHeader->hdr.cmd = COMP_CONTEXT_IPC_GLB_REPLY;
    pHeader->hdr.req_reply = 0;
    pHeader->hdr.resp = (err != 0);

    ic_message_msg_send_by_id(service_id,IC_MESSAGE_MSG_TYPE_CMD, (uint8_t*)payload,sizeof(payload));
}

static int comp_new(uint8_t* cmd,uint32_t cmd_len,uint32_t service_id){

    comp_driver_type_t type;
    struct comp_driver_list* drivers;
    struct list_item *clist;
    struct comp_driver_info* info = NULL;
    struct comp_driver *drv = NULL;
    struct comp_device*    dev;

    type = comp_driver_type_get_by_service_id(service_id);
    drivers = comp_drivers_get();

	list_for_item(clist, &drivers->list) {
        info = container_of(clist, struct comp_driver_info, list);
        if (info->driver->type == type) {
            drv = info->driver;
            break;
        }
	}

    if(drv == NULL){
        return -ENODEV;/*-NODEV*/
    }
    CLOGI("[%s %d]drv->ops.create, type = %d",__FUNCTION__,__LINE__, drv->type);
    dev = drv->ops.create();
    if(dev == NULL){
        return -ENODEV;/*-NODEV*/
    }
    drv->dev = dev;
    
    /*add comp ipc structure*/
    dev->ipc_comp = csk_malloc(sizeof(struct comp_ipc));
    memset(dev->ipc_comp,0,sizeof(struct comp_ipc));
    xos_sem_create(&dev->ipc_comp->complete_sem, XOS_SEM_WAIT_PRIORITY, 0);
    dev->ipc_comp->service_id = service_id;
#if (CONFIG_COMPONENT_IPC)
    dev->ipc_comp->send_sync = comp_ipc_build_frame_send_sync;
#else
    dev->ipc_comp->send_sync = NULL;
#endif
    comp_context_dev_append(dev);

    return 0;
}

static int comp_free(uint8_t* cmd,uint32_t cmd_len,uint32_t service_id){
    

    return 0;
}

    
static int comp_control(uint8_t* cmd,uint32_t cmd_len,uint8_t service_id){

    comp_driver_type_t type;
    struct comp_driver_list* drivers;
    struct list_item *clist;
    struct comp_driver_info* info = NULL;
    struct comp_driver *drv = NULL;
    struct comp_device*    dev;

    type = comp_driver_type_get_by_service_id(service_id);
    drivers = comp_drivers_get();

	list_for_item(clist, &drivers->list) {
        info = container_of(clist, struct comp_driver_info, list);
        if (info->driver->type == type) {
            drv = info->driver;
            break;
        }
	}

    if(drv == NULL){
	    TRACE("drv == NULL");
        return -ENODEV;/*-NODEV*/
    }
#if (CONFIG_COMPONENT_IPC)
    // drv->ops.ipc(drv->dev,frame->rpc.payload);
    comp_ipc(drv->dev,cmd);
#endif

    return 0;
}

static int32_t comp_context_ipc_cmd(ic_message_handle_info_t *ic_header, ic_message_msg_info_t* ic_body){
    
    int cmd;
    int iret;
    comp_ipc_header_t header = *(comp_ipc_header_t*)ic_body->msg;

    switch(header.hdr.cmd) {
        case COMP_CONTEXT_IPC_GLB_NEW:
            iret = comp_new(ic_body->msg,ic_body->len,ic_header->id);
            ipc_glb_build_frame_send_reply(iret,ic_body->msg,ic_body->len,ic_header->id);
            break;
        case COMP_CONTEXT_IPC_GLB_FREE:
            iret = comp_free(ic_body->msg,ic_body->len,ic_header->id);
            ipc_glb_build_frame_send_reply(iret,ic_body->msg,ic_body->len,ic_header->id);
            break;
        /*reply in the process*/
        case COMP_CONTEXT_IPC_GLB_REPLY:
        case COMP_CONTEXT_IPC_GLB_CONTROL:
            comp_control(ic_body->msg,ic_body->len,ic_header->id);
            break;
        default:
            break;
    }
    
    return 0;
}


int32_t comp_resource_ipc_cmd(ic_message_handle_info_t *ic_header, ic_message_msg_info_t* ic_body){
    
    int cmd;
    int iret;
    comp_ipc_header_t header = *(comp_ipc_header_t*)ic_body->msg;
        
    switch(header.hdr.cmd) {
        case COMP_CONTEXT_IPC_GLB_CONTROL:
            iret = comp_resource_control(ic_body->msg);
            ipc_glb_build_frame_send_reply(iret,ic_body->msg,ic_body->len,ic_header->id);
            break;
        default:
            break;
    }
    
    return 0;
}

void comp_context_init(void){

    sys_comp_init(NULL);


#if(CONFIG_COMPONENT_CSP)
    if(auth_check(CAPACITY_CSP_W) == true){
        ic_message_register_by_id(IC_MESSAGE_ID_CSP, comp_context_ipc_cmd,NULL);
    }else{
        CLOGW("components csp init auth failed"); 
    }
#endif

#if(CONFIG_COMPONENT_WSP)
    if(auth_check(CAPACITY_WSP) == true){
        ic_message_register_by_id(IC_MESSAGE_ID_WSP, comp_context_ipc_cmd,NULL);
    }else{
        CLOGW("components wsp init auth failed"); 
    }
#endif

#if(CONFIG_COMPONENT_TRANSLATION)
    if(auth_check(CAPACITY_TRANS) == true){
        ic_message_register_by_id(IC_MESSAGE_ID_TRANS, comp_context_ipc_cmd,NULL);
    }else{
        CLOGW("components translation init auth failed"); 
    } 
#endif
#if(CONFIG_COMPONENT_SPD)
    if(auth_check(CAPACITY_SPD) == true){
        ic_message_register_by_id(IC_MESSAGE_ID_SPD, comp_context_ipc_cmd,NULL);
    }else{
        CLOGW("components spd init auth failed"); 
    } 
#endif

#if(CONFIG_RES_SYNC_BY_AP)
    ic_message_register_by_id(IC_MESSAGE_ID_COMP_RES, comp_resource_ipc_cmd,NULL);
#endif

#if(CONFIG_COMPONENT_CSPS)
    if(auth_check(CAPACITY_CSP_S) == true){
        ic_message_register_by_id(IC_MESSAGE_ID_CSPS, comp_context_ipc_cmd,NULL);
    }else{
        CLOGW("components csp_s init auth failed"); 
    }
#endif

#if(CONFIG_COMPONENT_WAKEUP)
    if(auth_check(CAPACITY_ASR) == true){
        ic_message_register_by_id(IC_MESSAGE_ID_WAKEUP, comp_context_ipc_cmd, NULL);
    }else{
        CLOGW("components asr init auth failed"); 
    }
#endif

#if(CONFIG_COMPONENT_FD)
    /* 产品说人脸不需要授权 */
    ic_message_register_by_id(IC_MESSAGE_ID_FD, comp_context_ipc_cmd, NULL);
#endif

#if(CONFIG_COMPONENT_THINKER)
    ic_message_register_by_id(IC_MESSAGE_ID_THINKER, comp_context_ipc_cmd, NULL);
#endif

#if defined(CONFIG_COMPONENT_HSD)
    ic_message_register_by_id(IC_MESSAGE_ID_HSD, comp_context_ipc_cmd, NULL);
#endif /* CONFIG_COMPONENT_HSD */

#if(CONFIG_COMPONENT_QRCODE)
    ic_message_register_by_id(IC_MESSAGE_ID_QRCODE, comp_context_ipc_cmd,NULL);
#endif

    CLOGI("[%s %d]components context init success",__FUNCTION__,__LINE__); 

}
