#include <string.h>
#include <zephyr/kernel.h>
#include <gcl_heap.h>
#include <errno_gcp.h>
#include <spd_gcl.h>
#include "spd_priv.h"
#include "spd_ipc.h"
#include <ic_message.h>

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(spd_gcl, LOG_LEVEL_INF);

static spd_gcl_handle_t spd_handle = {
    .state = SPD_GCL_STATE_UNINIT,
};

int spd_gcl_init(void)
{
    int ret = 0;

    if (spd_handle.state != SPD_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }

    spd_handle.state = SPD_GCL_STATE_INIT;
    spd_handle.event_callbacks = gcl_cb_list_create();
    spd_ipc_init(spd_handle.event_callbacks);

#define SPD_IPC_CONNECT_TIMEOUT 2000
	uint32_t time =  k_uptime_get_32();
	while(!ic_message_remote_is_connected(IC_MESSAGE_ID_SPD)) {
		k_usleep(100);
		if ((k_uptime_get_32() - time) >= SPD_IPC_CONNECT_TIMEOUT) {
			LOG_ERR("wait ic message remote connect timeout, id:%d", IC_MESSAGE_ID_SPD);
			break;
		}
	}

    ret = spd_ipc_comp_create();
    if(ret != 0){
        LOG_INF("spd_ipc_comp_create ret:%d", ret);
        return ret;
    }

    return 0;
}

int spd_gcl_deinit(void)
{
    if(spd_handle.state != SPD_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    gcl_cb_list_delete(spd_handle.event_callbacks);
    spd_handle.state = SPD_GCL_STATE_UNINIT;
    spd_handle.event_callbacks = NULL;

    return 0;
}

int spd_gcl_params_set(spd_gcl_params_t* params)
{
    if(NULL == params){
        return -GCL_ERR_INVALID_ARG;
    }

    if(spd_handle.state == SPD_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }

    memcpy(&spd_handle.params, params, sizeof(spd_gcl_params_t));

    return 0;
}

int spd_gcl_prepare(void)
{
    int ret;
    spd_ipc_params_t* params;

    if(spd_handle.state != SPD_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = spd_ipc_comp_prepare();
    if (ret != 0) {
        return ret;
    }

    params = (spd_ipc_params_t*)gcl_heap_caps_malloc(sizeof(spd_ipc_params_t) + sizeof(spd_gcl_params_t),
                                                    GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);

    params->flags = 0;
    params->len = sizeof(spd_gcl_params_t);
    memcpy(params->data, &spd_handle.params, sizeof(spd_gcl_params_t));

    ret = spd_ipc_comp_params(params);
    gcl_heap_free(params);
    if(ret != 0){
        spd_ipc_comp_reset();
        return -GCL_ERR_COMM_FAIL;
    }

    spd_handle.state = SPD_GCL_STATE_PREPARE;

    return 0;
}

int spd_gcl_reset(void)
{
    int ret;

    if(spd_handle.state < SPD_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    if(spd_handle.state == SPD_GCL_STATE_START){
        ret = spd_gcl_engine_stop();
        if(ret != 0){
            return -GCL_ERR_COMM_FAIL;
        }
        spd_handle.state = SPD_GCL_STATE_STOP;
    }

    if(spd_handle.state == SPD_GCL_STATE_STOP){
        ret = spd_ipc_comp_reset();
        if(ret != 0){
            return -GCL_ERR_COMM_FAIL;
        }
        spd_handle.state = SPD_GCL_STATE_RESET;
    }

    spd_handle.state = SPD_GCL_STATE_RESET;

    return 0;
}

int spd_gcl_stream_write(uint8_t* data,uint32_t len)
{
    int ret;
    uint8_t* pdata = NULL;

    if(spd_handle.state != SPD_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    if(!((IS_IN_PSRAM_AP(data))&&((uint32_t)data%32 == 0))){
        pdata = gcl_heap_caps_malloc(len,GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
        memcpy(pdata,data,len);
    }
    else{
        pdata = data;
    }

    ret = spd_ipc_comp_stream_write(pdata, len);
    if(pdata != data){
        gcl_heap_free(pdata);
    }

    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return 0;
}

int spd_gcl_add_callback(uint32_t events,spd_gcl_event_cb_t cb,void* arg)
{
    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(spd_handle.state != SPD_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(spd_handle.event_callbacks,events, cb,arg);

    return ret;
}

int spd_gcl_remove_callback(spd_gcl_event_cb_t cb)
{
    int ret;
    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(spd_handle.state != SPD_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    
    if(spd_handle.event_callbacks == NULL){
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(spd_handle.event_callbacks,cb);

    return ret;
}

int spd_gcl_engine_start(void)
{
    int ret;
    spd_ipc_control_t* control;

    if(spd_handle.state < SPD_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    control = (spd_ipc_control_t*)gcl_heap_caps_malloc(sizeof(spd_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = SPD_CONTROL_ENGINE_START;
    control->len = 0;
    ret = spd_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    spd_handle.state = SPD_GCL_STATE_START;

    return ret;
}

int spd_gcl_engine_stop(void)
{
    int ret;
    static spd_ipc_control_t* control;

    if(spd_handle.state < SPD_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (spd_ipc_control_t*)gcl_heap_caps_malloc(sizeof(spd_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = SPD_CONTROL_ENGINE_STOP;
    control->len = 0;
    ret = spd_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    spd_handle.state = SPD_GCL_STATE_STOP;

    return 0;
}
