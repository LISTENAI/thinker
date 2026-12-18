#include <string.h>
#include <zephyr/kernel.h>
#include <gcl_heap.h>
#include <errno_gcp.h>
#include <qrcode_gcl.h>
#include "qrcode_priv.h"
#include "qrcode_ipc.h"
#include <ic_message.h>

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(qrcode_gcl, LOG_LEVEL_INF);

static qrcode_gcl_handle_t qrcode_handle = {
    .state = QRCODE_GCL_STATE_UNINIT,
};

int qrcode_gcl_init(void)
{
    int ret = 0;

    if (qrcode_handle.state != QRCODE_GCL_STATE_UNINIT) {
        return -GCL_ERR_INVALID_STATE;
    }

    qrcode_handle.state = QRCODE_GCL_STATE_INIT;
    qrcode_handle.event_callbacks = gcl_cb_list_create();
    qrcode_ipc_init(qrcode_handle.event_callbacks);

    #define QRCODE_IPC_CONNECT_TIMEOUT 2000
	uint32_t time =  k_uptime_get_32();
	while(!ic_message_remote_is_connected(IC_MESSAGE_ID_QRCODE)) {
		k_usleep(100);
		if ((k_uptime_get_32() - time) >= QRCODE_IPC_CONNECT_TIMEOUT) {
			LOG_ERR("wait ic message remote connect timeout, id:%d", IC_MESSAGE_ID_QRCODE);
			break;
		}
	}

    ret = qrcode_ipc_comp_create();
    if (ret != 0) {
        LOG_INF("qrcode_ipc_comp_create ret:%d", ret);
        return ret;
    }

    return 0;
}

int qrcode_gcl_deinit(void)
{
	if ((qrcode_handle.state != QRCODE_GCL_STATE_INIT) &&
	    (qrcode_handle.state != QRCODE_GCL_STATE_STOP)) {
		return -GCL_ERR_INVALID_STATE;
	}

	gcl_cb_list_delete(qrcode_handle.event_callbacks);
	qrcode_handle.state = QRCODE_GCL_STATE_UNINIT;
	qrcode_handle.event_callbacks = NULL;

	return 0;
}

int qrcode_gcl_params_set(qrcode_gcl_params_t* params)
{
    if(NULL == params){
        return -GCL_ERR_INVALID_ARG;
    }

    if(qrcode_handle.state == QRCODE_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }

    memcpy(&qrcode_handle.params, params, sizeof(qrcode_gcl_params_t));

    return 0;
}

int qrcode_gcl_prepare(void)
{
    int ret;
    qrcode_ipc_params_t* params;

    if(qrcode_handle.state != QRCODE_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = qrcode_ipc_comp_prepare();
    if (ret != 0) {
        return ret;
    }

    params = (qrcode_ipc_params_t*)gcl_heap_caps_malloc(sizeof(qrcode_ipc_params_t) + sizeof(qrcode_gcl_params_t),
                                                    GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);

    params->flags = 0;
    params->len = sizeof(qrcode_gcl_params_t);
    memcpy(params->data, &qrcode_handle.params, sizeof(qrcode_gcl_params_t));

    ret = qrcode_ipc_comp_params(params);
    gcl_heap_free(params);
    if(ret != 0){
        qrcode_ipc_comp_reset();
        return -GCL_ERR_COMM_FAIL;
    }

    qrcode_handle.state = QRCODE_GCL_STATE_PREPARE;

    return 0;
}

int qrcode_gcl_reset(void)
{
    int ret;

    if(qrcode_handle.state < QRCODE_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    if(qrcode_handle.state == QRCODE_GCL_STATE_START){
        ret = qrcode_gcl_engine_stop();
        if(ret != 0){
            return -GCL_ERR_COMM_FAIL;
        }
        qrcode_handle.state = QRCODE_GCL_STATE_STOP;
    }

    if(qrcode_handle.state == QRCODE_GCL_STATE_STOP){
        ret = qrcode_ipc_comp_reset();
        if(ret != 0){
            return -GCL_ERR_COMM_FAIL;
        }
        qrcode_handle.state = QRCODE_GCL_STATE_RESET;
    }

    qrcode_handle.state = QRCODE_GCL_STATE_RESET;

    return 0;
}

int qrcode_gcl_stream_write(uint8_t* data, uint32_t len)
{
    int ret;
    uint8_t* pdata = NULL;

    if (qrcode_handle.state != QRCODE_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    if (!((IS_IN_PSRAM_AP(data)) && ((uint32_t)data % 32 == 0))){
        pdata = gcl_heap_caps_malloc(len, GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
        memcpy(pdata, data, len);
    } else {
        pdata = data;
    }

    ret = qrcode_ipc_comp_stream_write(pdata, len);
    if (pdata != data){
        gcl_heap_free(pdata);
    }

    if(ret != 0){
        return -GCL_ERR_COMM_FAIL;
    }

    return 0;
}

int qrcode_gcl_add_callback(uint32_t events, qrcode_gcl_event_cb_t cb, void* arg)
{
    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(qrcode_handle.state != QRCODE_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(qrcode_handle.event_callbacks, events, cb, arg);

    return ret;
}

int qrcode_gcl_remove_callback(qrcode_gcl_event_cb_t cb)
{
    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(qrcode_handle.state != QRCODE_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    
    if(qrcode_handle.event_callbacks == NULL){
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(qrcode_handle.event_callbacks,cb);

    return ret;
}

int qrcode_gcl_engine_start(void)
{
    int ret;
    qrcode_ipc_control_t* control;

    if (qrcode_handle.state < QRCODE_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    control = (qrcode_ipc_control_t*)gcl_heap_caps_malloc(sizeof(qrcode_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = QRCODE_CONTROL_ENGINE_START;
    control->len = 0;
    ret = qrcode_ipc_comp_control(control);
    gcl_heap_free(control);
    if (ret != 0){
        return ret;
    }

    qrcode_handle.state = QRCODE_GCL_STATE_START;

    return ret;
}

int qrcode_gcl_engine_stop(void)
{
    int ret;
    static qrcode_ipc_control_t* control;

    if(qrcode_handle.state < QRCODE_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (qrcode_ipc_control_t*)gcl_heap_caps_malloc(sizeof(qrcode_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = QRCODE_CONTROL_ENGINE_STOP;
    control->len = 0;
    ret = qrcode_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    qrcode_handle.state = QRCODE_GCL_STATE_STOP;

    return 0;
}

int qrcode_gcl_engine_recognize(void)
{
    int ret;
    static qrcode_ipc_control_t* control;

    if(qrcode_handle.state < QRCODE_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (qrcode_ipc_control_t*)gcl_heap_caps_malloc(sizeof(qrcode_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = QRCODE_CONTROL_ENGINE_RECOGNIZE;
    control->len = 0;
    ret = qrcode_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    return 0;
}
