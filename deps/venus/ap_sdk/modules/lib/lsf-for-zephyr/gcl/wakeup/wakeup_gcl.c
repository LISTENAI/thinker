#include <string.h>
#include <zephyr/kernel.h>
#include <gcl_heap.h>
#include <errno_gcp.h>
#include <wakeup_gcl.h>
#include "wakeup_priv.h"
#include "wakeup_ipc.h"
#include <ic_message.h>

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(wakeup_gcl, LOG_LEVEL_INF);

static wakeup_gcl_handle_t wakeup_handle = {
    .state = WAKEUP_GCL_STATE_UNINIT,
};

int wakeup_gcl_init(void)
{
    int ret = 0;

    if (wakeup_handle.state != WAKEUP_GCL_STATE_UNINIT) {
        return -GCL_ERR_INVALID_STATE; 
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_INIT;
    wakeup_handle.event_callbacks = gcl_cb_list_create();
    wakeup_ipc_init(wakeup_handle.event_callbacks);

#define WAKEUP_IPC_CONNECT_TIMEOUT 2000
	uint32_t time =  k_uptime_get_32();
	while(!ic_message_remote_is_connected(IC_MESSAGE_ID_WAKEUP)) {
		k_usleep(100);
		if ((k_uptime_get_32() - time) >= WAKEUP_IPC_CONNECT_TIMEOUT) {
			LOG_ERR("wait ic message remote connect timeout, id:%d", IC_MESSAGE_ID_WAKEUP);
			break;
		}
	}

    ret = wakeup_ipc_comp_create();
    if (ret != 0) {
        LOG_ERR("wakeup_ipc_comp_create failed, ret:%d", ret);
        return ret;
    }

    return 0;
}

int wakeup_gcl_deinit(void)
{
    if (wakeup_handle.state == WAKEUP_GCL_STATE_UNINIT) {
        return -GCL_ERR_INVALID_STATE;
    }

    gcl_cb_list_delete(wakeup_handle.event_callbacks);
    wakeup_handle.state = WAKEUP_GCL_STATE_UNINIT;
    wakeup_handle.event_callbacks = NULL;

    return 0;
}

int wakeup_gcl_params_set(wakeup_gcl_params_t* params)
{
    if (NULL == params) {
        return -GCL_ERR_INVALID_ARG;
    }

    if (wakeup_handle.state == WAKEUP_GCL_STATE_UNINIT) {
        return -GCL_ERR_INVALID_STATE;
    }

    memcpy(&wakeup_handle.params, params, sizeof(wakeup_gcl_params_t));

    return 0;
}

int wakeup_gcl_prepare(void)
{
    int ret;
    wakeup_ipc_params_t *params;

    if (wakeup_handle.state != WAKEUP_GCL_STATE_INIT) {
        return -GCL_ERR_INVALID_STATE;
    }

    ret = wakeup_ipc_comp_prepare();
    if (ret != 0) {
        return ret;
    }

    params = (wakeup_ipc_params_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_params_t) + sizeof(wakeup_gcl_params_t),
                                                    GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);

    params->flags = 0;
    params->len = sizeof(wakeup_gcl_params_t);
    memcpy(params->data, &wakeup_handle.params, sizeof(wakeup_gcl_params_t));

    ret = wakeup_ipc_comp_params(params);
    gcl_heap_free(params);
    if (ret != 0) {
        wakeup_ipc_comp_reset();
        return -GCL_ERR_COMM_FAIL;
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_PREPARE;

    return 0;
}

int wakeup_gcl_reset(void)
{
    int ret;

    if (wakeup_handle.state < WAKEUP_GCL_STATE_PREPARE) {
        return -GCL_ERR_INVALID_STATE;
    }

    if (wakeup_handle.state == WAKEUP_GCL_STATE_START) {
        ret = wakeup_gcl_engine_stop();
        if (ret != 0) {
            return -GCL_ERR_COMM_FAIL;
        }
        wakeup_handle.state = WAKEUP_GCL_STATE_STOP;
    }

    if (wakeup_handle.state == WAKEUP_GCL_STATE_STOP) {
        ret = wakeup_ipc_comp_reset();
        if (ret != 0) {
            return -GCL_ERR_COMM_FAIL;
        }
        wakeup_handle.state = WAKEUP_GCL_STATE_RESET;
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_RESET;

    return 0;
}

int wakeup_gcl_add_callback(uint32_t events, wakeup_gcl_event_cb_t cb, void* arg)
{
    int ret;

    if (NULL == cb) {
        return -GCL_ERR_INVALID_ARG;
    }

    if (wakeup_handle.state != WAKEUP_GCL_STATE_INIT) {
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(wakeup_handle.event_callbacks, events, cb, arg);

    return ret;
}

int wakeup_gcl_remove_callback(wakeup_gcl_event_cb_t cb)
{
    int ret;

    if (NULL == cb) {
        return -GCL_ERR_INVALID_ARG;
    }

    if (wakeup_handle.state != WAKEUP_GCL_STATE_INIT) {
        return -GCL_ERR_INVALID_STATE;
    }
    
    if (wakeup_handle.event_callbacks == NULL) {
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(wakeup_handle.event_callbacks, cb);

    return ret;
}

int wakeup_gcl_engine_start(void)
{
    int ret;

    if(wakeup_handle.state != WAKEUP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = wakeup_ipc_comp_start();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_START;
    return 0;
}

int wakeup_gcl_engine_stop(void)
{
    int ret;

    if((wakeup_handle.state != WAKEUP_GCL_STATE_START) && (wakeup_handle.state != WAKEUP_GCL_STATE_STREAM_PAUSE)){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = wakeup_ipc_comp_stop();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_PREPARE;
    return 0;
}

int wakeup_gcl_stream_pause(void)
{
    int ret;
    wakeup_ipc_control_t *control;

    if (wakeup_handle.state != WAKEUP_GCL_STATE_START) {
        return -GCL_ERR_INVALID_STATE;
    }

    control = (wakeup_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_control_t),
                                                GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = WAKEUP_CONTROL_ENGINE_PAUSE;
    control->len = 0;
    ret = wakeup_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0) {
        return ret;
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_STREAM_PAUSE;

    return ret;
}

int wakeup_gcl_stream_resume(void)
{
    int ret;
    wakeup_ipc_control_t *control;

    if (wakeup_handle.state != WAKEUP_GCL_STATE_STREAM_PAUSE) {
        return -GCL_ERR_INVALID_STATE;
    }

    control = (wakeup_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_control_t),
                                                GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = WAKEUP_CONTROL_ENGINE_RESUME;
    control->len = 0;
    ret = wakeup_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0) {
        return ret;
    }

    wakeup_handle.state = WAKEUP_GCL_STATE_START;

    return ret;
}

int wakeup_gcl_set_ref_gain(uint8_t bmp,int8_t gain_a_val_l,int8_t gain_d_val_l,int8_t gain_a_val_r,int8_t gain_d_val_r)
{
    int ret;
    wakeup_ipc_control_t *control;

    // if((wakeup_handle.state != WAKEUP_GCL_STATE_START) && (wakeup_handle.state != WAKEUP_GCL_STATE_STREAM_PAUSE)){
    //     return -GCL_ERR_INVALID_STATE;
    // }

    control = (wakeup_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_control_t) + 5,
                                                GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    LOG_INF("wakeup_gcl_set_ref_gain");
    control->control = WAKEUP_CONTROL_ENGINE_REF_GAIN;
    control->data[0] = bmp;
    control->data[1] = gain_a_val_l;
    control->data[2] = gain_d_val_l;
    control->data[3] = gain_a_val_r;
    control->data[4] = gain_d_val_r;
    control->len = 5;
    ret = wakeup_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0) {
        return ret;
    }

    return ret;
}

int wakeup_gcl_set_mic_gain(uint8_t adc_index, uint8_t bmp,int8_t gain_a_val_l,int8_t gain_d_val_l,int8_t gain_a_val_r,int8_t gain_d_val_r)
{
    int ret;
    wakeup_ipc_control_t *control;

    // if((wakeup_handle.state != WAKEUP_GCL_STATE_START) && (wakeup_handle.state != WAKEUP_GCL_STATE_STREAM_PAUSE)){
    //     return -GCL_ERR_INVALID_STATE;
    // }

    control = (wakeup_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_control_t) + 6,
                                                GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    LOG_INF("wakeup_gcl_set_mic_gain");
    control->control = WAKEUP_CONTROL_ENGINE_MIC_GAIN;
    control->data[0] = adc_index;
    control->data[1] = bmp;
    control->data[2] = gain_a_val_l;
    control->data[3] = gain_d_val_l;
    control->data[4] = gain_a_val_r;
    control->data[5] = gain_d_val_r;
    control->len = 6;
    ret = wakeup_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0) {
        return ret;
    }

    return ret;
}

int wakeup_gcl_switch_engine_state_unwakeup(void)
{
    int ret;
    wakeup_ipc_control_t *control;

    if((wakeup_handle.state != WAKEUP_GCL_STATE_START) && (wakeup_handle.state != WAKEUP_GCL_STATE_STREAM_PAUSE)){
        return -GCL_ERR_INVALID_STATE;
    }

    control = (wakeup_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_control_t) + 1,
                                                GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    LOG_INF("wakeup_gcl_switch_engine_mode_recognition");
    control->control = WAKEUP_CONTROL_ENGINE_CHANGE_MODE;
    control->data[0] = WAKEUP_CONTROL_ENGINE_MODE_WAKEUP;
    control->len = 1;
    ret = wakeup_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0) {
        return ret;
    }

    return ret;
}

int wakeup_gcl_set_debug_mode(uint8_t enable)
{
    int ret;
    wakeup_ipc_control_t *control;

    control = (wakeup_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wakeup_ipc_control_t) + 1,
                                            GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    LOG_INF("wakeup_gcl_set_debug_mode");
    control->control = WAKEUP_CONTROL_ENGINE_DEBUG_MODE_EN;
    control->data[0] = enable;
    control->len = 1;
    ret = wakeup_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0) {
        return ret;
    }

    return ret;
}
