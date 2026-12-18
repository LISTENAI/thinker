#include <string.h>
#include <gcl_heap.h>
#include <wsp_gcl.h>
#include <errno_gcp.h>
#include "wsp_ipc.h"
#include "priv_wsp.h"


#include <version.h>
#if (KERNEL_VERSION_MAJOR == 3)&& (KERNEL_VERSION_MINOR == 4)
#include <zephyr/logging/log.h>
#include <zephyr/kernel.h>
#else
#include <zephyr/zephyr.h>
#include <logging/log.h>
#endif
LOG_MODULE_REGISTER(gcl_wsp, LOG_LEVEL_INF);

#define WSP_PARAMS_ALG_WSP_EN           (1)
#define WSP_PARAMS_ALG_VAD_EN           (1)
#define WSP_PARAMS_ALG_VAD_THRESHOLD    (10)
#define WSP_PARAMS_ALG_VAD_GAP          (30)
#define WSP_PARAMS_ADC_A_GAIN           (36)
#define WSP_PARAMS_ADC_D_GAIN           (0)
#define WSP_PARAMS_STREAM_CUT_FRONT_MS  (0)
#define WSP_PARAMS_STREAM_CUT_LAST_MS   (0)
#define WSP_PARAMS_STREAM_DIRECTION     (0)
#define WSP_PARAMS_STREAM_CHANNEL_INDEX (0)

static void parameter_deinit(wsp_gcl_params_t* params);

wsp_gcl_handle_t wsp_handle = {
    .state = WSP_GCL_STATE_UNINIT,
};

int wsp_gcl_init(void)
{
    int ret = 0;

    if(wsp_handle.state != WSP_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }
    parameter_deinit(&wsp_handle.params);
    wsp_handle.state = WSP_GCL_STATE_INIT;
    wsp_handle.event_callbacks = gcl_cb_list_create();
    wsp_ipc_init(wsp_handle.event_callbacks);

    ret = wsp_ipc_comp_create();
    if(ret != 0){
        return ret;
    }

    return 0;
}

int wsp_gcl_deinit(void)
{
    /*TODO*/
    if(wsp_handle.state != WSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    gcl_cb_list_delete(wsp_handle.event_callbacks);
    wsp_handle.state = WSP_GCL_STATE_UNINIT;
    wsp_handle.event_callbacks = NULL;
    return 0;
}

int wsp_gcl_params_get(wsp_gcl_params_t* params){

    memcpy(params,&wsp_handle.params,sizeof(wsp_gcl_params_t));
    return 0;
}

int wsp_gcl_params_set(wsp_gcl_params_t* params){
    
    if(NULL == params){
        return -GCL_ERR_INVALID_ARG;
    }

    if(wsp_handle.state != WSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    memcpy(&wsp_handle.params ,params,sizeof(wsp_gcl_params_t));
    return 0;
}

int wsp_gcl_prepare(void)
{
    int ret;
    wsp_ipc_params_t* params;

    if(wsp_handle.state != WSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = wsp_ipc_comp_prepare();
    if(ret != 0){
        return ret;
    }

    params = (wsp_ipc_params_t*)gcl_heap_caps_malloc(sizeof(wsp_ipc_params_t) + sizeof(wsp_gcl_params_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    params->flags = 0;
    params->len = sizeof(wsp_gcl_params_t);
    memcpy(params->data,&wsp_handle.params,sizeof(wsp_gcl_params_t));

    ret = wsp_ipc_comp_params(params);
    gcl_heap_free(params);
    if(ret != 0){
        wsp_ipc_comp_reset();
        return -GCL_ERR_INVALID_STATE;
    }    

    wsp_handle.state = WSP_GCL_STATE_PREPARE;
    return 0;
}

int wsp_gcl_reset(void)
{
    int ret;

    if(wsp_handle.state < WSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    if(wsp_handle.state == WSP_GCL_STATE_START){
        ret = wsp_ipc_comp_stop();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        wsp_handle.state = WSP_GCL_STATE_STOP;
    }

    if(wsp_handle.state == WSP_GCL_STATE_STOP){
        ret = wsp_ipc_comp_reset();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        wsp_handle.state = WSP_GCL_STATE_RESET;
    }

    wsp_handle.state = WSP_GCL_STATE_RESET;
    return 0;

}


int wsp_gcl_start(void)
{
    int ret;

    if(wsp_handle.state != WSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = wsp_ipc_comp_start();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    wsp_handle.state = WSP_GCL_STATE_START;
    return 0;
}


int wsp_gcl_stop(void)
{
    int ret;

    if(wsp_handle.state != WSP_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = wsp_ipc_comp_stop();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    wsp_handle.state = WSP_GCL_STATE_PREPARE;
    return 0;

}

int wsp_gcl_stream_write(uint8_t* data,uint32_t len){
    int ret;
    uint8_t* pdata = NULL;

    if(wsp_handle.state != WSP_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    if(len != WSP_FRAME_BYTES){
        return -GCL_ERR_INVALID_ARG;
    }
    
    if(!((IS_IN_PSRAM_AP(data))&&((uint32_t)data%32 == 0))){
        pdata = gcl_heap_caps_malloc(len,GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
        memcpy(pdata,data,len);
    }
    else{
        pdata = data;
    }

    ret = wsp_ipc_comp_stream_write(pdata,len);
    if(pdata != data){
        gcl_heap_free(pdata);
    }
   
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }
    return 0;
}


int wsp_gcl_add_callback(uint32_t events,wsp_gcl_event_cb_t cb,void* arg){

    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(wsp_handle.state != WSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(wsp_handle.event_callbacks,events, cb,arg);
    

    return ret;
}

int wsp_gcl_remove_callback(wsp_gcl_event_cb_t cb){

    int ret;
    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(wsp_handle.state != WSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    
    if(wsp_handle.event_callbacks == NULL){
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(wsp_handle.event_callbacks,cb);

    return ret;

}

int wsp_gcl_engine_trigger_start(int32_t rectify_enable){
    int ret;
    wsp_ipc_control_t* control;
   
    if(wsp_handle.state < WSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    
    control = (wsp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wsp_ipc_control_t) ,
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = WSP_CONTROL_ENGINE_START;
    control->len = sizeof(int32_t);
    *(int32_t*)control->data = rectify_enable;
    ret = wsp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return ret;
}

int wsp_gcl_engine_trigger_flush_rlt(void){
    int ret;
    wsp_ipc_control_t* control;

    if(wsp_handle.state < WSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (wsp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wsp_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = WSP_CONTROL_ENGINE_FLUSH_RLT;
    control->len = 0;
    ret = wsp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return 0;
}

int wsp_gcl_engine_trigger_stop(void){
    int ret;
    static wsp_ipc_control_t* control;

    if(wsp_handle.state < WSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (wsp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wsp_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = WSP_CONTROL_ENGINE_STOP;
    control->len = 0;
    ret = wsp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }   

    return 0;
}

int wsp_gcl_engine_trigger_abort(void){

    int ret;
    wsp_ipc_control_t* control;
   
    if(wsp_handle.state < WSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (wsp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(wsp_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = WSP_CONTROL_ENGINE_ABORT;
    control->len = 0;
    ret = wsp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    return 0;
}


static void parameter_deinit(wsp_gcl_params_t* params){
    
    params->alg_wsp_en = WSP_PARAMS_ALG_WSP_EN;
    params->alg_vad_en = WSP_PARAMS_ALG_VAD_EN;
    params->alg_vad_threshold = WSP_PARAMS_ALG_VAD_THRESHOLD;
    params->alg_vad_gap = WSP_PARAMS_ALG_VAD_GAP;
    params->adc_a_gain = WSP_PARAMS_ADC_A_GAIN;
    params->adc_d_gain = WSP_PARAMS_ADC_D_GAIN;
    params->stream_cut_front_ms = WSP_PARAMS_STREAM_CUT_FRONT_MS;
    params->stream_cut_last_ms = WSP_PARAMS_STREAM_CUT_LAST_MS;
    params->stream_direction = WSP_PARAMS_STREAM_DIRECTION;
    params->stream_channel_index = WSP_PARAMS_STREAM_CHANNEL_INDEX;
    
}

