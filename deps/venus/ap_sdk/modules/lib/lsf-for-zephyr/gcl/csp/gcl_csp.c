#include <string.h>
#include <zephyr/zephyr.h>
#include <gcl_heap.h>
#include <csp_gcl.h>
#include <errno_gcp.h>
#include "csp_ipc.h"
#include "priv_csp.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcl_csp, LOG_LEVEL_INF);

#define CSP_PARAMS_ALG_CSP_EN           (1)
#define CSP_PARAMS_ALG_VAD_EN           (1)
#define CSP_PARAMS_ALG_VAD_THRESHOLD    (10)
#define CSP_PARAMS_ALG_VAD_GAP          (30)
#define CSP_PARAMS_ADC_A_GAIN           (36)
#define CSP_PARAMS_ADC_D_GAIN           (0)
#define CSP_PARAMS_STREAM_CUT_FRONT_MS  (0)
#define CSP_PARAMS_STREAM_CUT_LAST_MS   (0)
#define CSP_PARAMS_STREAM_DIRECTION     (0)
#define CSP_PARAMS_STREAM_CHANNEL_INDEX (0)

static void parameter_deinit(csp_gcl_params_t* params);

csp_gcl_handle_t csp_handle = {
    .state = CSP_GCL_STATE_UNINIT,
};

int csp_gcl_init(void)
{
    int ret = 0;

    if(csp_handle.state != CSP_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }
    parameter_deinit(&csp_handle.params);
    csp_handle.state = CSP_GCL_STATE_INIT;
    csp_handle.event_callbacks = gcl_cb_list_create();
    csp_ipc_init(csp_handle.event_callbacks);

    ret = csp_ipc_comp_create();
    if(ret != 0){
        return ret;
    }

    return 0;
}

int csp_gcl_deinit(void)
{
    /*TODO*/
    if(csp_handle.state != CSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    gcl_cb_list_delete(csp_handle.event_callbacks);
    csp_handle.state = CSP_GCL_STATE_UNINIT;
    csp_handle.event_callbacks = NULL;
    return 0;
}

int csp_gcl_params_get(csp_gcl_params_t* params){

    memcpy(params,&csp_handle.params,sizeof(csp_gcl_params_t));
    return 0;
}

int csp_gcl_params_set(csp_gcl_params_t* params){
    
    if(NULL == params){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csp_handle.state != CSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    memcpy(&csp_handle.params ,params,sizeof(csp_gcl_params_t));
    return 0;
}

int csp_gcl_prepare(void)
{
    int ret;
    csp_ipc_params_t* params;

    if(csp_handle.state != CSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = csp_ipc_comp_prepare();
    if(ret != 0){
        return ret;
    }

    params = (csp_ipc_params_t*)gcl_heap_caps_malloc(sizeof(csp_ipc_params_t) + sizeof(csp_gcl_params_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    params->flags = 0;
    params->len = sizeof(csp_gcl_params_t);
    memcpy(params->data,&csp_handle.params,sizeof(csp_gcl_params_t));

    ret = csp_ipc_comp_params(params);
    gcl_heap_free(params);
    if(ret != 0){
        csp_ipc_comp_reset();
        return -GCL_ERR_INVALID_STATE;
    }    

    csp_handle.state = CSP_GCL_STATE_PREPARE;
    return 0;
}

int csp_gcl_reset(void)
{
    int ret;

    if(csp_handle.state < CSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    if(csp_handle.state == CSP_GCL_STATE_START){
        ret = csp_ipc_comp_stop();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        csp_handle.state = CSP_GCL_STATE_STOP;
    }

    if(csp_handle.state == CSP_GCL_STATE_STOP){
        ret = csp_ipc_comp_reset();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        csp_handle.state = CSP_GCL_STATE_RESET;
    }

    csp_handle.state = CSP_GCL_STATE_RESET;
    return 0;

}


int csp_gcl_start(void)
{
    int ret;

    if(csp_handle.state != CSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = csp_ipc_comp_start();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    csp_handle.state = CSP_GCL_STATE_START;
    return 0;
}


int csp_gcl_stop(void)
{
    int ret;

    if(csp_handle.state != CSP_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = csp_ipc_comp_stop();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    csp_handle.state = CSP_GCL_STATE_PREPARE;
    return 0;

}

int csp_gcl_stream_write(uint8_t* data,uint32_t len){
    int ret;
    uint8_t* pdata = NULL;

    if(csp_handle.state != CSP_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    if(len != CSP_FRAME_BYTES){
        return -GCL_ERR_INVALID_ARG;
    }
    
    if(!((IS_IN_PSRAM_AP(data))&&((uint32_t)data%32 == 0))){
        pdata = gcl_heap_caps_malloc(len,GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
        memcpy(pdata,data,len);
    }
    else{
        pdata = data;
    }

    ret = csp_ipc_comp_stream_write(pdata,len);
    if(pdata != data){
        gcl_heap_free(pdata);
    }
   
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }
    return 0;
}


int csp_gcl_add_callback(uint32_t events,csp_gcl_event_cb_t cb,void* arg){

    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csp_handle.state != CSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(csp_handle.event_callbacks,events, cb,arg);
    

    return ret;
}

int csp_gcl_remove_callback(csp_gcl_event_cb_t cb){

    int ret;
    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csp_handle.state != CSP_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    
    if(csp_handle.event_callbacks == NULL){
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(csp_handle.event_callbacks,cb);

    return ret;

}

int csp_gcl_engine_trigger_start(const char* phonetic){
    int ret;
    csp_ipc_control_t* control;
   

    if(NULL == phonetic){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csp_handle.state < CSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    
    control = (csp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csp_ipc_control_t) + strlen(phonetic)+1,
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSP_CONTROL_ENGINE_START;
    control->len = strlen(phonetic)+1;
    memcpy(control->data,phonetic,control->len);
    ret = csp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return ret;
}

int csp_gcl_engine_trigger_flush_rlt(void){
    int ret;
    csp_ipc_control_t* control;

    if(csp_handle.state < CSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (csp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csp_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSP_CONTROL_ENGINE_FLUSH_RLT;
    control->len = 0;
    ret = csp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return 0;
}

int csp_gcl_engine_trigger_stop(void){
    int ret;
    static csp_ipc_control_t* control;

    if(csp_handle.state < CSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (csp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csp_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSP_CONTROL_ENGINE_STOP;
    control->len = 0;
    ret = csp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }   

    return 0;
}

int csp_gcl_engine_trigger_abort(void){

    int ret;
    csp_ipc_control_t* control;
   
    if(csp_handle.state < CSP_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (csp_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csp_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSP_CONTROL_ENGINE_ABORT;
    control->len = 0;
    ret = csp_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    return 0;
}


static void parameter_deinit(csp_gcl_params_t* params){
    
    params->alg_csp_en = CSP_PARAMS_ALG_CSP_EN;
    params->alg_vad_en = CSP_PARAMS_ALG_VAD_EN;
    params->alg_vad_threshold = CSP_PARAMS_ALG_VAD_THRESHOLD;
    params->alg_vad_gap = CSP_PARAMS_ALG_VAD_GAP;
    params->adc_a_gain = CSP_PARAMS_ADC_A_GAIN;
    params->adc_d_gain = CSP_PARAMS_ADC_D_GAIN;
    params->stream_cut_front_ms = CSP_PARAMS_STREAM_CUT_FRONT_MS;
    params->stream_cut_last_ms = CSP_PARAMS_STREAM_CUT_LAST_MS;
    params->stream_direction = CSP_PARAMS_STREAM_DIRECTION;
    params->stream_channel_index = CSP_PARAMS_STREAM_CHANNEL_INDEX;
}

