#include <string.h>
#include <zephyr/kernel.h>
#include <gcl_heap.h>
#include <csps_gcl.h>
#include <errno_gcp.h>
#include "csps_ipc.h"
#include "priv_csps.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcl_csp, LOG_LEVEL_INF);

#define CSPS_PARAMS_ALG_CSPS_EN          (1)
#define CSPS_PARAMS_ALG_VAD_EN           (1)
#define CSPS_PARAMS_ALG_VAD_THRESHOLD    (10)
#define CSPS_PARAMS_ALG_VAD_GAP          (30)
#define CSPS_PARAMS_ALG_CSPS_TYPE        (0)
#define CSPS_PARAMS_ADC_A_GAIN           (36)
#define CSPS_PARAMS_ADC_D_GAIN           (0)
#define CSPS_PARAMS_STREAM_CUT_FRONT_MS  (0)
#define CSPS_PARAMS_STREAM_CUT_LAST_MS   (0)
#define CSPS_PARAMS_STREAM_DIRECTION     (0)
#define CSPS_PARAMS_STREAM_CHANNEL_INDEX (0)

static void parameter_deinit(csps_gcl_params_t* params);

csps_gcl_handle_t csps_handle = {
    .state = CSPS_GCL_STATE_UNINIT,
};

int csps_gcl_init(void)
{
    int ret = 0;

    if(csps_handle.state != CSPS_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }
    parameter_deinit(&csps_handle.params);
    csps_handle.state = CSPS_GCL_STATE_INIT;
    csps_handle.event_callbacks = gcl_cb_list_create();
    csps_ipc_init(csps_handle.event_callbacks);

    ret = csps_ipc_comp_create();
    if(ret != 0){
        return ret;
    }

    return 0;
}

int csps_gcl_deinit(void)
{
    /*TODO*/
    if(csps_handle.state != CSPS_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    gcl_cb_list_delete(csps_handle.event_callbacks);
    csps_handle.state = CSPS_GCL_STATE_UNINIT;
    csps_handle.event_callbacks = NULL;
    return 0;
}

int csps_gcl_params_get(csps_gcl_params_t* params){

    memcpy(params,&csps_handle.params,sizeof(csps_gcl_params_t));
    return 0;
}

int csps_gcl_params_set(csps_gcl_params_t* params){
    
    if(NULL == params){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csps_handle.state != CSPS_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    memcpy(&csps_handle.params ,params,sizeof(csps_gcl_params_t));
    return 0;
}

int csps_gcl_prepare(void)
{
    int ret;
    csps_ipc_params_t* params;

    if(csps_handle.state != CSPS_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = csps_ipc_comp_prepare();
    if(ret != 0){
        return ret;
    }

    params = (csps_ipc_params_t*)gcl_heap_caps_malloc(sizeof(csps_ipc_params_t) + sizeof(csps_gcl_params_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
    params->flags = 0;
    params->len = sizeof(csps_gcl_params_t);
    memcpy(params->data,&csps_handle.params,sizeof(csps_gcl_params_t));

    ret = csps_ipc_comp_params(params);
    gcl_heap_free(params);
    if(ret != 0){
        csps_ipc_comp_reset();
        return -GCL_ERR_INVALID_STATE;
    }    

    csps_handle.state = CSPS_GCL_STATE_PREPARE;
    return 0;
}

int csps_gcl_reset(void)
{
    int ret;

    if(csps_handle.state < CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    if(csps_handle.state == CSPS_GCL_STATE_START){
        ret = csps_ipc_comp_stop();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        csps_handle.state = CSPS_GCL_STATE_STOP;
    }

    if(csps_handle.state == CSPS_GCL_STATE_STOP){
        ret = csps_ipc_comp_reset();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        csps_handle.state = CSPS_GCL_STATE_RESET;
    }

    csps_handle.state = CSPS_GCL_STATE_RESET;
    return 0;

}

int csps_gcl_set_read_type(uint32_t type)
{
    int ret;
    csps_ipc_control_t* control;

    if(csps_handle.state > CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    
    control = (csps_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csps_ipc_control_t) + sizeof(type),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSPS_CONTROL_ENGINE_READ_TYPE;
    control->len = sizeof(type);
    memcpy(control->data, &type, control->len);
    ret = csps_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    return ret;
}

int csps_gcl_start(void)
{
    int ret;

    if(csps_handle.state != CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = csps_ipc_comp_start();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    csps_handle.state = CSPS_GCL_STATE_START;
    return 0;
}


int csps_gcl_stop(void)
{
    int ret;

    if(csps_handle.state != CSPS_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = csps_ipc_comp_stop();
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }

    csps_handle.state = CSPS_GCL_STATE_PREPARE;
    return 0;

}

int csps_gcl_stream_write(uint8_t* data,uint32_t len){
    int ret;
    uint8_t* pdata = NULL;

    if(csps_handle.state != CSPS_GCL_STATE_START){
        return -GCL_ERR_INVALID_STATE;
    }

    if(len != CSPS_FRAME_BYTES){
        return -GCL_ERR_INVALID_ARG;
    }
    
    if(!((IS_IN_PSRAM_AP(data))&&((uint32_t)data%32 == 0))){
        pdata = gcl_heap_caps_malloc(len,GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
        memcpy(pdata,data,len);
    }
    else{
        pdata = data;
    }

    ret = csps_ipc_comp_stream_write(pdata,len);
    if(pdata != data){
        gcl_heap_free(pdata);
    }
   
    if(ret != 0){
        return -GCL_ERR_INVALID_STATE;
    }
    return 0;
}


int csps_gcl_add_callback(uint32_t events,csps_gcl_event_cb_t cb,void* arg){

    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csps_handle.state != CSPS_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(csps_handle.event_callbacks,events, cb,arg);
    

    return ret;
}

int csps_gcl_remove_callback(csps_gcl_event_cb_t cb){

    int ret;
    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csps_handle.state != CSPS_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    
    if(csps_handle.event_callbacks == NULL){
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(csps_handle.event_callbacks,cb);

    return ret;

}

int csps_gcl_engine_trigger_start(const char* phonetic){
    int ret;
    csps_ipc_control_t* control;
   

    if(NULL == phonetic){
        return -GCL_ERR_INVALID_ARG;
    }

    if(csps_handle.state < CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    
    control = (csps_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csps_ipc_control_t) + strlen(phonetic)+1,
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSPS_CONTROL_ENGINE_START;
    control->len = strlen(phonetic)+1;
    memcpy(control->data,phonetic,control->len);
    ret = csps_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return ret;
}

int csps_gcl_engine_trigger_flush_rlt(void){
    int ret;
    csps_ipc_control_t* control;

    if(csps_handle.state < CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (csps_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csps_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSPS_CONTROL_ENGINE_FLUSH_RLT;
    control->len = 0;
    ret = csps_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return 0;
}

int csps_gcl_engine_trigger_stop(void){
    int ret;
    static csps_ipc_control_t* control;

    if(csps_handle.state < CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (csps_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csps_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSPS_CONTROL_ENGINE_STOP;
    control->len = 0;
    ret = csps_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }   

    return 0;
}

int csps_gcl_engine_trigger_abort(void){

    int ret;
    csps_ipc_control_t* control;
   
    if(csps_handle.state < CSPS_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (csps_ipc_control_t*)gcl_heap_caps_malloc(sizeof(csps_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = CSPS_CONTROL_ENGINE_ABORT;
    control->len = 0;
    ret = csps_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    return 0;
}


static void parameter_deinit(csps_gcl_params_t* params){
    
    params->alg_csps_en = CSPS_PARAMS_ALG_CSPS_EN;
    params->alg_vad_en = CSPS_PARAMS_ALG_VAD_EN;
    params->alg_vad_threshold = CSPS_PARAMS_ALG_VAD_THRESHOLD;
    params->alg_vad_gap = CSPS_PARAMS_ALG_VAD_GAP;
    params->csp_type = CSPS_PARAMS_ALG_CSPS_TYPE;
    params->adc_a_gain = CSPS_PARAMS_ADC_A_GAIN;
    params->adc_d_gain = CSPS_PARAMS_ADC_D_GAIN;
    params->stream_cut_front_ms = CSPS_PARAMS_STREAM_CUT_FRONT_MS;
    params->stream_cut_last_ms = CSPS_PARAMS_STREAM_CUT_LAST_MS;
    params->stream_direction = CSPS_PARAMS_STREAM_DIRECTION;
    params->stream_channel_index = CSPS_PARAMS_STREAM_CHANNEL_INDEX;
}

