#include <string.h>
#include <zephyr/zephyr.h>
#include <gcl_heap.h>
#include <translation_gcl.h>
#include <errno_gcp.h>
#include "./priv/priv_translation.h"
#include "./priv/translation_ipc.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcl_translation, LOG_LEVEL_INF);


translation_gcl_handle_t translation_handle = {
    .state = TRANSLATION_GCL_STATE_UNINIT,
};

int translation_gcl_init(void)
{
    int ret = 0;

    if(translation_handle.state != TRANSLATION_GCL_STATE_UNINIT){
        return -GCL_ERR_INVALID_STATE;
    }

    translation_handle.state = TRANSLATION_GCL_STATE_INIT;
    translation_handle.event_callbacks = gcl_cb_list_create();
    translation_ipc_init(translation_handle.event_callbacks);

    ret = translation_ipc_comp_create();
    if(ret != 0){
        return ret;
    }

    return 0;
}

int translation_gcl_deinit(void)
{
    /*TODO*/
    if(translation_handle.state != TRANSLATION_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    gcl_cb_list_delete(translation_handle.event_callbacks);
    translation_handle.state = TRANSLATION_GCL_STATE_UNINIT;
    translation_handle.event_callbacks = NULL;
    return 0;
}

int translation_gcl_prepare(void)
{
    int ret;
    if(translation_handle.state != TRANSLATION_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = translation_ipc_comp_prepare();
    if(ret != 0){
        return ret;
    }

    translation_handle.state = TRANSLATION_GCL_STATE_PREPARE;
    return 0;
}

int translation_gcl_reset(void)
{
    int ret;

    if(translation_handle.state < TRANSLATION_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }

    if(translation_handle.state == TRANSLATION_GCL_STATE_STOP){
        ret = translation_ipc_comp_reset();
        if(ret != 0){
            return -GCL_ERR_INVALID_STATE;
        }
        translation_handle.state = TRANSLATION_GCL_STATE_RESET;
    }

    translation_handle.state = TRANSLATION_GCL_STATE_RESET;
    return 0;
}


int translation_gcl_add_callback(uint32_t events,translation_gcl_event_cb_t cb,void* arg){

    int ret;

    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(translation_handle.state != TRANSLATION_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }

    ret = gcl_cb_list_add_callback(translation_handle.event_callbacks,events, cb,arg);
    

    return ret;
}

int translation_gcl_remove_callback(translation_gcl_event_cb_t cb){

    int ret;
    if(NULL == cb){
        return -GCL_ERR_INVALID_ARG;
    }

    if(translation_handle.state != TRANSLATION_GCL_STATE_INIT){
        return -GCL_ERR_INVALID_STATE;
    }
    
    if(translation_handle.event_callbacks == NULL){
        return -GCL_ERR_NOT_SUPPORTED;
    }
    ret = gcl_cb_list_remove_callback(translation_handle.event_callbacks,cb);

    return ret;

}

int translation_gcl_text(const char* text){
    int ret;
    translation_ipc_control_t* control;
   

    if(NULL == text){
        return -GCL_ERR_INVALID_ARG;
    }

    if(translation_handle.state < TRANSLATION_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    
    control = (translation_ipc_control_t*)gcl_heap_caps_malloc(sizeof(translation_ipc_control_t) + strlen(text)+1,
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = TRANSLATION_CONTROL_ENGINE_TEXT_START;
    control->len = strlen(text)+1;
    memcpy(control->data,text,control->len);
    ret = translation_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }    

    return ret;
}

int translation_gcl_text_abort(void){

    int ret;
    translation_ipc_control_t* control;
   
    if(translation_handle.state < TRANSLATION_GCL_STATE_PREPARE){
        return -GCL_ERR_INVALID_STATE;
    }
    control = (translation_ipc_control_t*)gcl_heap_caps_malloc(sizeof(translation_ipc_control_t),
                                                    GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);

    control->control = TRANSLATION_CONTROL_ENGINE_TEXT_ABORT;
    control->len = 0;
    ret = translation_ipc_comp_control(control);
    gcl_heap_free(control);
    if(ret != 0){
        return ret;
    }

    return 0;
}
