#include <string.h>
#include <csk_malloc.h>
#include "xtensa/xos.h"
#include "comp_res_ipc.h"
#include "assert.h"
#include "../utils/list.h"
#include "../comp_context.h"
#define CLOG_LEVEL              CLOG_LEVEL_VBS
#include "venus_log.h"

#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)
#define CACHE_LINE_SIZE   (32)
#define RES_UPDATE_WAIT_TIMEOUT_MS   (1000)
typedef struct {

    comp_ipc_header_t hdr;
	uint8_t comp_type;
	uint8_t comp_cmd;
    union {
        struct{
            uint8_t flags;
        }req;
        struct{
            uint8_t err;
        }reply;
    };
	
	uint16_t len;
	uint32_t address;
} __attribute__((packed)) ipc_components_message_t;

typedef struct{
    struct list_item list;	/**< list of component drivers */
    comp_res_mgr_item_ipc_t res;
}comp_resource_item_list_t;
typedef struct{
    comp_resource_item_list_t items;
    XosSem sem_sync;
}comp_resource_info_t;

static comp_resource_info_t comp_resource_info;
static int comp_resource_update(comp_res_mgr_item_ipc_t* res);

int comp_resource_init(void){

    memset(&comp_resource_info,0,sizeof(comp_resource_info_t));
    list_init(&comp_resource_info.items.list);
    xos_sem_create(&comp_resource_info.sem_sync, XOS_SEM_WAIT_PRIORITY, 0);

    return 0;
}
extern void res_update(void);

int comp_resource_control(void* ipc_data){


	ipc_components_message_t* ipc = (ipc_components_message_t*)ipc_data;
    comp_res_mgr_ipc_t* res_mgr;
    int i;

    ASSERT(!((ipc->address%CACHE_LINE_SIZE) && (ipc->len%CACHE_LINE_SIZE)) , "comp_resource_control address(%p) or len(%d) not aligned according to 32 bytes", ipc->address,ipc->len);
    xthal_dcache_region_invalidate((void*)ipc->address,ipc->len);
    #pragma flush_memory

    res_mgr = (comp_res_mgr_ipc_t*)ipc->address;
    for(i=0;i<res_mgr->number;i++){
        comp_resource_update(&res_mgr->item[i]);
    }

    res_update();			// 资源管理器初始化
    xos_sem_put(&comp_resource_info.sem_sync);
    return 0;
}

int comp_resource_wait_for_update(void){
    int ret;

    ret = xos_sem_get_timeout(&comp_resource_info.sem_sync, xos_msecs_to_cycles(RES_UPDATE_WAIT_TIMEOUT_MS));
    if (ret != 0)
    {
        CLOGE("Components wait for resource info timeout(%d) ms!\n", RES_UPDATE_WAIT_TIMEOUT_MS);
    }
    return ret;
}

static int comp_resource_update(comp_res_mgr_item_ipc_t* res){

    struct list_item *clist;
    comp_resource_item_list_t* res_list;
	list_for_item(clist, &comp_resource_info.items.list) {
        res_list = container_of(clist, comp_resource_item_list_t, list);
        if(res_list->res.res_type == res->res_type)
        {
            memcpy(&res_list->res,res,sizeof(res_list->res));
            CLOGW("Update to components resource type %d address %p size 0x%x",res->res_type,res->res_addr,res->res_size);
            return 0;
        }
	}
    res_list = csk_malloc(sizeof(comp_resource_item_list_t));
    memset(res_list,0,sizeof(comp_resource_item_list_t));
    memcpy(&res_list->res,res,sizeof(comp_res_mgr_item_ipc_t));
    list_item_append(&res_list->list,&comp_resource_info.items.list);

    CLOGI("Add components resource type %d address %p size 0x%x",res->res_type,res->res_addr,res->res_size);

    return 0;
}

static uint32_t comp_res_get_addr(uint32_t type){
    struct list_item *clist;
    comp_resource_item_list_t* res_list;
    uint32_t address = 0;
	list_for_item(clist, &comp_resource_info.items.list) {
        res_list = container_of(clist, comp_resource_item_list_t, list);
        if(res_list->res.res_type == type)
        {
            return res_list->res.res_addr;
        }
	}

    if(type == COMP_RES_GCL_IPC_OCR_CUTLINE){
        address = CONFIG_CUTLINE_RESOURCE_ADDR;
    } 
    else if(type == COMP_RES_GCL_IPC_OCR_MODEL){
#if (CONFIG_OCR_RESOURCE_IN_NOR_FLASH)
        address = CONFIG_OCR_RESOURCE_ADDR;
#else
        ASSERT(0,"Invalid OCR model resource");
#endif
    }
    else if(type == COMP_RES_GCL_IPC_TTS_FRONT){
        address = CONFIG_RES_XTTS_FRONT_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_TTS_REAR){

#if (CONFIG_XTTS_RESOURCE_IN_NOR_FLASH)
	    address = CONFIG_RES_XTTS_FRONT_ADDR;
#else
        ASSERT(0,"Invalid XTTS rear resource");
#endif

    }
    else if(type == COMP_RES_GCL_IPC_TTS_ROLE){
        address = CONFIG_RES_XTTS_ROLE_ADDR;
    }      
    else if(type == COMP_RES_GCL_IPC_CSP_ENCODER){
        address = CONFIG_RES_CSP_ENCODER_ADDR;
    }      
    else if(type == COMP_RES_GCL_IPC_CSP_CTC_ENCODER){
        address = CONFIG_RES_CSP_CTC_ENCODER_ADDR;
    }    
    else if(type == COMP_RES_GCL_IPC_CSP_DECODER){
        address = CONFIG_RES_CSP_DECODER_ADDR;
    }    
    else if(type == COMP_RES_GCL_IPC_WSP_ENCODER){
        address = CONFIG_RES_WSP_ENCODER_ADDR;
    }      
    else if(type == COMP_RES_GCL_IPC_WSP_DECODER){
        address = CONFIG_RES_WSP_DECODER_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_TRANSLATION_DICT){
        address = CONFIG_RES_TRANSLATION_DICT_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_TRANSLATION_ENCODER){
        address = CONFIG_RES_TRANSLATION_ENCODER_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_TRANSLATION_DB){
        address = CONFIG_RES_TRANSLATION_DB_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_SPD_BODY_DETECT){
        address = CONFIG_RES_SPD_BODY_DETECT_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_SPD_KEY_POINTS){
        address = CONFIG_RES_SPD_KEY_POINTS_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_SPD_SIT_POSE){
        address = CONFIG_RES_SPD_SIT_POSE_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_CSPS_AUDIO_ENCODER){
        address = CONFIG_RES_CSPS_AUDIO_ENCODER_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_CSPS_TEXT_ENCODER){
        address = CONFIG_RES_CSPS_TEXT_ENCODER_ADDR;
    }
    else if(type == COMP_RES_GCL_IPC_CSPS_TEXT_AUDIO_DECODER){
        address = CONFIG_RES_CSPS_TEXT_AUDIO_DECODER_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_AI_WRAP_CONFIG) {
        address = CONFIG_RES_AIWRAP_CONFIG_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_CAE_MLP) {
        address = CONFIG_RES_CAE_MLP_ADDR;
        CLOGI("cae mlp addr: 0x%X", address);
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_ESR_MLP) {
        address = CONFIG_RES_ESR_MLP_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_ESR_MAIN) {
        address = CONFIG_RES_ESR_MAIN_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_ESR_CMDS) {
        address = CONFIG_RES_ESR_CMDS_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_DETECT) {
        address = CONFIG_RES_FD_FACE_DETECT_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_ALIGN) {
        address = CONFIG_RES_FD_FACE_ALIGN_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_VERIFY) {
        address = CONFIG_RES_FD_FACE_VERIFY_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_FD_ANTI_SPOOFING) {
        address = CONFIG_RES_FD_ANTI_SPOOFING_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_DEPTH) {
        address = CONFIG_RES_FD_FACE_DEPTH_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_FD_ANTI_BILINEAR) {
        address = CONFIG_RES_FD_ANTI_BILINEAR_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_THINKER_MODEL) {
        address = CONFIG_RES_THINKER_MODEL_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_HSD_HEAD_SHOULDER) {
        address = CONFIG_RES_HSD_HEAD_SHOULDER_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_HSD_GESTURE_RECOGNITION) {
        address = CONFIG_RES_HSD_GESTURE_RECOGNITION_ADDR;
    }
    else if (type == COMP_RES_GCL_IPC_HSD_HEAD_TRACK) {
        address = CONFIG_RES_HSD_HEAD_TRACK_ADDR;
    }
    else{
        CLOGE("Unknown resource type(%d))",type);
    }
    CLOGW("Unable to get resource(%d) address, using default value(%p)",type,address);
    return address;

}

static uint32_t comp_res_get_size(uint32_t type){
    struct list_item *clist;
    comp_resource_item_list_t* res_list;
    uint32_t size = 0;

	list_for_item(clist, &comp_resource_info.items.list) {
        res_list = container_of(clist, comp_resource_item_list_t, list);
        if(res_list->res.res_type == type)
        {
            return res_list->res.res_size;
        }
	}

    if(type == COMP_RES_GCL_IPC_OCR_CUTLINE){
        size = CONFIG_CUTLINE_RESOURCE_LENGTH;
    } 
    else if(type == COMP_RES_GCL_IPC_OCR_MODEL){
#if (CONFIG_OCR_RESOURCE_IN_NOR_FLASH)
        size = CONFIG_OCR_RESOURCE_LENGTH;
#else
        ASSERT(0,"Invalid OCR model resource");
#endif
    }
    else if(type == COMP_RES_GCL_IPC_TTS_FRONT){
        size = CONFIG_RES_XTTS_FRONT_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_TTS_REAR){

#if (CONFIG_XTTS_RESOURCE_IN_NOR_FLASH)
	    size = CONFIG_RES_XTTS_FRONT_LENGTH;
#else
        ASSERT(0,"Invalid XTTS rear resource");
#endif

    }
    else if(type == COMP_RES_GCL_IPC_TTS_ROLE){
        size = CONFIG_RES_XTTS_ROLE_LENGTH;
    }      
    else if(type == COMP_RES_GCL_IPC_CSP_ENCODER){
        size = CONFIG_RES_CSP_ENCODER_LENGTH;
    }      
    else if(type == COMP_RES_GCL_IPC_CSP_CTC_ENCODER){
        size = CONFIG_RES_CSP_CTC_ENCODER_LENGTH;
    }    
    else if(type == COMP_RES_GCL_IPC_CSP_DECODER){
        size = CONFIG_RES_CSP_DECODER_LENGTH;
    }    
    else if(type == COMP_RES_GCL_IPC_WSP_ENCODER){
        size = CONFIG_RES_WSP_ENCODER_LENGTH;
    }      
    else if(type == COMP_RES_GCL_IPC_WSP_DECODER){
        size = CONFIG_RES_WSP_DECODER_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_TRANSLATION_DICT){
        size = CONFIG_RES_TRANSLATION_DICT_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_TRANSLATION_ENCODER){
        size = CONFIG_RES_TRANSLATION_ENCODER_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_TRANSLATION_DB){
        size = CONFIG_RES_TRANSLATION_DB_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_SPD_BODY_DETECT){
        size = CONFIG_RES_SPD_BODY_DETECT_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_SPD_KEY_POINTS){
        size = CONFIG_RES_SPD_KEY_POINTS_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_SPD_SIT_POSE){
        size = CONFIG_RES_SPD_SIT_POSE_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_CSPS_AUDIO_ENCODER){
        size = CONFIG_RES_CSPS_AUDIO_ENCODER_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_CSPS_TEXT_ENCODER){
        size = CONFIG_RES_CSPS_TEXT_ENCODER_LENGTH;
    }
    else if(type == COMP_RES_GCL_IPC_CSPS_TEXT_AUDIO_DECODER){
        size = CONFIG_RES_CSPS_TEXT_AUDIO_DECODER_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_AI_WRAP_CONFIG) {
        size = CONFIG_RES_AIWRAP_CONFIG_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_CAE_MLP) {
        size = CONFIG_RES_CAE_MLP_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_ESR_MLP) {
        size = CONFIG_RES_ESR_MLP_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_ESR_MAIN) {
        size = CONFIG_RES_ESR_MAIN_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_WAKEUP_ESR_CMDS) {
        size = CONFIG_RES_ESR_CMDS_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_DETECT) {
        size = CONFIG_RES_FD_FACE_DETECT_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_ALIGN) {
        size = CONFIG_RES_FD_FACE_ALIGN_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_VERIFY) {
        size = CONFIG_RES_FD_FACE_VERIFY_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_FD_ANTI_SPOOFING) {
        size = CONFIG_RES_FD_ANTI_SPOOFING_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_FD_FACE_DEPTH) {
        size = CONFIG_RES_FD_FACE_DEPTH_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_FD_ANTI_BILINEAR) {
        size = CONFIG_RES_FD_ANTI_BILINEAR_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_THINKER_MODEL) {
        size = CONFIG_RES_THINKER_MODEL_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_HSD_HEAD_SHOULDER) {
        size = CONFIG_RES_HSD_HEAD_SHOULDER_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_HSD_GESTURE_RECOGNITION) {
        size = CONFIG_RES_HSD_GESTURE_RECOGNITION_LENGTH;
    }
    else if (type == COMP_RES_GCL_IPC_HSD_HEAD_TRACK) {
        size = CONFIG_RES_HSD_HEAD_TRACK_LENGTH;
    }
    else{
        CLOGE("Unknown resource type(%d))",type);
    }

    CLOGW("Unable to get resource(%d) size, using default value(%d)",type,size);
    return size;
}

uint32_t comp_res_get_ocr_cutline_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_OCR_CUTLINE);
}
uint32_t comp_res_get_ocr_cutline_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_OCR_CUTLINE);
}

uint32_t comp_res_get_ocr_model_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_OCR_MODEL);
}
uint32_t comp_res_get_ocr_model_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_OCR_MODEL);
}

uint32_t comp_res_get_tts_front_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_TTS_FRONT);
}
uint32_t comp_res_get_tts_front_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_TTS_FRONT);
}

uint32_t comp_res_get_tts_rear_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_TTS_REAR);
}
uint32_t comp_res_get_tts_rear_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_TTS_REAR);

}

uint32_t comp_res_get_tts_role_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_TTS_ROLE);
}
uint32_t comp_res_get_tts_role_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_TTS_ROLE);
}

uint32_t comp_res_get_translation_dict_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_TRANSLATION_DICT);
}
uint32_t comp_res_get_translation_dict_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_TRANSLATION_DICT);
}

uint32_t comp_res_get_translation_encoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_TRANSLATION_ENCODER);
}
uint32_t comp_res_get_translation_encoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_TRANSLATION_ENCODER);
}

uint32_t comp_res_get_translation_db_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_TRANSLATION_DB);
}
uint32_t comp_res_get_translation_db_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_TRANSLATION_DB);
}

uint32_t comp_res_get_csp_encoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_CSP_ENCODER);
}
uint32_t comp_res_get_csp_encoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_CSP_ENCODER);
}

uint32_t comp_res_get_csp_ctc_encoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_CSP_CTC_ENCODER);
}
uint32_t comp_res_get_csp_ctc_encoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_CSP_CTC_ENCODER);
}

uint32_t comp_res_get_csp_decoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_CSP_DECODER);
}
uint32_t comp_res_get_csp_decoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_CSP_DECODER);
}   

uint32_t comp_res_get_wsp_encoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_WSP_ENCODER);
}
uint32_t comp_res_get_wsp_encoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_WSP_ENCODER);
}

uint32_t comp_res_get_wsp_decoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_WSP_DECODER);
}
uint32_t comp_res_get_wsp_decoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_WSP_DECODER);
}

uint32_t comp_res_get_spd_body_detect_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_SPD_BODY_DETECT);
}
uint32_t comp_res_get_spd_body_detect_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_SPD_BODY_DETECT);
}

uint32_t comp_res_get_spd_key_points_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_SPD_KEY_POINTS);
}
uint32_t comp_res_get_spd_key_points_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_SPD_KEY_POINTS);
}

uint32_t comp_res_get_spd_sit_pos_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_SPD_SIT_POSE);
}
uint32_t comp_res_get_spd_sit_pos_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_SPD_SIT_POSE);
}


uint32_t comp_res_get_csps_audio_encoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_CSPS_AUDIO_ENCODER);
}
uint32_t comp_res_get_csps_audio_encoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_CSPS_AUDIO_ENCODER);
}

uint32_t comp_res_get_csps_text_encoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_CSPS_TEXT_ENCODER);
}

uint32_t comp_res_get_csps_text_encoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_CSPS_TEXT_ENCODER);
}

uint32_t comp_res_get_csps_text_audio_decoder_addr(void){
    return comp_res_get_addr(COMP_RES_GCL_IPC_CSPS_TEXT_AUDIO_DECODER);
}

uint32_t comp_res_get_csps_text_audio_decoder_size(void){
    return comp_res_get_size(COMP_RES_GCL_IPC_CSPS_TEXT_AUDIO_DECODER);
}

uint32_t comp_res_get_wakeup_ai_wrap_config_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_WAKEUP_AI_WRAP_CONFIG);
}

uint32_t comp_res_get_wakeup_ai_wrap_config_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_WAKEUP_AI_WRAP_CONFIG);
}

uint32_t comp_res_get_wakeup_cae_mlp_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_WAKEUP_CAE_MLP);
}

uint32_t comp_res_get_wakeup_cae_mlp_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_WAKEUP_CAE_MLP);
}

uint32_t comp_res_get_wakeup_esr_mlp_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_WAKEUP_ESR_MLP);
}

uint32_t comp_res_get_wakeup_esr_mlp_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_WAKEUP_ESR_MLP);
}

uint32_t comp_res_get_wakeup_esr_main_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_WAKEUP_ESR_MAIN);
}

uint32_t comp_res_get_wakeup_esr_main_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_WAKEUP_ESR_MAIN);
}

uint32_t comp_res_get_wakeup_esr_cmds_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_WAKEUP_ESR_CMDS);
}

uint32_t comp_res_get_wakeup_esr_cmds_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_WAKEUP_ESR_CMDS);
}

uint32_t comp_res_get_fd_face_detect_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_FD_FACE_DETECT);
}

uint32_t comp_res_get_fd_face_detect_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_FD_FACE_DETECT);
}

uint32_t comp_res_get_fd_face_align_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_FD_FACE_ALIGN);
}

uint32_t comp_res_get_fd_face_align_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_FD_FACE_ALIGN);
}

uint32_t comp_res_get_fd_face_verify_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_FD_FACE_VERIFY);
}

uint32_t comp_res_get_fd_face_verify_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_FD_FACE_VERIFY);
}

uint32_t comp_res_get_fd_anti_spoofing_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_FD_ANTI_SPOOFING);
}

uint32_t comp_res_get_fd_anti_spoofing_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_FD_ANTI_SPOOFING);
}

uint32_t comp_res_get_fd_face_depth_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_FD_FACE_DEPTH);
}

uint32_t comp_res_get_fd_face_depth_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_FD_FACE_DEPTH);
}

uint32_t comp_res_get_fd_anti_bilinear_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_FD_ANTI_BILINEAR);
}

uint32_t comp_res_get_fd_anti_bilinear_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_FD_ANTI_BILINEAR);
}

uint32_t comp_res_get_thinker_model_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_THINKER_MODEL);
}

uint32_t comp_res_get_thinker_model_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_THINKER_MODEL);
}

uint32_t comp_res_get_hsd_head_shoulder_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_HSD_HEAD_SHOULDER);
}

uint32_t comp_res_get_hsd_head_shoulder_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_HSD_HEAD_SHOULDER);
}

uint32_t comp_res_get_hsd_gesture_recognition_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_HSD_GESTURE_RECOGNITION);
}

uint32_t comp_res_get_hsd_gesture_recognition_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_HSD_GESTURE_RECOGNITION);
}

uint32_t comp_res_get_hsd_head_track_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_HSD_HEAD_TRACK);
}

uint32_t comp_res_get_hsd_head_track_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_HSD_HEAD_TRACK);
}

uint32_t comp_res_get_qrcode_detect_addr(void) {
    return comp_res_get_addr(COMP_RES_GCL_IPC_QRCODE_DETECT);
}

uint32_t comp_res_get_qrcode_detect_size(void) {
    return comp_res_get_size(COMP_RES_GCL_IPC_QRCODE_DETECT);
}
