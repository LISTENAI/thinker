#ifndef __LOAD_RESOURCE_H__
#define __LOAD_RESOURCE_H__

#include <stdint.h>

#define  COMP_RES_ITEM_MAX_NUMBER (4)
#define COMP_RES_FLASH_ADDR(offset)  (0x68000000 + offset)

typedef enum{
	
	COMP_RES_NO_COPY    = 0,
	COMP_RES_COPY_TO_PSRAM = 1,
	COMP_RES_COPY_TO_RAM  = 2,

}comp_res_attr_t;

typedef struct {
	
	uint32_t type;
	comp_res_attr_t attr;
	uint32_t addr;
	uint32_t size;

}comp_res_item_t;

typedef struct {
	
	uint32_t number;
	comp_res_item_t item[COMP_RES_ITEM_MAX_NUMBER];

}comp_res_info_t;

extern int comp_resource_init(void);
extern int comp_resource_control(void* ipc_data);
extern int comp_resource_wait_for_update(void);

extern uint32_t comp_res_get_ocr_cutline_addr(void);
extern uint32_t comp_res_get_ocr_cutline_size(void);
extern uint32_t comp_res_get_ocr_model_addr(void);
extern uint32_t comp_res_get_ocr_model_size(void);
extern uint32_t comp_res_get_tts_front_addr(void);
extern uint32_t comp_res_get_tts_front_size(void);
extern uint32_t comp_res_get_tts_rear_addr(void);
extern uint32_t comp_res_get_tts_rear_size(void);
extern uint32_t comp_res_get_tts_role_addr(void);
extern uint32_t comp_res_get_tts_role_size(void);
extern uint32_t comp_res_get_translation_dict_addr(void);
extern uint32_t comp_res_get_translation_dict_size(void);
extern uint32_t comp_res_get_translation_encoder_addr(void);
extern uint32_t comp_res_get_translation_encoder_size(void);
extern uint32_t comp_res_get_translation_db_addr(void);
extern uint32_t comp_res_get_translation_db_size(void);
extern uint32_t comp_res_get_csp_encoder_addr(void);
extern uint32_t comp_res_get_csp_encoder_size(void);
extern uint32_t comp_res_get_csp_ctc_encoder_addr(void);
extern uint32_t comp_res_get_csp_ctc_encoder_size(void);
extern uint32_t comp_res_get_csp_decoder_addr(void);
extern uint32_t comp_res_get_csp_decoder_size(void); 
extern uint32_t comp_res_get_wsp_encoder_addr(void);
extern uint32_t comp_res_get_wsp_encoder_size(void);
extern uint32_t comp_res_get_wsp_decoder_addr(void);
extern uint32_t comp_res_get_wsp_decoder_size(void);
extern uint32_t comp_res_get_spd_body_detect_addr(void);
extern uint32_t comp_res_get_spd_body_detect_size(void);
extern uint32_t comp_res_get_spd_key_points_addr(void);
extern uint32_t comp_res_get_spd_key_points_size(void);
extern uint32_t comp_res_get_spd_sit_pos_addr(void);
extern uint32_t comp_res_get_spd_sit_pos_size(void);
extern uint32_t comp_res_get_csps_audio_encoder_addr(void);
extern uint32_t comp_res_get_csps_audio_encoder_size(void);
extern uint32_t comp_res_get_csps_text_encoder_addr(void);
extern uint32_t comp_res_get_csps_text_encoder_size(void);
extern uint32_t comp_res_get_csps_text_audio_decoder_addr(void);
extern uint32_t comp_res_get_csps_text_audio_decoder_size(void);
extern uint32_t comp_res_get_wakeup_ai_wrap_config_addr(void);
extern uint32_t comp_res_get_wakeup_ai_wrap_config_size(void);
extern uint32_t comp_res_get_wakeup_cae_mlp_addr(void);
extern uint32_t comp_res_get_wakeup_cae_mlp_size(void);
extern uint32_t comp_res_get_wakeup_esr_mlp_addr(void);
extern uint32_t comp_res_get_wakeup_esr_mlp_size(void);
extern uint32_t comp_res_get_wakeup_esr_main_addr(void);
extern uint32_t comp_res_get_wakeup_esr_main_size(void);
extern uint32_t comp_res_get_wakeup_esr_cmds_addr(void);
extern uint32_t comp_res_get_wakeup_esr_cmds_size(void);
extern uint32_t comp_res_get_fd_face_detect_addr(void);
extern uint32_t comp_res_get_fd_face_detect_size(void);
extern uint32_t comp_res_get_fd_face_align_addr(void);
extern uint32_t comp_res_get_fd_face_align_size(void);
extern uint32_t comp_res_get_fd_face_verify_addr(void);
extern uint32_t comp_res_get_fd_face_verify_size(void);
extern uint32_t comp_res_get_fd_anti_spoofing_addr(void);
extern uint32_t comp_res_get_fd_anti_spoofing_size(void);
extern uint32_t comp_res_get_fd_face_depth_addr(void);
extern uint32_t comp_res_get_fd_face_depth_size(void);
extern uint32_t comp_res_get_fd_anti_bilinear_addr(void);
extern uint32_t comp_res_get_fd_anti_bilinear_size(void);
extern uint32_t comp_res_get_thinker_model_addr(void);
extern uint32_t comp_res_get_thinker_model_size(void);
extern uint32_t comp_res_get_hsd_head_shoulder_addr(void);
extern uint32_t comp_res_get_hsd_head_shoulder_size(void);
extern uint32_t comp_res_get_hsd_gesture_recognition_addr(void);
extern uint32_t comp_res_get_hsd_gesture_recognition_size(void);
extern uint32_t comp_res_get_hsd_head_track_addr(void);
extern uint32_t comp_res_get_hsd_head_track_size(void);

#endif
