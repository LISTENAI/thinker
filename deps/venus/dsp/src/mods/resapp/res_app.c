#include <stdbool.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "res_app.h"
#include "crc32.h"
#include "venus_log.h"
#include "autoconf.h"
#include "comp_res.h"

#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)

static res_hdr_t private_res = { .sum.item_cnt = MAX_ITEM_CNT };

static res_hdr_t *res = &private_res;
static bool method_sum = true;

void res_init(void)
{
	private_res.sum.item_cnt = MAX_ITEM_CNT;

	private_res.sum.item[e_resid_tranlation_dict].item_addr = CONFIG_RES_TRANSLATION_DICT_ADDR;
	private_res.sum.item[e_resid_tranlation_dict].item_len = CONFIG_RES_TRANSLATION_DICT_LENGTH;
	private_res.sum.item[e_resid_tranlation_dict].item_id = e_resid_tranlation_dict;

	private_res.sum.item[e_resid_tranlation_encoder].item_addr = CONFIG_RES_TRANSLATION_ENCODER_ADDR;
	private_res.sum.item[e_resid_tranlation_encoder].item_len = CONFIG_RES_TRANSLATION_ENCODER_LENGTH;
	private_res.sum.item[e_resid_tranlation_encoder].item_id = e_resid_tranlation_encoder;

	private_res.sum.item[e_resid_tranlation_db].item_addr = CONFIG_RES_TRANSLATION_DB_ADDR;
	private_res.sum.item[e_resid_tranlation_db].item_len = CONFIG_RES_TRANSLATION_DB_LENGTH;
	private_res.sum.item[e_resid_tranlation_db].item_id = e_resid_tranlation_db;

	private_res.sum.item[e_resid_xtts_cncn_fornt].item_addr = CONFIG_RES_XTTS_FRONT_ADDR;
	private_res.sum.item[e_resid_xtts_cncn_fornt].item_len = CONFIG_RES_XTTS_FRONT_LENGTH;
	private_res.sum.item[e_resid_xtts_cncn_fornt].item_id = e_resid_xtts_cncn_fornt;

	private_res.sum.item[e_resid_xtts_role_irf].item_addr = CONFIG_RES_XTTS_ROLE_ADDR;
	private_res.sum.item[e_resid_xtts_role_irf].item_len = CONFIG_RES_XTTS_ROLE_LENGTH;
	private_res.sum.item[e_resid_xtts_role_irf].item_id = e_resid_xtts_role_irf;
	
#if (CONFIG_XTTS_RESOURCE_IN_NOR_FLASH)
	private_res.sum.item[e_resid_xtts_rear_dat].item_addr = CONFIG_RES_XTTS_REAR_ADDR;
	private_res.sum.item[e_resid_xtts_rear_dat].item_len = CONFIG_RES_XTTS_REAR_LENGTH;
	private_res.sum.item[e_resid_xtts_rear_dat].item_id = e_resid_xtts_rear_dat;
#endif
	private_res.sum.item[e_resid_cv_cutline].item_addr = CONFIG_CUTLINE_RESOURCE_ADDR;
	private_res.sum.item[e_resid_cv_cutline].item_len = CONFIG_CUTLINE_RESOURCE_LENGTH;
	private_res.sum.item[e_resid_cv_cutline].item_id = e_resid_cv_cutline;

#if (CONFIG_OCR_RESOURCE_IN_NOR_FLASH)
	private_res.sum.item[e_resid_cv_ocr].item_addr = CONFIG_OCR_RESOURCE_ADDR;
	private_res.sum.item[e_resid_cv_ocr].item_len = CONFIG_OCR_RESOURCE_LENGTH;
	private_res.sum.item[e_resid_cv_ocr].item_id = e_resid_cv_ocr;
#endif

	private_res.sum.item[e_resid_spd_body_detect].item_addr = CONFIG_RES_SPD_BODY_DETECT_ADDR;
	private_res.sum.item[e_resid_spd_body_detect].item_len = CONFIG_RES_SPD_BODY_DETECT_LENGTH;
	private_res.sum.item[e_resid_spd_body_detect].item_id = e_resid_spd_body_detect;

	private_res.sum.item[e_resid_spd_key_points].item_addr = CONFIG_RES_SPD_KEY_POINTS_ADDR;
	private_res.sum.item[e_resid_spd_key_points].item_len = CONFIG_RES_SPD_KEY_POINTS_LENGTH;
	private_res.sum.item[e_resid_spd_key_points].item_id = e_resid_spd_key_points;

	private_res.sum.item[e_resid_spd_sit_pose].item_addr = CONFIG_RES_SPD_SIT_POSE_ADDR;
	private_res.sum.item[e_resid_spd_sit_pose].item_len = CONFIG_RES_SPD_SIT_POSE_LENGTH;
	private_res.sum.item[e_resid_spd_sit_pose].item_id = e_resid_spd_sit_pose;

	private_res.sum.item[e_resid_fd_face_detect].item_addr = CONFIG_RES_FD_FACE_DETECT_ADDR;
	private_res.sum.item[e_resid_fd_face_detect].item_len = CONFIG_RES_FD_FACE_DETECT_LENGTH;
	private_res.sum.item[e_resid_fd_face_detect].item_id = e_resid_fd_face_detect;

	private_res.sum.item[e_resid_fd_face_align].item_addr = CONFIG_RES_FD_FACE_ALIGN_ADDR;
	private_res.sum.item[e_resid_fd_face_align].item_len = CONFIG_RES_FD_FACE_ALIGN_LENGTH;
	private_res.sum.item[e_resid_fd_face_align].item_id = e_resid_fd_face_align;

	private_res.sum.item[e_resid_fd_face_verify].item_addr = CONFIG_RES_FD_FACE_VERIFY_ADDR;
	private_res.sum.item[e_resid_fd_face_verify].item_len = CONFIG_RES_FD_FACE_VERIFY_LENGTH;
	private_res.sum.item[e_resid_fd_face_verify].item_id = e_resid_fd_face_verify;

	private_res.sum.item[e_resid_fd_anti_spoofing].item_addr = CONFIG_RES_FD_ANTI_SPOOFING_ADDR;
	private_res.sum.item[e_resid_fd_anti_spoofing].item_len = CONFIG_RES_FD_ANTI_SPOOFING_LENGTH;
	private_res.sum.item[e_resid_fd_anti_spoofing].item_id = e_resid_fd_anti_spoofing;

	private_res.sum.item[e_resid_fd_face_depth].item_addr = CONFIG_RES_FD_FACE_DEPTH_ADDR;
	private_res.sum.item[e_resid_fd_face_depth].item_len = CONFIG_RES_FD_FACE_DEPTH_LENGTH;
	private_res.sum.item[e_resid_fd_face_depth].item_id = e_resid_fd_face_depth;

	private_res.sum.item[e_resid_fd_anti_bilinear].item_addr = CONFIG_RES_FD_ANTI_BILINEAR_ADDR;
	private_res.sum.item[e_resid_fd_anti_bilinear].item_len = CONFIG_RES_FD_ANTI_BILINEAR_LENGTH;
	private_res.sum.item[e_resid_fd_anti_bilinear].item_id = e_resid_fd_anti_bilinear;

	private_res.sum.item[e_resid_thinker_model].item_addr = CONFIG_RES_THINKER_MODEL_ADDR;
	private_res.sum.item[e_resid_thinker_model].item_len = CONFIG_RES_THINKER_MODEL_LENGTH;
	private_res.sum.item[e_resid_thinker_model].item_id = e_resid_thinker_model;

	private_res.sum.item[e_resid_hsd_head_shoulder].item_addr = CONFIG_RES_HSD_HEAD_SHOULDER_ADDR;
	private_res.sum.item[e_resid_hsd_head_shoulder].item_len = CONFIG_RES_HSD_HEAD_SHOULDER_LENGTH;
	private_res.sum.item[e_resid_hsd_head_shoulder].item_id = e_resid_hsd_head_shoulder;

	private_res.sum.item[e_resid_hsd_gesture_recognition].item_addr = CONFIG_RES_HSD_GESTURE_RECOGNITION_ADDR;
	private_res.sum.item[e_resid_hsd_gesture_recognition].item_len = CONFIG_RES_HSD_GESTURE_RECOGNITION_LENGTH;
	private_res.sum.item[e_resid_hsd_gesture_recognition].item_id = e_resid_hsd_gesture_recognition;

	private_res.sum.item[e_resid_hsd_head_track].item_addr = CONFIG_RES_HSD_HEAD_TRACK_ADDR;
	private_res.sum.item[e_resid_hsd_head_track].item_len = CONFIG_RES_HSD_HEAD_TRACK_LENGTH;
	private_res.sum.item[e_resid_hsd_head_track].item_id = e_resid_hsd_head_track;
}


void res_update(void)
{
	private_res.sum.item_cnt = MAX_ITEM_CNT;

	private_res.sum.item[e_resid_tranlation_dict].item_addr = comp_res_get_translation_dict_addr();
	private_res.sum.item[e_resid_tranlation_dict].item_len = comp_res_get_translation_dict_size();
	private_res.sum.item[e_resid_tranlation_dict].item_id = e_resid_tranlation_dict;

	private_res.sum.item[e_resid_tranlation_encoder].item_addr = comp_res_get_translation_encoder_addr();
	private_res.sum.item[e_resid_tranlation_encoder].item_len = comp_res_get_translation_encoder_size();
	private_res.sum.item[e_resid_tranlation_encoder].item_id = e_resid_tranlation_encoder;

	private_res.sum.item[e_resid_tranlation_db].item_addr = comp_res_get_translation_db_addr();
	private_res.sum.item[e_resid_tranlation_db].item_len = comp_res_get_translation_db_size();
	private_res.sum.item[e_resid_tranlation_db].item_id = e_resid_tranlation_db;

	private_res.sum.item[e_resid_xtts_cncn_fornt].item_addr = comp_res_get_tts_front_addr();
	private_res.sum.item[e_resid_xtts_cncn_fornt].item_len = comp_res_get_tts_front_size();
	private_res.sum.item[e_resid_xtts_cncn_fornt].item_id = e_resid_xtts_cncn_fornt;

	private_res.sum.item[e_resid_xtts_role_irf].item_addr = comp_res_get_tts_role_addr();
	private_res.sum.item[e_resid_xtts_role_irf].item_len = comp_res_get_tts_role_size();
	private_res.sum.item[e_resid_xtts_role_irf].item_id = e_resid_xtts_role_irf;
	
#if (CONFIG_XTTS_RESOURCE_IN_NOR_FLASH)
	private_res.sum.item[e_resid_xtts_rear_dat].item_addr = comp_res_get_tts_rear_addr();
	private_res.sum.item[e_resid_xtts_rear_dat].item_len = comp_res_get_tts_rear_size();
	private_res.sum.item[e_resid_xtts_rear_dat].item_id = e_resid_xtts_rear_dat;
#endif
	private_res.sum.item[e_resid_cv_cutline].item_addr = comp_res_get_ocr_cutline_addr();
	private_res.sum.item[e_resid_cv_cutline].item_len = comp_res_get_ocr_cutline_size();
	private_res.sum.item[e_resid_cv_cutline].item_id = e_resid_cv_cutline;

#if (CONFIG_OCR_RESOURCE_IN_NOR_FLASH)
	private_res.sum.item[e_resid_cv_ocr].item_addr = comp_res_get_ocr_model_addr();
	private_res.sum.item[e_resid_cv_ocr].item_len = comp_res_get_ocr_model_size();
	private_res.sum.item[e_resid_cv_ocr].item_id = e_resid_cv_ocr;
#endif

	private_res.sum.item[e_resid_spd_body_detect].item_addr = comp_res_get_spd_body_detect_addr();
	private_res.sum.item[e_resid_spd_body_detect].item_len = comp_res_get_spd_body_detect_size();
	private_res.sum.item[e_resid_spd_body_detect].item_id = e_resid_spd_body_detect;

	private_res.sum.item[e_resid_spd_key_points].item_addr = comp_res_get_spd_key_points_addr();
	private_res.sum.item[e_resid_spd_key_points].item_len = comp_res_get_spd_key_points_size();
	private_res.sum.item[e_resid_spd_key_points].item_id = e_resid_spd_key_points;

	private_res.sum.item[e_resid_spd_sit_pose].item_addr = comp_res_get_spd_sit_pos_addr();
	private_res.sum.item[e_resid_spd_sit_pose].item_len = comp_res_get_spd_sit_pos_size();
	private_res.sum.item[e_resid_spd_sit_pose].item_id = e_resid_spd_sit_pose;

	private_res.sum.item[e_resid_fd_face_detect].item_addr = comp_res_get_fd_face_detect_addr();
	private_res.sum.item[e_resid_fd_face_detect].item_len = comp_res_get_fd_face_detect_size();
	private_res.sum.item[e_resid_fd_face_detect].item_id = e_resid_fd_face_detect;

	private_res.sum.item[e_resid_fd_face_align].item_addr = comp_res_get_fd_face_align_addr();
	private_res.sum.item[e_resid_fd_face_align].item_len = comp_res_get_fd_face_align_size();
	private_res.sum.item[e_resid_fd_face_align].item_id = e_resid_fd_face_align;

	private_res.sum.item[e_resid_fd_face_verify].item_addr = comp_res_get_fd_face_verify_addr();
	private_res.sum.item[e_resid_fd_face_verify].item_len = comp_res_get_fd_face_verify_size();
	private_res.sum.item[e_resid_fd_face_verify].item_id = e_resid_fd_face_verify;

	private_res.sum.item[e_resid_fd_anti_spoofing].item_addr = comp_res_get_fd_anti_spoofing_addr();
	private_res.sum.item[e_resid_fd_anti_spoofing].item_len = comp_res_get_fd_anti_spoofing_size();
	private_res.sum.item[e_resid_fd_anti_spoofing].item_id = e_resid_fd_anti_spoofing;

	private_res.sum.item[e_resid_fd_face_depth].item_addr = comp_res_get_fd_face_depth_addr();
	private_res.sum.item[e_resid_fd_face_depth].item_len = comp_res_get_fd_face_depth_size();
	private_res.sum.item[e_resid_fd_face_depth].item_id = e_resid_fd_face_depth;

	private_res.sum.item[e_resid_fd_anti_bilinear].item_addr = comp_res_get_fd_anti_bilinear_addr();
	private_res.sum.item[e_resid_fd_anti_bilinear].item_len = comp_res_get_fd_anti_bilinear_size();
	private_res.sum.item[e_resid_fd_anti_bilinear].item_id = e_resid_fd_anti_bilinear;

	private_res.sum.item[e_resid_thinker_model].item_addr = comp_res_get_thinker_model_addr();
	private_res.sum.item[e_resid_thinker_model].item_len = comp_res_get_thinker_model_size();
	private_res.sum.item[e_resid_thinker_model].item_id = e_resid_thinker_model;

	private_res.sum.item[e_resid_hsd_head_shoulder].item_addr = comp_res_get_hsd_head_shoulder_addr();
	private_res.sum.item[e_resid_hsd_head_shoulder].item_len = comp_res_get_hsd_head_shoulder_size();
	private_res.sum.item[e_resid_hsd_head_shoulder].item_id = e_resid_hsd_head_shoulder;

	private_res.sum.item[e_resid_hsd_gesture_recognition].item_addr = comp_res_get_hsd_gesture_recognition_addr();
	private_res.sum.item[e_resid_hsd_gesture_recognition].item_len = comp_res_get_hsd_gesture_recognition_size();
	private_res.sum.item[e_resid_hsd_gesture_recognition].item_id = e_resid_hsd_gesture_recognition;

	private_res.sum.item[e_resid_hsd_head_track].item_addr = comp_res_get_hsd_head_track_addr();
	private_res.sum.item[e_resid_hsd_head_track].item_len = comp_res_get_hsd_head_track_size();
	private_res.sum.item[e_resid_hsd_head_track].item_id = e_resid_hsd_head_track;
}
bool res_save_item_info(res_id_e res_id, item_desc_t *item_info)
{
	if (item_info == NULL)
		return false;

	if (res_id >= MAX_ITEM_CNT)
		return false;

	if (item_info->item_len == 0)
		return false;

	private_res.sum.item[res_id].item_addr = item_info->item_addr;
	private_res.sum.item[res_id].item_id = item_info->item_id;
	private_res.sum.item[res_id].item_len = item_info->item_len;
	private_res.sum.item[res_id].item_chk = item_info->item_chk;
	
	return true;
}

bool res_load_fw(uint32_t *addr, uint32_t *size)
{
	if (addr) *addr = res->crc.fwaddr;
	if (size) *size = res->crc.fwsize;
	return true;
}

void *res_item_by_id(uint32_t resid)
{
	item_desc_t *item = NULL;
	if (!method_sum) {
		ASSERT(resid < res->crc.item_cnt, "id(%d)", resid);
		item = &res->crc.item[resid];
	} else {
		ASSERT(resid < res->sum.item_cnt, "id(%d)", resid);
		item = &res->sum.item[resid];
	}
	if (item->item_len == 0) {
		CLOGE("item(%d) len error[%#x]", resid, item->item_len);
		return NULL;
	}
	return item;
}


bool res_remove_item_by_id(uint32_t resid)
{
	item_desc_t *item = NULL;
	if (resid >= res->sum.item_cnt) {
		return false;
	}

	item = &res->sum.item[resid];
	if (item->item_len == 0)
	{
		//item was not exist.
		return false;
	}
	item->item_len = 0;
	item->item_addr = 0;
	item->item_chk = 0;
	item->item_id = 0;

	return true;
}