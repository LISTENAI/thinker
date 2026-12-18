
/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COMP_RES_GCL_IPC_OCR_CUTLINE	     (0)
#define COMP_RES_GCL_IPC_OCR_MODEL	     (1)
#define COMP_RES_GCL_IPC_TTS_FRONT	     (10)
#define COMP_RES_GCL_IPC_TTS_REAR	     (11)
#define COMP_RES_GCL_IPC_TTS_ROLE	     (12)
#define COMP_RES_GCL_IPC_CSP_ENCODER	     (20)
#define COMP_RES_GCL_IPC_CSP_DECODER	     (21)
#define COMP_RES_GCL_IPC_CSP_CTC_ENCODER     (22)
#define COMP_RES_GCL_IPC_WSP_ENCODER	     (30)
#define COMP_RES_GCL_IPC_WSP_DECODER	     (31)
#define COMP_RES_GCL_IPC_TRANSLATION_DICT    (40)
#define COMP_RES_GCL_IPC_TRANSLATION_ENCODER (41)
#define COMP_RES_GCL_IPC_TRANSLATION_DB	     (42)
#define COMP_RES_GCL_IPC_SPD_BODY_DETECT		(50)
#define COMP_RES_GCL_IPC_SPD_KEY_POINTS			(51)
#define COMP_RES_GCL_IPC_SPD_SIT_POSE			(52)
#define COMP_RES_GCL_IPC_CSPS_AUDIO_ENCODER      (60)
#define COMP_RES_GCL_IPC_CSPS_TEXT_ENCODER    	 (61)
#define COMP_RES_GCL_IPC_CSPS_TEXT_AUDIO_DECODER (62)
#define COMP_RES_GCL_IPC_WAKEUP_CAE_MLP	       (70)
#define COMP_RES_GCL_IPC_WAKEUP_ESR_MLP	       (71)
#define COMP_RES_GCL_IPC_WAKEUP_ESR_MAIN       (72)
#define COMP_RES_GCL_IPC_WAKEUP_ESR_CMDS       (73)
#define COMP_RES_GCL_IPC_WAKEUP_AI_WRAP_CONFIG (74)
#define COMP_RES_GCL_IPC_FD_FACE_DETECT        (80)
#define COMP_RES_GCL_IPC_FD_FACE_ALIGN         (81)
#define COMP_RES_GCL_IPC_FD_FACE_VERIFY        (82)
#define COMP_RES_GCL_IPC_FD_ANTI_SPOOFING      (83)
#define COMP_RES_GCL_IPC_FD_FACE_DEPTH         (84)
#define COMP_RES_GCL_IPC_FD_ANTI_BILINEAR      (85)
#define COMP_RES_GCL_IPC_THINKER_MODEL         (90)
#define COMP_RES_GCL_IPC_HSD_HEAD_SHOULDER          (100)
#define COMP_RES_GCL_IPC_HSD_GESTURE_RECOGNITION    (101)
#define COMP_RES_GCL_IPC_HSD_HEAD_TRACK             (102)
#define COMP_RES_GCL_IPC_QRCODE_DETECT			(110)

typedef struct {
	int32_t res_type;
	uint32_t res_addr;
	uint32_t res_size;
} __attribute__((packed)) gcl_comp_res_mgr_item_ipc_t;

typedef struct {
	uint32_t number;
	gcl_comp_res_mgr_item_ipc_t item[];
} __attribute__((packed)) gcl_comp_res_mgr_ipc_t;

extern int gcl_comps_res_load(gcl_comp_res_mgr_ipc_t *res);

#ifdef __cplusplus
}
#endif
