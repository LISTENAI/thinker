#pragma once

#define MAX_RES_NUMS (10)
#define MAX_RES_TYPE (10)

#define MAX_FEATURE_DIMS  (384)

typedef void *SPD_INST;

typedef enum
{
	PARAM_SPD_NONE					    = 0,
	//HEAD SHOULDER
	PARAM_BODY_DETECT_BEGIN	            = 1000,
	PARAM_BODY_DETECT_THRES	            = 1001,
	PARAM_BODY_DETECT_LOSS_CNT          = 1002,
	PARAM_BODY_DETECT_IOU		        = 1003,
	PARAM_BODY_DETECT_PIXESIZE          = 1004,
	PARAM_BODY_DETECT_PROTHRES          = 1005,
	PARAM_BODY_DETECT_NMSTHRS           = 1006,
	PARAM_BODY_DETECT_MODEL             = 1007,
	PARAM_BODY_DETECT_IOA		        = 1008,
	PARAM_BODY_DETECT_IOB		        = 1009,
	PARAM_BODY_DETECT_CIOU		        = 1010,
	PARAM_BODY_DETECT_TIMEOUT	        = 1011,
	PARAM_BODY_DETECT_END,
	//SIT POSTURE
	PARAM_SIT_POSTURE_BEGIN						 = 2000,
	PARAM_SIT_POSTURE_BODY_LAYTABLE_THRES		 = 2001,
	PARAM_SIT_POSTURE_BODY_TITLED_THRES			 = 2002,
	PARAM_SIT_POSTURE_HOLD_LEFT_HANDS_THRES		 = 2003,
	PARAM_SIT_POSTURE_HOLD_RIGHT_HANDS_THRES	 = 2004,
	PARAM_SIT_POSTURE_HOLD_BOTH_HANDS_THRES		 = 2005,
	PARAM_SIT_POSTURE_LEFT_HANDS_LAYTABLE_THRES  = 2006,
	PARAM_SIT_POSTURE_RIGHT_HANDS_LAYTABLE_THRES = 2007,
	PARAM_SIT_POSTURE_BOTH_HANDS_DROP_THRES		 = 2008,
	PARAM_SIT_POSTURE_WRIST_LAYTABLE_THRES		 = 2009,
	PARAM_SIT_POSTURE_NORMAL_THRES				 = 2010,
	PARAM_SIT_POSTURE_HOLD_HANDS_THRES			 = 2011,
	PARAM_SIT_POSTURE_BOW_THRES					 = 2012,
	PARAM_SIT_POSTURE_END,
	//KEY POINTS
	PARAM_KEYPOINTS_BEGIN						= 3000,
	PARAM_KEYPOINTS_THRES						= 3001,
	PARAM_KEYPOINTS_END,
	//common params
	PARAM_COMMON_BEGIN							= 5000,
	PARAM_COMMON_WMIN_SCALE						= 5001,
	PARAM_COMMON_WMAX_SCALE						= 5002,
	PARAM_COMMON_HMIN_SCALE						= 5003,
	PARAM_COMMON_HMAX_SCALE						= 5004,

	PARAM_COMMON_END,
}SPD_PARAM;

typedef enum
{
	SPD_KEYPOINTS_MODEL						= 0,
	SPD_IMAGCLASS_MODEL						= 1,
	SPD_FUSESALL_MODEL						= 2,
}SPD_MODEL;

typedef enum
{
	PIX_FMT_GRAY8 = 1,
	PIX_FMT_BGR888 = 3,
	PIX_FMT_BGRA8888 = 4
}pixel_format;

typedef enum
{
	SPD_ALIGN_5P                       = 5,
	SPD_ALIGN_7P                       = 7,
	SPD_ALIGN_21P                      = 21,
	SPD_ALIGN_68P					   = 68,
}ifr_align_type;

typedef enum
{
	RES_BODY_DETECT					    = 1,
	RES_KEY_POINTS						= 2,
	RES_SIT_POS                         = 3,
	RES_COUNT
}eSpdResType;

typedef enum
{
	SPD_BODY_LAYTABLE					= 0,
	SPD_BODY_TITLED						= 1,
	SPD_HOLD_LEFT_HANDS					= 2,
	SPD_HOLD_RIGHT_HANDS				= 3,
	SPD_HOLD_BOTH_HANDS					= 4,
	SPD_LEFT_HANDS_LAYTABLE				= 5,
	SPD_RIGHT_HANDS_LAYTABLE			= 6,
	SPD_BOTH_HANDS_DROP					= 7,
	SPD_WRIST_LAYTABLE					= 8,
	SPD_NORMAL							= 9,
	SPD_HOLD_HANDS						= 10,
	SPD_BOW								= 11,
	SPD_INNORMAL_NOT_SURE				= 12,
	SPD_COUNT,
}SPD_STAT;


typedef enum
{
	SPD_HAND_DROP        = 0,
	SPD_HAND_HOLD_FACE   = 1,
	SPD_HAND_NORMAL      = 2,
	SPD_HAND_COUNT,
}SPD_HAND_STAT;

typedef enum
{
	SPD_BODY_LAYONTABLE  = 0,
	SPD_BODY_TILTED      = 1,
	SPD_BODY_HUNCHBACK   = 2,
	SPD_BODY_NORMAL      = 3,
	SPD_BODY_LEAVE       = 4,
	SPD_BODY_COUNT,
}SPD_BODY_STAT;

typedef struct _SPD_INST_PARAM
{
	void *ram_addr;
	void *psram_addr;

	unsigned int ram_total;
	unsigned int ram_used;
	unsigned int psram_total;
	unsigned int psram_used;
}SPD_INST_PARAM, *P_SPD_INST_PARAM;

typedef enum
{
	SPD_KEYPOINTS_8P  = 8,
	SPD_KEYPOINTS_11P = 11,
	SPD_KEYPOINTS_17P = 17,
}spd_keypoints_type;

typedef struct
{
	float x;
	float y;
	float score;
}spd_keypoints;

typedef struct SpdRes
{
	eSpdResType res_buffer_type;
	char *res_buffer_addr;
	int  res_buffer_size;
}eSpdRes;

typedef struct SpdResMgr
{
	eSpdRes res_type_arr_[MAX_RES_TYPE];
}eSpdResMgr, *pSpdResMgr;

typedef struct
{
	int x;
	int y;
	int w;
	int h;
}cv_rect;

typedef struct
{
	cv_rect    rect;
	float       score;
	float		iou_score;
	int         detect_loss_cnt;
	int			id;
	int			loss_cnt_thres;
	int			update;
	spd_keypoints keypoints[17];
	spd_keypoints info[17];
	int         n_keypoints;
	int			keypoints_valid;
	SPD_STAT    spd_state;
	float       spd_state_scores[SPD_COUNT];
	SPD_HAND_STAT spd_hand_state;
	float       spd_hand_probs[SPD_HAND_COUNT];
	SPD_BODY_STAT spd_body_state;
	float       spd_body_probs[SPD_BODY_COUNT];
}body_detect;
