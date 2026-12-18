#ifndef __RESOURCE_MANAGER_APPLICATION_HEADER__
#define __RESOURCE_MANAGER_APPLICATION_HEADER__

#include <stdint.h>
#include <stdbool.h>

#define RES_HDR_TAG				(0x594C4649)	// IFLY
#define CRC32_DEFAULT_POLYNOM	(0x04C11DB7)	// CRC32_POLYNOM
#define RES_HDR_ADDR			(0x68000000)	// offset: 1MB
#define RES_BASE_PSRAM_ADDR			(0x60000000)	// offset: 1MB
#define MAX_ITEM_CNT			(30)
#define PROTOCOL_MAJOR_VERSION	(1)				// NEW PROTOCOL
#define PROTOCOL_MINOR_VERSION	(0)				// NEW PROTOCOL

typedef enum {
	e_resid_sys_info = 0,						// system information
	e_resid_algo_conf = 1,						// algorithm config json
	e_resid_cae_mlp = 2,						// mlp for cae
	e_resid_esr_mlp = 3,						// mlp for esr
	e_resid_esr_main = 4,						// main keyword for esr
	e_resid_esr_cmds = 5,						// cmds keyword for esr
	e_resid_cv_ocr = 6,
	e_resid_cv_cutline = 7,
	e_resid_xtts_role_irf = 8,
	e_resid_xtts_rear_dat = 9,
	e_resid_xtts_cncn_fornt = 10,
	e_resid_tranlation_dict = 11,
	e_resid_tranlation_encoder = 12,
	e_resid_tranlation_db = 13,
	e_resid_audio = 14,							// audio start position
	e_resid_spd_body_detect = 15,
	e_resid_spd_key_points = 16,
	e_resid_spd_sit_pose = 17,
	e_resid_fd_face_detect = 18,
	e_resid_fd_face_align = 19,
	e_resid_fd_face_verify = 20,
	e_resid_fd_anti_spoofing = 21,
	e_resid_fd_face_depth = 22,
	e_resid_fd_anti_bilinear = 23,
	e_resid_thinker_model = 24,
	e_resid_hsd_head_shoulder = 25,
	e_resid_hsd_gesture_recognition = 26,
	e_resid_hsd_head_track = 27,
} res_id_e;

typedef struct {
	uint32_t	item_id;
	uint32_t	item_addr;
	uint32_t	item_len;
	uint32_t	item_chk;
} item_desc_t;

// RESOUCE PROTOCOL VER1.x FORMAT:
//	|===============================================================|
//	|	00 01 02 03	|	04 05 06 07	|	08 09 0A 0B	|	0C 0D 0E 0F	|
//	|---------------------------------------------------------------|
//	|	RES_TAG		|	HDR_CRC32	|	PROT_VER	|	DATE_TIME	|
//	|	ITEM_CNT	|	FW_ADDR		|	FW_LEN		|	USER_ID		|
//	|	ITEM1.ID	|	ITEM1.ADDR	|	ITEM1.LEN	|	ITEM1.CHK	|
//	|	ITEM2.ID	|	ITEM2.ADDR	|	ITEM2.LEN	|	ITEM2.CHK	|
//	|	.........	|	.........	|	.........	|	.........	|
//	|	ITEMx.ID	|	ITEMx.ADDR	|	ITEMx.LEN	|	ITEMx.CHK	|
//	|...............................................................|
//	|......................... ITEMs DATA ..........................|
//	|...............................................................|
//	|===============================================================|

typedef struct {
	uint16_t	minor_ver;
	uint16_t	major_ver;
} prot_ver_t;

typedef struct {
	uint32_t	sec : 6;
	uint32_t	min : 6;
	uint32_t	hour : 5;
	uint32_t	day : 5;
	uint32_t	month : 4;
	uint32_t	year : 6;
} date_time_t;

typedef struct {
	prot_ver_t	prot_ver;
	date_time_t	date_time;
	uint32_t	item_cnt;
	uint32_t	fwaddr;
	uint32_t	fwsize;
	uint32_t	usrid;
	item_desc_t	item[MAX_ITEM_CNT];
} hdr_crc_t;

// RESOUCE PROTOCOL VER0.1 FORMAT:
//	|===============================================================|
//	|	00 01 02 03	|	04 05 06 07	|	08 09 0A 0B	|	0C 0D 0E 0F	|
//	|---------------------------------------------------------------|
//	|	RES_TAG		|	HDR_SUM		|	ITEM_CNT 	|	DATA_LEN	|
//	|	ITEM1.ID	|	ITEM1.ADDR	|	ITEM1.LEN	|	ITEM1.CHK	|
//	|	ITEM2.ID	|	ITEM2.ADDR	|	ITEM2.LEN	|	ITEM2.CHK	|
//	|	.........	|	.........	|	.........	|	.........	|
//	|	ITEMx.ID	|	ITEMx.ADDR	|	ITEMx.LEN	|	ITEMx.CHK	|
//	|...............................................................|
//	|......................... ITEMs DATA ..........................|
//	|...............................................................|
//	|===============================================================|
typedef struct {
	uint32_t		item_cnt;
	uint32_t		dat_len;
	item_desc_t		item[MAX_ITEM_CNT];
} hdr_sum_t;

typedef struct {
	uint32_t		res_tag;
	uint32_t		hdr_chk;
	union {
		hdr_crc_t	crc;
		hdr_sum_t	sum;
	};
} res_hdr_t;

#define RESADDR(desc, type) 	((type)(((item_desc_t *)desc)->item_addr + RES_HDR_ADDR))
#define PSRAMADDR(desc, type) 	((type)(((item_desc_t *)desc)->item_addr + RES_BASE_PSRAM_ADDR))
#define RESSIZE(desc)			(((item_desc_t *)desc)->item_len)

extern void res_init(void);
extern bool res_save_item_info(res_id_e res_id, item_desc_t *item_info);
extern bool res_load_fw(uint32_t *addr, uint32_t *size);
extern void *res_item_by_id(uint32_t res_id);
extern bool res_remove_item_by_id(uint32_t res_id);

#endif//__RESOURCE_MANAGER_APPLICATION_HEADER__
