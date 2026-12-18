#ifndef __CSK_APPLICATION_TASK_HEADER__
#define __CSK_APPLICATION_TASK_HEADER__

#include "appinc.h"
#include "algo_lib.h"
#include "task_stream.h"

#define DEF_OUT_CHANNEL_MAP			(0x5678123F)
#define I2S_OUT_CH_CNT				(8)

#define FETCH_INIT					(-1)

#define AI_CTRL_TYPE_INIT   		(0)
#define AI_CTRL_TYPE_DEINIT    		(1)
#define AI_GET_PARA_TYPE_VERN    	(0)
#define AI_GET_PARA_TYPE_DATA    	(1)
#define AI_GET_DATA_TYPE_MODE    	(0)
#define AI_GET_DATA_TYPE_CHL_MAP   	(1)
#define AI_GET_VERN_TYPE_ALL		(0)
#define AI_SET_PARA_TYPE_MODE    	(0)
#define AI_SET_PARA_TYPE_CHL_MAP   	(1)

#define ALGO_IVW_BLK_SAMPS			(160)
#define ALGO_IVW_BLK_CNT			(16)
#define ALGO_CAE_BLK_SAMPS			(256)
#define ALGO_CAE_BLK_CNT			(10)

typedef short samp_t;

typedef enum {
	e_state_fetchinit = FETCH_INIT,
	e_state_idle = 0,
	e_state_init,		// idling state
	e_state_deinit,		// running state
	e_state_running,	// sleeping state
	e_state_count
} algo_status_e;

typedef enum {
	e_algo_cmd_ctrl,
	e_algo_cmd_set,
	e_algo_cmd_get,
	e_algo_cmd_count
} algo_cmd_msg_e;

typedef enum {
	e_chn_mute		= 0x00,
	e_chn_mic1h		= 0x01,
	e_chn_mic2h		= 0x02,
	e_chn_ref1h		= 0x03,
	e_chn_ref2h		= 0x04,
	e_chn_ivw1		= 0x05,
	e_chn_ivw2		= 0x06,
	e_chn_ivw3		= 0x07,
	e_chn_esr		= 0x08,
	e_chn_wkpt		= 0x09,
	e_chn_mic1l		= 0x0A,
	e_chn_mic2l		= 0x0B,
	e_chn_ref1l		= 0x0C,
	e_chn_ref2l		= 0x0D,
	e_chn_pos		= 0x0E,
	e_chn_msg		= 0x0F,
	e_chn_cnt		= 0x10
} algo_chnmap_e;

typedef struct {
	samp_t mic1;
	samp_t mic2;
	samp_t ref1;
	samp_t ref2;
} cae_mic_ref_t;

typedef struct {
	samp_t mic2;
	samp_t mic1;
	samp_t mic4;
	samp_t mic3;
} mic_adc_t;

typedef samp_t c2a_out_t[AUS_REC_CHANNELS]; 

typedef union {
	struct {
		short voice[3], noise[3], online[1];
	} cae[ALGO_CAE_BLK_CNT][ALGO_CAE_BLK_SAMPS]
	, ivw[ALGO_CAE_BLK_CNT][ALGO_CAE_BLK_SAMPS]
	, mem[ALGO_CAE_BLK_CNT * ALGO_CAE_BLK_SAMPS];
} out_cae_t;

typedef union {
	union {
		short mic[2], ref[2];
	} cae[ALGO_CAE_BLK_CNT][ALGO_CAE_BLK_SAMPS]
	, ivw[ALGO_IVW_BLK_CNT][ALGO_IVW_BLK_SAMPS]
	, mem[ALGO_CAE_BLK_CNT * ALGO_CAE_BLK_SAMPS];
} out_mic_t, out_ref_t;

typedef struct _URPC_PACKED {
	uint8_t 	type;
	uint8_t 	mode;
	uint32_t 	bitmsk;
	uint32_t    chnmap;
} algo_ctrl_handle_t;

typedef struct {
	uint8_t 	len;
	uint8_t 	type;
	uint8_t		data[8];
} algo_set_para_t;

typedef struct {
	uint8_t 	type;
	uint8_t 	sub_type;
} algo_get_para_t;

typedef union _URPC_PACKED {
	algo_ctrl_handle_t 	ctrl;
	algo_set_para_t 	set;
	algo_get_para_t		get;
	uint8_t 			data[10];
} algo_cmd_frame_t;

typedef struct {
    algo_cmd_msg_e 		msg;
    algo_cmd_frame_t 	frame;
} algo_cmd_msg_t;

typedef struct {
	char *addr;				
	long size;					
} res_addr_t;

typedef struct {
	char *conf;
	res_addr_t cae_mlp;
	res_addr_t esr_mlp;	
	res_addr_t esr_main;	
	res_addr_t esr_cmds;		
} algo_res_t;


typedef struct{
	int event;
	int kid;
	int ncm;
	int chn;
	uint8_t rslt_buf[256+32-16];
}esr_rslt_t;

extern esr_rslt_t ATALSECT(".share_sram.bss", 32) esr_result;

extern int32_t algo_proc_task(void *arg, int32_t unused);
extern void send_msg_to_algo(algo_cmd_msg_e msg_id, uint8_t* frame);

#endif
