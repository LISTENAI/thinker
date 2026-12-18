#ifndef __COMM_SERVICE_H__
#define __COMM_SERVICE_H__
#include "urpc_api.h"

#include <zephyr/sys/util_macro.h>
#include <zephyr/sys/slist.h>
#ifndef URPC_PACKED
#define URPC_PACKED             __attribute__((packed))
#endif

typedef enum
{
	ap2cp_cmd_algo_init = 0x00,
	ap2cp_cmd_algo_deinit = 0x01,
	ap2cp_cmd_uart_set = 0x02,		// set UART baudrate
	ap2cp_cmd_version_query = 0x03, // system version query
	ap2cp_cmd_status_query = 0x04,	// system status query
	ap2cp_cmd_dialect_sel = 0x05,	// dialect select
	ap2cp_cmd_stop = 0x06,			// stop all module
	ap2cp_cmd_start = 0x07,			// start Mini-Esr
	ap2cp_cmd_play = 0x08,			// start play
	ap2cp_cmd_i2s_ch_sel = 0x09,	// i2s out channel set command
	ap2cp_cmd_adc_gain_ctrl = 0x0A, // i2s out channel set command
	ap2cp_cmd_adc_ch_ctrl = 0x0B,	// adc channel control
	ap2cp_cmd_esr_hold_frms = 0x0C, // esr hold time
	ap2cp_cmd_switch_mic_ch = 0x0D,
	ap2cp_cmd_prevent_lp = 0x0E,
	ap2cp_cmd_proto_version = 0x10, // uart proto version
	ap2cp_cmd_heart_beat = 0x11,	// heart beat
	ap2cp_cmd_algo_para_set = 0x12, // algo mode set
	ap2cp_cmd_algo_para_get		= 0x13,			// algo mode get
	ap2cp_cmd_preload_algo_mode_set = 0x14,			// algo resource preload mode
	ap2cp_cmd_play_config_set = 0x20, // play config cmd set
	ap2cp_cmd_play_start = 0x21,	  // play start cmd
	ap2cp_cmd_play_stop = 0x22,		  // play stop cmd
	ap2cp_cmd_play_resume = 0x23,	  // play suspend cmd
	ap2cp_cmd_play_suspend = 0x24,	  // play resume cmd
	ap2cp_cmd_acapture_start = 0x25,	
	ap2cp_cmd_acapture_stop = 0x26,
	ap2cp_cmd_play_set_dac_volumn = 0x27,
	ap2cp_cmd_count_none,
} ap2cp_cmd_type_e;

typedef struct
{
	uint8_t cmd;
	uint8_t frames;
} URPC_PACKED cmd_esr_hold_frms_ap2cp;

typedef struct
{
	uint8_t cmd;
} URPC_PACKED cmd_status_query_ap2cp;

typedef struct
{
	uint8_t cmd;
} URPC_PACKED cmd_stop_ap2cp;

typedef struct
{
	uint8_t cmd;
	uint8_t ver;
} URPC_PACKED cmd_proto_version_ap2cp;

typedef struct
{
	uint8_t cmd;
	uint8_t dialect;
} URPC_PACKED cmd_dialect_ap2cp;

typedef struct
{
	uint8_t cmd;
	uint8_t data[4]; // i2s out channel set table
} URPC_PACKED cmd_i2s_ch_sel_ap2cp;

typedef struct
{
	uint8_t cmd;
	uint8_t ch[4]; // adc channel gain
} URPC_PACKED cmd_adc_gain_ctrl_ap2cp;

typedef struct
{
	uint8_t cmd;
} URPC_PACKED cmd_version_query_ap2cp;

typedef struct
{
	uint8_t cmd;
	uint8_t mic1_ch;
	uint8_t mic2_ch;
	uint8_t ref1_ch;
	uint8_t ref2_ch;
} URPC_PACKED cmd_adc_ch_ctrl_ap2cp;

typedef struct
{
	uint8_t cmd;
	uint8_t mode;
	uint32_t bitmsk;
	uint32_t chnmap;
} URPC_PACKED cmd_algo_ctrl_ap2cp;

typedef struct {
	uint8_t cmd;
	uint8_t len;
	uint8_t type;
	union{
		uint8_t mode;
		uint32_t chnmap;
	}URPC_PACKED;
} URPC_PACKED cmd_algo_para_ap2cp;

typedef struct {
	uint8_t cmd;
} URPC_PACKED cmd_heart_beat_ap2cp;

typedef struct {
	uint8_t cmd;
	uint8_t type;
	uint8_t sub_type;
} URPC_PACKED cmd_algo_para_get_ap2cp;

typedef struct
{
	uint8_t cmd;
	union
	{
		struct
		{
			uint8_t freq;
			uint8_t channels; // channels, only support left channel now(这个值到底是表示硬件上的左右声道还是PCM数据的单声道，立体声，目前还未确定。。。。。。)
			uint8_t bits;	  // bits16, only support 1 now
		} URPC_PACKED config_para;

		uint8_t data[3];
	} URPC_PACKED cmd_para;

} URPC_PACKED cmd_play_ap2cp;

typedef struct {
	uint8_t cmd;
	uint8_t mode;
} URPC_PACKED cmd_set_algo_preload_mode_ap2cp;

typedef struct {
	uint8_t cmd;
	uint8_t volumn;
} URPC_PACKED cmd_play_dac_volumn_t;

typedef union
{
	cmd_version_query_ap2cp version;
	cmd_status_query_ap2cp status;
	cmd_stop_ap2cp stop;
	cmd_i2s_ch_sel_ap2cp channel;
	cmd_adc_gain_ctrl_ap2cp adc_gain_ctrl;
	cmd_adc_ch_ctrl_ap2cp adc_ch_ctrl;
	cmd_esr_hold_frms_ap2cp esr_hold_frms;
	cmd_proto_version_ap2cp proto_version;
	cmd_algo_ctrl_ap2cp algo_ctrl;
	cmd_algo_para_ap2cp algo_para;
	cmd_play_ap2cp play_cmd;
	cmd_algo_para_get_ap2cp algo_para_get;
	cmd_heart_beat_ap2cp cp_heart_beat;
	cmd_set_algo_preload_mode_ap2cp algo_preload_mode_set;
	cmd_play_dac_volumn_t play_dac_volumn;
} URPC_PACKED ap2cp_cmd_pack_e;


#define AI_GET_DATA_TYPE_MODE    	(0)
#define AI_GET_DATA_TYPE_CHL_MAP   	(1)
#define AI_GET_PARA_TYPE_VERN    	(0)
#define AI_GET_PARA_TYPE_DATA    	(1)
#define AI_SET_PARA_TYPE_MODE    	(0)
#define AI_SET_PARA_TYPE_CHL_MAP   	(1)

typedef enum {
    e_algo_evt_wakeup,
    e_algo_evt_timeout,
    e_algo_evt_refuse,
} algo_event_t;

typedef enum {
	e_ctrl_mode_init   =  0x00,
	e_ctrl_mode_deinit =  0x01,
	
	e_algo_ctrl_count
} algo_ctrl_mode_e;

typedef enum
{
	cp2ap_cmd_status_ap2cp 	= 0x00,
	cp2ap_cmd_esr_result 	= 0x01,
	cp2ap_cmd_soft_version 	= 0x02,
	cp2ap_audiocmd_result 	= 0x03,
	cp2ap_cmd_algo_para_rsp	= 0x04,
	cp2ap_cmd_count_none	= 0x05,
} cp2ap_cmd_type_e;

typedef enum {
	COMM_SVC_EVT_SCAN_DONE  = BIT(0),
} comm_svc_evt_t;

typedef void (*comm_svc_handler_t)(comm_svc_evt_t event, void *arg);

typedef struct comm_svc_evt_cb {
	sys_snode_t node;
	comm_svc_handler_t handler;
	uint32_t events;
	void *arg;
} comm_svc_evt_cb_t;

typedef struct
{
	uint8_t cmd;
	uint8_t ap2cp_cmd;
	uint8_t status;
} URPC_PACKED cmd_ap2cp_status_cp2ap;

typedef struct
{
	uint8_t cmd;
	uint32_t rslt_addr;
	uint16_t rslt_len;
} URPC_PACKED cmd_esr_reslut_cp2ap;

typedef struct
{
	uint8_t cmd;
	uint8_t ver_major;
	uint8_t ver_minor;
	uint8_t ver_resve;
	uint32_t ver_build;
} URPC_PACKED cmd_soft_version_cp2ap;

typedef struct {
	uint8_t cmd;
	uint8_t type;
	uint8_t sub_type;
	union{
		uint8_t mode;
		uint32_t chnmap;
	}URPC_PACKED;	
} URPC_PACKED cmd_algo_para_cp2ap;

typedef struct
{
	uint8_t cmd;
	uint8_t ap2cp_cmd;
	uint8_t rslt;
} URPC_PACKED cmd_audio_reslut_cp2ap;

typedef union
{
	cmd_soft_version_cp2ap version;
	cmd_ap2cp_status_cp2ap status;
	cmd_esr_reslut_cp2ap algo_rslt;
	cmd_audio_reslut_cp2ap audio_cmd_rslt;
	cmd_algo_para_cp2ap  algo_para_rsp;
} URPC_PACKED cp2ap_cmd_pack_e;

#if 1
typedef struct{
	int event;
	int kid;
	int ncm;
	int chn;
	uint8_t rslt_buf[256+32-16];
}esr_rslt_t;
#endif

void comm_service_init(void);
int comm_svc_add_callback(comm_svc_evt_cb_t *comm_svc_evt_cb);
void ap2cp_data_procss(ap2cp_cmd_type_e cmd_type, ap2cp_cmd_pack_e *data_pack, int send_flag);

void ap2cp_play_config_cmd(uint8_t freq, uint8_t channls, uint8_t bits16);
void ap2cp_play_start_cmd(void);
void ap2cp_play_stop_cmd(void);
void ap2cp_play_suspend_cmd(void);
void ap2cp_play_resume_cmd(void);
void get_cp_soft_version(void);
void algo_service_start(void);
void algo_service_destory(void);
void algo_service_chnmap_set(uint8_t type, uint8_t mode,uint32_t chn_map);
void algo_service_mode_set(uint8_t type, uint8_t mode);
void algo_service_para_get(uint8_t type, uint8_t sub_type);
void ap2cp_acapture_start_cmd(void);
void ap2cp_acapture_stop_cmd(void);
void algo_service_preload_mode_set(uint8_t mode);
void ap2cp_play_set_dac_volumn(uint8_t volumn);
#endif
