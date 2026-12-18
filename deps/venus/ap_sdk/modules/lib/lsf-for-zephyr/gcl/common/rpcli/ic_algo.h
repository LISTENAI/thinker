#ifndef __ALGO_SERVICE_H__
#define __ALGO_SERVICE_H__

// #include "appinc.h"

#define ALGO_SERVICE_EP   4

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	e_set_para_type_mode =    0x00,
	e_para_type_chlmap_set =  0x01,
	e_para_type_dialect_set = 0x02,
	e_para_type_switch_mic  = 0x03,
	e_para_type_adc_gain    = 0x04,
	e_para_type_hold_frames = 0x05,
	
	e_algo_para_count
} algo_para_type_e;

typedef enum {
	e_algo_ivw_only = 0x00,
	e_algo_esr_only = 0x01,
	e_algo_oneshot = 0x02,
	e_algo_multiple = 0x03,
	e_algo_mode_cnt
} algo_lib_mode_e;

#ifdef __cplusplus
}
#endif

#endif /* __ALGO_SERVICE_H__ */
