/**
 ****************************************************************************************
 *
 * @file rf_cali.h
 *
 * @brief Definitions and declarations of RF calibraion module
 *
 * Copyright (C) ListenAI 2020-2023
 *
 * Created on: Sep 15, 2023
 *
 *      Author: leifeng
 *
 ****************************************************************************************
 */


#ifndef _RF_CALI_H_
#define _RF_CALI_H_

#include "stdint.h"
#include "rf_drv.h"

enum {
    RFCALI_MODE_WF = 0,
    RFCALI_MODE_BT = 1,
};

typedef struct rf_cali_params {
    uint8_t mode;
    uint8_t rxdcoc_disable;
    uint8_t rxrc_disable;
    uint8_t rxiq_disable;
    uint8_t txiq_disable;
    uint8_t txiq_iter_times;
    uint8_t txdpd_disable;
    uint8_t txdpd_tbl_idx;
    uint8_t txdpd_iter_times;
    uint8_t txdpd_fb_gain;
} RF_CALI_PARAMS, *P_RF_CALI_PARAMS;

typedef const struct rf_cali_ops {
    void (*env_init)(void);
    void (*env_deinit)(void);
    int8_t (*rxdcoc_init)(void);
    int8_t (*rxdcoc_measure)(int16_t *dc_i, int16_t *dc_q, int8_t word_i, int8_t word_q);
    int8_t (*rxdcoc_result)(int8_t *word_i, int8_t *word_q, uint8_t len);
    int8_t (*rxrc_init)(int64_t *half_E0_q, uint8_t *cap);
    int8_t (*rxrc_measure)(int64_t *E1_q, uint8_t *cap);
    int8_t (*rxrc_result)(int8_t cap);
    int8_t (*rxiq_init)(void);
    int8_t (*rxiq_measure)(int32_t *Isq, int32_t *Qsq, int32_t *IxQ);
    int8_t (*rxiq_result)(int16_t c21, int16_t c22);
    int8_t (*txiq_fb_init)(void);
    int8_t (*txiq_fb_measure)(int64_t *Isq, int64_t *Qsq, int64_t *IxQ);
    int8_t (*txiq_fb_result)(int16_t c21, int16_t c22);
    int8_t (*txiq_tx_init)(void);
    int8_t (*txiq_tx_measure)(void);
    int8_t (*txiq_tx_result)(int32_t phase_err, int32_t amp_err);
    int8_t (*txiq_dump_data)(int32_t *Isq, int32_t *Qsq, int32_t *IxQ);
    int8_t (*txiq_restore_rxiq_result)(void);
    int8_t (*txdpd_init)(int8_t pwr_idx, uint8_t fb_gain);
    int8_t (*txdcdpd_toggle_mixen)(uint8_t en);
    int8_t (*txdpd_measure)(int8_t pwr_idx);
    int8_t (*txdpd_deinit)(void);
    int8_t (*txdpd_result)(uint8_t tbl_idx, void *tbl_src);
    int8_t (*txdc_result)(void *comp_dc);
    int8_t (*set_ppa_cap)(uint8_t idx, uint8_t val);
    int8_t (*send_ttg_start)(uint8_t tx_pwr, int8_t dir, uint16_t lo_freq);
    int8_t (*send_ttg_stop)(void);
} RF_CALI_OPS, *P_RF_CALI_OPS;

typedef int32_t (*rf_cali_runtime)(void);

typedef struct rf_cali_entry {
     P_RF_ENTRY owner;
     RF_CALI_PARAMS params;
     P_RF_CALI_OPS ops;
     rf_cali_runtime redo_cali;
} RF_CALI_ENTRY, *P_RF_CALI_ENTRY;

extern RF_CALI_OPS cali_ops;
extern RF_CALI_ENTRY rf_cali;
extern int32_t ls_rf_cali_probe(rf_cali_runtime *do_rfcali, void *params);
extern void set_sc_i(uint8_t mode, uint8_t sc_i);
extern void set_sc_q(uint8_t mode, uint8_t sc_q);
extern void bt_rf_set_channel(uint16_t freq);
extern uint8_t _scali[], _ecali[];

#define SET_CHANNEL(freq) do { (rf_cali.owner->ops->set_channel(freq)); } while(0)
#define RF_SW_RESET() do { (rf_cali.owner->ops->sw_reset()); } while(0)
#define MEM_DUMP_START_ADDR (_scali)
#define MEM_DUMP_MID_ADDR (_scali + ((uint32_t)(_ecali - _scali) >> 1))
#define MEM_DUMP_END_ADDR (_ecali)
#define CALI_MEM_START_OFFSET ((uint32_t)MEM_DUMP_START_ADDR & ~0x20000000)
#define CALI_MEM_MID_OFFSET ((uint32_t)MEM_DUMP_MID_ADDR & ~0x20000000)
#define CALI_MEM_END_OFFSET ((uint32_t)MEM_DUMP_END_ADDR & ~0x20000000)

#endif
