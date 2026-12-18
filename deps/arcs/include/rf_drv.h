/**
 ****************************************************************************************
 *
 * @file rf_drv.h
 *
 * @brief definitions and declarations of RF driver
 *
 * Copyright (C) ListenAI 2020-2023
 *
 * Created on: Nov 30, 2023
 *
 *      Author: leifeng
 *
 ****************************************************************************************
 */

#ifndef _RF_DRV_H_
#define _RF_DRV_H_

typedef struct rf_params {
    uint8_t version;
    uint8_t init_done;
} RF_PARAMS, *P_RF_PARAMS;

enum {
    RF_MODE_WIFI,
    RF_MODE_BT
};

typedef const struct rf_ops {
    void (*init)(void);
    void (*set_channel)(uint16_t freq);
    void (*sw_reset)(void);
    uint8_t (*get_version)(void);
    void (*set_wf_ppa_gain)(uint8_t index, uint8_t ppa_val);
    uint8_t (*get_wf_ppa_gain)(uint8_t index);
    void (*set_bt_ppa_gain)(uint8_t index, uint8_t ppa_val);
    uint8_t (*get_bt_ppa_gain)(uint8_t index);
    int32_t (*suspend)(int32_t rf_mode);
    int32_t (*resume)(int32_t rf_mode);
} RF_OPS, *P_RF_OPS;

typedef struct rf_entry {
    RF_PARAMS params;
    P_RF_OPS ops;
} RF_ENTRY, *P_RF_ENTRY;

extern RF_ENTRY rf_entry;

#define TEMP_BOTTOM (-35)
#define TEMP_STEP (10)
#define TEMP_TOP (95)
#define TEMP_INTV_NUM ((TEMP_TOP - TEMP_BOTTOM)/TEMP_STEP + 2)
#define TEMP_REG_NUM 2
#define TEMP_LDO_THRESH (-20)

static inline uint32_t temp2idx(int32_t temp)
{
    if(temp < TEMP_BOTTOM) {
        return 0;
    } else if (temp >= TEMP_TOP ) {
        return TEMP_INTV_NUM - 1;
    } else {
        return ((temp - TEMP_BOTTOM)/10 + 1);
    }
}

/*
 * FUNCTIONS DECLARATION
 ****************************************************************************************
 */
extern int rf_udelay(uint32_t us);
extern void ls_rf_probe(void);
extern void ls_rf_sw_reset(void);
extern void ls_rf_set_channel(uint16_t freq);
extern uint8_t ls_rf_get_version(void);
extern void ls_rf_set_wf_ppa_gain(uint8_t index, uint8_t ppa_val);
extern uint8_t ls_rf_get_wf_ppa_gain(uint8_t index);
extern void ls_rf_set_bt_ppa_gain(uint8_t index, uint8_t ppa_val);
extern uint8_t ls_rf_get_bt_ppa_gain(uint8_t index);
void rf_por_temp_config(int32_t temp);
int32_t ls_rf_suspend(int32_t rf_mode);
int32_t ls_rf_resume(int32_t rf_mode);
#endif//_RF_DRV_H_
