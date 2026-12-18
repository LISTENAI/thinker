/*
 * vad.c
 *
 *  Created on: 2021年9月10日
 *      Author: USER
 */

#include "vad.h"

int32_t HAL_VAD_Init(void){
	IP_PMUCTRL->REG_AON_CRM_CTRL1.bit.ENA_VAD_CLK = 0x1;

    /// clear state register
    IP_VAD->REG_STATE.all = 0xf;

    /// reset vad
    IP_VAD->REG_CTRL.bit.VADDEC_RESET = 0x1;
    {
    	uint32_t i = 0;
		for(i = 0; i < 1000; i++);
    }
    IP_VAD->REG_CTRL.bit.VADDEC_RESET = 0x0;

    IP_VAD->REG_CTRL.bit.SQR_EN = 0x1;

    return CSK_DRIVER_OK;
}

int32_t HAL_VAD_Open(HAL_VAD_ChannleTypeDef channel){
    switch (channel){
    case HAL_VAD_CHANNEL_1:
        /// 1 channel mode in VAD
        IP_VAD->REG_CTRL.bit.VADCH_MODE_SEL = 0x0;
        break;
        /// 2 channel mode in VAD
    case HAL_VAD_CHANNEL_2:
        IP_VAD->REG_CTRL.bit.VADCH_MODE_SEL = 0x1;
        break;
    default:
        return CSK_DRIVER_ERROR_PARAMETER;
    }

    /// No data will be sent to APC
    IP_VAD->REG_CTRL.bit.AUDIO_PATH_EN = 0x1;
    /// Keep writing ADC data to ring buffer
    IP_VAD->REG_CTRL.bit.SRAM_WR_STOP = 0x0;

    /// Enable VAD
    IP_VAD->REG_CTRL.bit.VAD_EN = 0x1;

    /// Open interrupt
    IP_VAD->REG_INTEN.bit.VAD_FOUND_INT_EN = 0x1;

    return CSK_DRIVER_OK;
}

int32_t HAL_VAD_Close(void){
    IP_VAD->REG_CTRL.bit.SRAM_WR_STOP = 0x1;

    /// clear state
    IP_VAD->REG_STATE.all = 0xf;

    IP_VAD->REG_CTRL.bit.VAD_EN = 0x0;

    /// Close interrupt
    IP_VAD->REG_INTEN.bit.VAD_FOUND_INT_EN = 0x0;

    return CSK_DRIVER_OK;
}

HAL_VAD_StateTypeDef HAL_VAD_Status(void){
    HAL_VAD_StateTypeDef stage = {0};
    stage.iir_overflow = IP_VAD->REG_STATE.bit.IIR_ACCUM_OVERFLOW;
    stage.mem_bypassed = IP_VAD->REG_STATE.bit.MEM_AP_BYPASSED;
    stage.vad_found = IP_VAD->REG_STATE.bit.VAD_FOUND;
    stage.end_addr_valid = IP_VAD->REG_STATE.bit.END_ADDR_VALID;

    IP_VAD->REG_STATE.all = 0xf;

    return stage;
}

int32_t HAL_VAD_IIR_ParameterConfig(VAD_IIR iir, VAD_IIR_PARAMETER* para, bool en){
    switch (iir){
    case VAD_IIR1:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.IIR1_ORDER = para->iir_filter_order;
            IP_VAD->REG_FILTCTRL.bit.IIR1_B_COEF_SHFT = para->iir_b_coef_shft;
            IP_VAD->REG_VAD_IIR1_B1.all = para->vad_iir_b1;
            IP_VAD->REG_VAD_IIR1_B2.all = para->vad_iir_b2;
            IP_VAD->REG_VAD_IIR1_B3.all = para->vad_iir_b3;
            IP_VAD->REG_VAD_IIR1_MA2.all = para->vad_iir_ma2;
            IP_VAD->REG_VAD_IIR1_MA3.all = para->vad_iir_ma3;

            IP_VAD->REG_CTRL.bit.IIR1_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.IIR1_EN = 0x0;
        }
        break;
    case VAD_IIR2:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.IIR2_ORDER = para->iir_filter_order;
            IP_VAD->REG_FILTCTRL.bit.IIR2_B_COEF_SHFT = para->iir_b_coef_shft;
            IP_VAD->REG_VAD_IIR2_B1.all = para->vad_iir_b1;
            IP_VAD->REG_VAD_IIR2_B2.all = para->vad_iir_b2;
            IP_VAD->REG_VAD_IIR2_B3.all = para->vad_iir_b3;
            IP_VAD->REG_VAD_IIR2_MA2.all = para->vad_iir_ma2;
            IP_VAD->REG_VAD_IIR2_MA3.all = para->vad_iir_ma3;

            IP_VAD->REG_CTRL.bit.IIR2_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.IIR2_EN = 0x0;
        }
        break;
    case VAD_IIR3:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.IIR3_ORDER = para->iir_filter_order;
            IP_VAD->REG_FILTCTRL.bit.IIR3_B_COEF_SHFT = para->iir_b_coef_shft;
            IP_VAD->REG_VAD_IIR3_B1.all = para->vad_iir_b1;
            IP_VAD->REG_VAD_IIR3_B2.all = para->vad_iir_b2;
            IP_VAD->REG_VAD_IIR3_B3.all = para->vad_iir_b3;
            IP_VAD->REG_VAD_IIR3_MA2.all = para->vad_iir_ma2;
            IP_VAD->REG_VAD_IIR3_MA3.all = para->vad_iir_ma3;

            IP_VAD->REG_CTRL.bit.IIR3_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.IIR3_EN = 0x0;
        }
        break;
    case VAD_IIR4:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.IIR4_ORDER = para->iir_filter_order;
            IP_VAD->REG_FILTCTRL.bit.IIR4_B_COEF_SHFT = para->iir_b_coef_shft;
            IP_VAD->REG_VAD_IIR4_B1.all = para->vad_iir_b1;
            IP_VAD->REG_VAD_IIR4_B2.all = para->vad_iir_b2;
            IP_VAD->REG_VAD_IIR4_B3.all = para->vad_iir_b3;
            IP_VAD->REG_VAD_IIR4_MA2.all = para->vad_iir_ma2;
            IP_VAD->REG_VAD_IIR4_MA3.all = para->vad_iir_ma3;

            IP_VAD->REG_CTRL.bit.IIR4_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.IIR4_EN = 0x0;
        }
        break;
    case VAD_IIR5:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.IIR5_ORDER = para->iir_filter_order;
            IP_VAD->REG_FILTCTRL.bit.IIR5_B_COEF_SHFT = para->iir_b_coef_shft;
            IP_VAD->REG_VAD_IIR5_B1.all = para->vad_iir_b1;
            IP_VAD->REG_VAD_IIR5_B2.all = para->vad_iir_b2;
            IP_VAD->REG_VAD_IIR5_B3.all = para->vad_iir_b3;
            IP_VAD->REG_VAD_IIR5_MA2.all = para->vad_iir_ma2;
            IP_VAD->REG_VAD_IIR5_MA3.all = para->vad_iir_ma3;

            IP_VAD->REG_CTRL.bit.IIR5_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.IIR5_EN = 0x0;
        }
        break;
    }

    return CSK_DRIVER_OK;
}

int32_t HAL_VAD_AMPL_ParameterConfig(VAD_AMPL ampl, VAD_AMPL_PARAMETER* para, bool en){
    switch (ampl){
    case VAD_PRE_AMPL:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.PRE_AMPL_BY_8 = para->ampl_by_8;
            IP_VAD->REG_FILTCTRL.bit.PRE_AMPL_RATIO = para->ampl_ratio;
            IP_VAD->REG_CTRL.bit.PREAMP_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.PREAMP_EN = 0x0;
        }
        break;
    case VAD_POST_AMPL:
        if(en){
            IP_VAD->REG_FILTCTRL.bit.POST_AMPL_BY_8 = para->ampl_by_8;
            IP_VAD->REG_FILTCTRL.bit.POST_AMPL_RATIO = para->ampl_ratio;
            IP_VAD->REG_CTRL.bit.POSTAMP_EN = 0x1;
        }else{
            IP_VAD->REG_CTRL.bit.POSTAMP_EN = 0x0;
        }
        break;
    }

    return CSK_DRIVER_OK;
}

int32_t HAL_VAD_DEC_ParameterConfig(VAD_DEC_EN* dec, VAD_DEC_PARAMETER* para){
    IP_VAD->REG_VADDEC_MISC.bit.CRITR0_EN = dec->critr0_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR1_EN = dec->critr1_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR2_EN = dec->critr2_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR3_EN = dec->critr3_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR4_EN = dec->critr4_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR5_EN = dec->critr5_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR6_EN = dec->critr6_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR7_EN = dec->critr7_en;
    IP_VAD->REG_VADDEC_MISC.bit.CRITR8_EN = dec->critr8_en;

    IP_VAD->REG_ZCHTOL.all = para->zch_tol;
    IP_VAD->REG_ZCH_MINAMP.all = para->zch_minamp;
    IP_VAD->REG_ZCH_MAXAMP.all = para->zch_maxamp;
    IP_VAD->REG_AMP_L.all = para->amp_l;
    IP_VAD->REG_AMP_H.all = para->amp_h;
    IP_VAD->REG_ZCR_L.all = para->zcr_l;
    IP_VAD->REG_ZCR_H.all = para->zcr_h;
    IP_VAD->REG_VADDEC_MISC.bit.MAXSILENCE = para->maxsilence;
    IP_VAD->REG_VADDEC_MISC.bit.MINLEN = para->minlen;
    IP_VAD->REG_VADDEC_MISC.bit.MINLEN_TRANS_NEG = para->minlen_trans_neg;

    return CSK_DRIVER_OK;
}
