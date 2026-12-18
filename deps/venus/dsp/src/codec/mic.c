
// #include "appinc.h"
#include "mic.h"
#include "Driver_ADC_PDM.h"
#include "assert.h"
#include "af_audio_device.h"

#ifndef ASSERT
#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)
#endif

#if CONFIG_CODEC_CSK_ADCPDM_RXCFG_MIXED
    #define RXCFG   CSK_ADCPDM_RXCFG_MIXED
#else
    #define RXCFG   CSK_ADCPDM_RXCFG_SEPA
#endif

static fifo_block_t ADC_fifo[ADC_QUEUE_SIZE];
fifo_t ADC_mgr = {.cnt = sizeof(ADC_fifo) / sizeof(ADC_fifo[0]), .pos = 0, .buf = &ADC_fifo[0]};

XOS_MSGQ_ALLOC(record_queue, ADC_QUEUE_SIZE, sizeof(void *));

static mic_info_t  mic_hardware = {
    .adc_cntlr_used = 0,
    .aonc_chanl_used = 0,
    .cpc_chanl_used = 0,
    .recv_done_flag = 0,
    .adc01_cdc = NULL,
    .adc23_cdc = NULL,
};


static void *MIC_AdcInit(uint8_t adc_ctl, uint8_t bmp, bool bits16, uint32_t freq, CSK_ADC_PDM_SignalEvent_t cb)
{
    void *adc_grp;
    int32_t iret, SR_reg_val, OSR_reg_val;

    // Check the channel count
    if (bmp == 0) {
        CLOGE("%s: no channel is set!", __func__);
        return NULL;
    }

    // Check sample rate, SR * OSR = 4M or 12M is required!!
    switch (freq) {
    case 8000:
        SR_reg_val = CSK_ADCPDM_SR_8KHZ;
        OSR_reg_val = CSK_ADCPDM_OSR_500; // CSK_ADCPDM_OSR_250
        break;
    case 16000:
        SR_reg_val = CSK_ADCPDM_SR_16KHZ;
        OSR_reg_val = CSK_ADCPDM_OSR_250; // CSK_ADCPDM_OSR_125
        break;
    case 48000:
        SR_reg_val = CSK_ADCPDM_SR_48KHZ;
        OSR_reg_val = CSK_ADCPDM_OSR_250; // CSK_ADCPDM_OSR_50
        break;
    case 44100:
        SR_reg_val = CSK_ADCPDM_SR_44P1KHZ;
        OSR_reg_val = CSK_ADCPDM_OSR_250; // CSK_ADCPDM_OSR_50
        break;
    default:
        CLOGE("%s: CANNOT support sample rate: %d", __func__, freq);
        return NULL;
    }

    // Get ADC device group
    if(adc_ctl == AON_CDC01)
    {
        adc_grp = ADC_PDM01();
    }
    else if(adc_ctl == CP_CDC23)
    {
        adc_grp = ADC_PDM23();
    }
    else
    {
        CLOGE("%s:the adc contoller para %d is wrong! ", __func__, adc_ctl);
        return NULL;
    }
    if (adc_grp == NULL)
        return NULL;

    uint8_t use_flags = 0; // ADC_PDM_USE_PDM
    if (bits16) use_flags |= ADC_PDM_USE_16BITS;
    iret = ADC_PDM_Initialize(adc_grp, cb, (uint32_t)adc_grp, bmp, use_flags);
    if (iret != CSK_DRIVER_OK) return NULL;

    iret = ADC_PDM_PowerControl(adc_grp, CSK_POWER_FULL);
    if (iret != CSK_DRIVER_OK) goto ERR_EXIT;

    iret = ADC_PDM_Control(adc_grp, SR_reg_val | OSR_reg_val | RXCFG | CSK_ADCPDM_HPF_SET,
        CSK_ADCPDM_ARG_HPF1_EN | CSK_ADCPDM_ARG_HPF2_EN | CSK_ADCPDM_ARG_HPF2_CUT(3));
    if (iret != CSK_DRIVER_OK) goto ERR_EXIT;

	if(adc_ctl == AON_CDC01){

	    // Volume settings for L/R ADC devices
	    uint32_t gain_a = 0, gain_d = 0, vol_flag = 0;
	    if (bmp & ADC_PDM_BMP_LEFT) {
	        gain_a |= ADC_PDM_GAIN_A_VAL(36);		// (min=-12db,max=+36db,def=0db,step=2db)
	        gain_d |= ADC_PDM_GAIN_D_VAL(9);		// (min=-83db,max=+42db,def=0db,step=1db)
	        vol_flag |= ADC_PDM_VOL_FLAG_A_LEFT | ADC_PDM_VOL_FLAG_D_LEFT;
	    }
	    if (bmp & ADC_PDM_BMP_RIGHT) {
	        gain_a |= ADC_PDM_GAIN_A_VAL(36) << 16;	// (min=-12db,max=+36db,def=0db,step=2db)
	        gain_d |= ADC_PDM_GAIN_D_VAL(9) << 16;	// (min=-83db,max=+42db,def=0db,step=1db)
	        vol_flag |= ADC_PDM_VOL_FLAG_A_RIGHT | ADC_PDM_VOL_FLAG_D_RIGHT;
	    }
	    iret = ADC_PDM_SetVolume(adc_grp, gain_a, gain_d, vol_flag);
	    if (iret != CSK_DRIVER_OK) goto ERR_EXIT;

	}
	if(adc_ctl == CP_CDC23){
		
		// Volume settings for L/R ADC devices
		uint32_t gain_a = 0, gain_d = 0, vol_flag = 0;
		if (bmp & ADC_PDM_BMP_LEFT) {
			gain_a |= ADC_PDM_GAIN_A_VAL(20);		// (min=-12db,max=+36db,def=0db,step=2db)
			gain_d |= ADC_PDM_GAIN_D_VAL(9);		// (min=-83db,max=+42db,def=0db,step=1db)
			vol_flag |= ADC_PDM_VOL_FLAG_A_LEFT | ADC_PDM_VOL_FLAG_D_LEFT;
		}
		if (bmp & ADC_PDM_BMP_RIGHT) {
			gain_a |= ADC_PDM_GAIN_A_VAL(20) << 16; // (min=-12db,max=+36db,def=0db,step=2db)
			gain_d |= ADC_PDM_GAIN_D_VAL(9) << 16;	// (min=-83db,max=+42db,def=0db,step=1db)
			vol_flag |= ADC_PDM_VOL_FLAG_A_RIGHT | ADC_PDM_VOL_FLAG_D_RIGHT;
		}
		iret = ADC_PDM_SetVolume(adc_grp, gain_a, gain_d, vol_flag);
		if (iret != CSK_DRIVER_OK) goto ERR_EXIT;
	}
    // Mute settings for L/R ADC device
    uint8_t mute_val = 0;
    if (bmp & ADC_PDM_BMP_LEFT) mute_val &= ~ADC_PDM_BMP_LEFT;
    if (bmp & ADC_PDM_BMP_RIGHT) mute_val &= ~ADC_PDM_BMP_RIGHT;
    iret = ADC_PDM_SetMute(adc_grp, mute_val, bmp);
    if (iret != CSK_DRIVER_OK) goto ERR_EXIT;
    CLOGI("MIC:OK!");

ERR_EXIT:
    if (iret == CSK_DRIVER_OK) return adc_grp;
    ADC_PDM_Uninitialize(adc_grp);
    return NULL;
}

static void MIC_DrvEvent(uint32_t event, uint32_t usr_param)
{
    void *adc_grp = (void*)usr_param;
	int32_t ret = -1;

    if (event & CSK_ADCPDM_EVENT_RX_FIFO_OVERRUN)
    {
        CLOGE("MIC:OVERRUN!");
        
    }
    if (event & CSK_ADCPDM_EVENT_RX_FIFO_FULL) {
        CLOGE("MIC:FULL!");
       
    }
    if (event & CSK_ADCPDM_EVENT_RECEIVE_COMPLETE) {
		
        if( mic_hardware.adc_cntlr_used == BOTH_CDC )       // 4mic情况
        {
            if( mic_hardware.adc01_cdc == adc_grp )
            {
                mic_hardware.recv_done_flag |= AON_CDC01_RECV_DONE;
            }
            else if( mic_hardware.adc23_cdc == adc_grp )
            {
                mic_hardware.recv_done_flag |= CP_CDC23_RECV_DONE;
            }
            else {
               CLOGE("%s: ERROR ADC/PDM device: 0x%08x!", __func__, adc_grp);
                return;
            }

            if( mic_hardware.recv_done_flag == BOTH_RECV_DONE)
            {
                mic_hardware.recv_done_flag = 0;
				fifo_block_t *addr = &ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt];
				if(!xos_msgq_full(ADC_mgr.queue)){
		       	 	ret = xos_msgq_put(ADC_mgr.queue, (uint32_t *)&addr);
					ASSERT(XOS_OK == ret, "xos_msgq_put(%d)", ret);
				}else{
					// CLOGE("QUE:FULL");
				}
                ret = ADC_PDM_Quad_Receive(mic_hardware.adc01_cdc, mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[++ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, ADC_PDM_RX_FLAG_START_NOW);
                ASSERT(ret == 0, "ADC_PDM_Receive(%d)", ret);
            }
        }
		else        //单mic或者双mic情况
        {
            fifo_block_t *addr = &ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt];
            if(!xos_msgq_full(ADC_mgr.queue)){
                ret = xos_msgq_put(ADC_mgr.queue, (uint32_t *)&addr);
                ASSERT(XOS_OK == ret, "xos_msgq_put(%d)", ret);
            }else{
                CLOGE("QUE:FULL");
            }
            if(mic_hardware.adc_cntlr_used == AON_CDC01)
            {
                ret = ADC_PDM_Receive(mic_hardware.adc01_cdc, (uint32_t *)&ADC_mgr.buf[++ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, mic_hardware.aonc_chanl_used, ADC_PDM_RX_FLAG_START_NOW);
            }
            else if(mic_hardware.adc_cntlr_used == CP_CDC23)
            {
                ret = ADC_PDM_Receive(mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[++ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, mic_hardware.cpc_chanl_used, ADC_PDM_RX_FLAG_START_NOW);
            }
            ASSERT(ret == 0, "ADC_PDM_Receive(%d)", ret);
        }
    }
}

int32_t MIC_Init(uint8_t adc_ctl, uint8_t dev_bmp)
{
    if( adc_ctl & AON_CDC01 )
    {
        mic_hardware.adc01_cdc = MIC_AdcInit(AON_CDC01, dev_bmp, true, 16000, MIC_DrvEvent);
        if(mic_hardware.adc01_cdc == NULL)
            return -1;       //init fail
        mic_hardware.aonc_chanl_used = dev_bmp;
        mic_hardware.adc_cntlr_used |= AON_CDC01;
    }

    if(adc_ctl & CP_CDC23)
    {
        mic_hardware.adc23_cdc = MIC_AdcInit(CP_CDC23, dev_bmp, true, 16000, MIC_DrvEvent);
        if(mic_hardware.adc23_cdc == NULL)
            return -1;       //init fail
        mic_hardware.cpc_chanl_used = dev_bmp;
        mic_hardware.adc_cntlr_used |= CP_CDC23;
    }
		
	int32_t ret = xos_msgq_create(record_queue, ADC_QUEUE_SIZE, sizeof(void *), 0);
	ASSERT(XOS_OK == ret, "xos_msgq_create");
	ADC_mgr.queue = record_queue;
	
	CLOGI("mic init ok");
	
    return 0;
}

static int32_t MIC_Enable(void)
{
    return 0;
}

int32_t MIC_Set_volume(uint8_t adc_ctl,uint8_t bmp,int8_t gain_a_val_l,int8_t gain_d_val_l,int8_t gain_a_val_r,int8_t gain_d_val_r)
{
	void *adc_grp = NULL;
	int32_t iret = 0;
	if(adc_ctl == AON_CDC01)
    {
        adc_grp = ADC_PDM01();
    }
    else if(adc_ctl == CP_CDC23)
    {
        adc_grp = ADC_PDM23();
    }
    else
    {
        CLOGE("%s:the adc contoller para %d is wrong! ", __func__, adc_ctl);
        return -1;
    }
	// Volume settings for L/R ADC devices
	uint32_t gain_a = 0, gain_d = 0, vol_flag = 0;
	if (bmp & ADC_PDM_BMP_LEFT) {
		gain_a |= ADC_PDM_GAIN_A_VAL(gain_a_val_l);		// (min=-12db,max=+36db,def=0db,step=2db)
		gain_d |= ADC_PDM_GAIN_D_VAL(gain_d_val_l);		// (min=-83db,max=+42db,def=0db,step=1db)
		vol_flag |= ADC_PDM_VOL_FLAG_A_LEFT | ADC_PDM_VOL_FLAG_D_LEFT;
	}
	if (bmp & ADC_PDM_BMP_RIGHT) {
		gain_a |= ADC_PDM_GAIN_A_VAL(gain_a_val_r) << 16; // (min=-12db,max=+36db,def=0db,step=2db)
		gain_d |= ADC_PDM_GAIN_D_VAL(gain_d_val_r) << 16;	// (min=-83db,max=+42db,def=0db,step=1db)
		vol_flag |= ADC_PDM_VOL_FLAG_A_RIGHT | ADC_PDM_VOL_FLAG_D_RIGHT;
	}
	iret = ADC_PDM_SetVolume(adc_grp, gain_a, gain_d, vol_flag);
	if (iret != CSK_DRIVER_OK) {
		CLOGI("[MIC_Set_volume] ERR iret = %d",iret);
	}
	return iret;
}

int MIC_Set_volume_chn1chn2(int again_l,int dgain_l,int again_r,int dgain_r){
    int8_t i8again_l = again_l;
    int8_t i8dgain_l = dgain_l;
    int8_t i8again_r = again_r;
    int8_t i8dgain_r = dgain_r;

    return MIC_Set_volume(AON_CDC01, ADC_PDM_BMP_LEFT|ADC_PDM_BMP_RIGHT, i8again_l, i8dgain_l, i8again_r, i8dgain_r);   
}

int32_t MIC_StartStream(void)
{
    int32_t ret = -1;

    if(mic_hardware.adc_cntlr_used == BOTH_CDC)
    {
        ret = ADC_PDM_Quad_Receive(mic_hardware.adc01_cdc, mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, ADC_PDM_RX_FLAG_START_NOW);
    }
    else if(mic_hardware.adc_cntlr_used == AON_CDC01)
    {
        ret = ADC_PDM_Receive(mic_hardware.adc01_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, mic_hardware.aonc_chanl_used, ADC_PDM_RX_FLAG_START_NOW);
    }
    else if(mic_hardware.adc_cntlr_used == CP_CDC23)
    {
        ret = ADC_PDM_Receive(mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, mic_hardware.cpc_chanl_used, ADC_PDM_RX_FLAG_START_NOW);
    }
    else
    {
        CLOGE("%s:adc_cntlr_used %d is wrong! ", __func__, mic_hardware.adc_cntlr_used);
        return ret;
    }

    ASSERT(ret == 0, "ADC_PDM_Receive(%d)", ret);
    return 0;
}

int32_t MIC_StopStream(void)
{
    int32_t ret = -1;

    if(mic_hardware.adc_cntlr_used == BOTH_CDC)
    {
        // ret = ADC_PDM_Quad_Receive(mic_hardware.adc01_cdc, mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, ADC_PDM_RX_FLAG_START_NOW);
    }
    else if(mic_hardware.adc_cntlr_used == AON_CDC01)
    {
        ret = ADC_PDM_Abort(mic_hardware.adc01_cdc, mic_hardware.aonc_chanl_used);
    }
    else if(mic_hardware.adc_cntlr_used == CP_CDC23)
    {
        ret = ADC_PDM_Abort(mic_hardware.adc23_cdc, mic_hardware.cpc_chanl_used);
    }
    else
    {
        CLOGE("%s:adc_cntlr_used %d is wrong! ", __func__, mic_hardware.adc_cntlr_used);
        return ret;
    }

    ASSERT(ret == 0, "ADC_PDM_Receive(%d)", ret);
    return 0;
}

/*
channel_index:选择左右声道，1：左声道，2：右声道，3：双声道
*/
int32_t MIC_StartStreamByChannel(int channel_index)
{
    int32_t ret = -1;
    
    mic_hardware.aonc_chanl_used = channel_index;
    if(mic_hardware.adc_cntlr_used == BOTH_CDC)
    {
        ret = ADC_PDM_Quad_Receive(mic_hardware.adc01_cdc, mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, ADC_PDM_RX_FLAG_START_NOW);
    }
    else if(mic_hardware.adc_cntlr_used == AON_CDC01)
    {
        ret = ADC_PDM_Receive(mic_hardware.adc01_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, mic_hardware.aonc_chanl_used, ADC_PDM_RX_FLAG_START_NOW);
    }
    else if(mic_hardware.adc_cntlr_used == CP_CDC23)
    {
        ret = ADC_PDM_Receive(mic_hardware.adc23_cdc, (uint32_t *)&ADC_mgr.buf[ADC_mgr.pos % ADC_mgr.cnt], ADC_BLK_PER_SAMPS*ADC_TDM_CHNS, mic_hardware.aonc_chanl_used, ADC_PDM_RX_FLAG_START_NOW);
    }
    else
    {
        CLOGE("%s:adc_cntlr_used %d is wrong! ", __func__, mic_hardware.adc_cntlr_used);
        return ret;
    }

    ASSERT(ret == 0, "ADC_PDM_Receive(%d)", ret);
    return 0;
}

static int32_t MIC_GetAudioFormat(AF_AudioFormat *out)
{
    out->channelCount = 2;
    out->pcmFormat = AF_AUDIOFORMAT_PCMFORMAT_16;
    return 0;
}

static int32_t MIC_GetSampleRate(void)
{
    return AF_AUDIOFORMAT_SAMPLERATE_16K;
}
