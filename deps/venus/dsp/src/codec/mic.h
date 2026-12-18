#ifndef __CSK_MIC_APPLICATION_HEADER__
#define __CSK_MIC_APPLICATION_HEADER__

#define ADC_BLK_PER_SAMPS 	(CONFIG_MIC_ADC_BLK_PER_SAMPS)
#define ADC_TDM_CHNS 		(CONFIG_MIC_ADC_TDM_CHNS)

#define ADC_QUEUE_SIZE		(10)
#include "stdint.h"
#include "xos.h"
#include "venus_log.h"

typedef uint16_t fifo_block_t[ADC_TDM_CHNS * ADC_BLK_PER_SAMPS];

typedef struct {
	XosMsgQueue *queue;
	fifo_block_t *buf;
	uint32_t cnt;
	uint32_t pos;
} fifo_t;
extern fifo_t ADC_mgr;

typedef enum{
    AON_CDC01 = 1,
    CP_CDC23 = 2,
    BOTH_CDC = 3
} ADC_Cntrl_e;

typedef enum{
    AON_CDC01_RECV_DONE = 1,
    CP_CDC23_RECV_DONE = 2,
    BOTH_RECV_DONE = 3
} CDC_Recv_e;

/*
*adc_cntlr_used, 表明使用的ADC_CODEC,有效值可以为1，2，3。
*aonc_chanl_used, 表明使用AON_CODEC(0x46E20000)的声道，有效值可以为1，2，3。(ADC_PDM_BMP_LEFT,ADC_PDM_BMP_RIGHT,ADC_PDM_BMP_STEREO)
*cpc_chanl_used, 表明使用AON_CODEC(0x49100000)的声道。
*recv_done_flag, 4mic时才会使用该变量
*/
typedef struct  {
    uint8_t adc_cntlr_used;
    uint8_t aonc_chanl_used;
    uint8_t cpc_chanl_used;
    uint8_t recv_done_flag;
    void *adc01_cdc;
    void *adc23_cdc;
} mic_info_t;



int32_t MIC_Init(uint8_t adc_ctl, uint8_t dev_bmp);
int32_t MIC_StartStream(void);
int32_t MIC_Set_volume(uint8_t adc_ctl,uint8_t bmp,int8_t gain_a_val_l,int8_t gain_d_val_l,int8_t gain_a_val_r,int8_t gain_d_val_r);
int32_t MIC_StopStream(void);
int32_t MIC_StartStreamByChannel(int channel_index);
int32_t MIC_StopStreamByChannel(int channel_index);

#endif
