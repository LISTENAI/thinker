#ifndef __AUDIO_INTERFACE_HEADER__
#define __AUDIO_INTERFACE_HEADER__

#include "appinc.h"
#include "mic.h"
#include "spk.h"
#include "Driver_ADC_PDM.h"

static inline void audio_adc_init(void)
{

#if defined(CONFIG_COMPONENT_CSP) || defined(CONFIG_COMPONENT_WSP) || defined(CONFIG_COMPONENT_WAKEUP)
    MIC_Init(AON_CDC01, ADC_PDM_BMP_LEFT|ADC_PDM_BMP_RIGHT);
#else
    MIC_Init(AON_CDC01, ADC_PDM_BMP_LEFT);
#endif

    MIC_Set_volume(AON_CDC01, ADC_PDM_BMP_LEFT|ADC_PDM_BMP_RIGHT, 36, 0, 36, 0);
}

static void audio_dac_init(void)
{
    dac_play_init();
}

#endif//__AUDIO_INTERFACE_HEADER__
