// #include "appinc.h"

#include <string.h>
#include "xos.h"
#include "xos_msgq.h"
#include "spk.h"
#include "Driver_DAC.h"
#include "venus_log.h"
#include "Driver_GPIO.h"
#include "IOMuxManager.h"
#include "spk.h"
#include "autoconf.h"
#include "board.h"
#include "af_audio_device.h"
#include "assert.h"

#ifndef ASSERT
#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)
#endif

#define ARRSIZE(arr)            (sizeof(arr) / sizeof(arr[0]))
#define ATALSECT_SPK(sect,align)    __attribute__((section(sect), aligned(align)))

XOS_MSGQ_ALLOC(dac_play_queue, DAC_QUEUE_SIZE, sizeof(char *));
static fifo_block_dac_t ATALSECT_SPK(".share_sram.bss", 4) dac_fifo[DAC_QUEUE_SIZE];
fifo_dac_t dac_mgr = { .cnt = ARRSIZE(dac_fifo), .pos = 0, .buf = &dac_fifo[0] };

static void *g_dac_out = NULL;
static int samplecnt = 0;
static char zerobuff[SAMPLECOUNT_48k * BYTESPERSAMPLE * MAX_CHANNEL_NUM] = {0};
static uint8_t dac_channel = 0;

static int bytesperframe = 0;
static int curr_freq = 16000;

static XosEvent spksta;
static int resume_cache_num = 0;
static int dac_init_flag = 0;
volatile int dac_start_flag = 0;
static XosSem spk_sem;
static XosSem stop_done_sem;

static play_audio_callback_t m_play_audio_cb = NULL;
static void *m_play_audio_cb_usr_data = NULL;

static void *SPK_DacInit(uint8_t bmp, bool bits16, uint32_t freq, CSK_DAC_SignalEvent_t cb)
{
    if (bmp == 0)
    {
        CLOGE("%s: no channel is set!", __func__);
        return NULL;
    }

    int32_t SR_reg_val, OSR_reg_val;
    switch (freq)
    {
    case 8000:
        SR_reg_val = CSK_DAC_SR_8KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 12000:
        SR_reg_val = CSK_DAC_SR_12KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 16000:
        SR_reg_val = CSK_DAC_SR_16KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 24000:
        SR_reg_val = CSK_DAC_SR_24KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 32000:
        SR_reg_val = CSK_DAC_SR_32KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    case 48000:
        SR_reg_val = CSK_DAC_SR_48KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    case 96000:
        SR_reg_val = CSK_DAC_SR_96KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    case 11025:
        SR_reg_val = CSK_DAC_SR_11P025KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 22050:
        SR_reg_val = CSK_DAC_SR_22P05KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 44100:
        SR_reg_val = CSK_DAC_SR_44P1KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    default:
        CLOGE("%s: CANNOT support sample rate: %d", __func__, freq);
        return NULL;
    }

    // Get DAC device group
    void *dac_grp = DAC01();
    if (dac_grp == NULL)
        return NULL;
    int iret = DAC_Initialize(dac_grp, cb, (uint32_t)dac_grp, bmp, 0, bits16 ? DAC_USE_16BITS : 0);
    if (iret != CSK_DRIVER_OK)
        return NULL;
    iret = DAC_PowerControl(dac_grp, CSK_POWER_FULL);
    if (iret != CSK_DRIVER_OK)
        goto ERR_EXIT;
    iret = DAC_Control(dac_grp, SR_reg_val | OSR_reg_val | CSK_DAC_SOFT_MUTE_SET | (((bmp & DAC_BMP_STEREO) == DAC_BMP_STEREO) ? CSK_DAC_TXCFG_STEREO_SRC_STEREO : CSK_DAC_TXCFG_MONO_SRC_MONO), 0);

    if (iret != CSK_DRIVER_OK)
        goto ERR_EXIT;
    //  Volume settings for L/R DAC devices
    uint32_t gain_a = 0, gain_d = 0, vol_flag = 0;
    if (bmp & DAC_BMP_LEFT)
    {
        gain_a |= DAC_GAIN_A_VAL(0); // (min=-24db,max=+6db,step=2db,def=-6db)
        gain_d |= DAC_GAIN_D_VAL(0);  // (min=-113db,max=+30db,step=1db,def=0db)(-6dB works, but 0dB doesn't work?)
        vol_flag |= DAC_VOL_FLAG_A_LEFT | DAC_VOL_FLAG_D_LEFT;
        dac_channel |= DAC_BMP_LEFT;
    }
    if (bmp & DAC_BMP_RIGHT)
    {
        gain_a |= DAC_GAIN_A_VAL(0) << 16; // (min=-24db,max=+6db,step=2db,def=-6db)
        gain_d |= DAC_GAIN_D_VAL(0) << 16;  // (min=-113db,max=+30db,step=1db,def=0db)(-6dB works, but 0dB doesn't work?)
        vol_flag |= DAC_VOL_FLAG_A_RIGHT | DAC_VOL_FLAG_D_RIGHT;
        dac_channel |= DAC_BMP_RIGHT;
    }
    iret = DAC_SetVolume(dac_grp, gain_a, gain_d, vol_flag);
    if (iret != CSK_DRIVER_OK)
        goto ERR_EXIT;

    // Mute settings for L/R DAC device
    uint8_t mute_val = 0;
    if (bmp & DAC_BMP_LEFT)
        mute_val &= ~DAC_BMP_LEFT;
    if (bmp & DAC_BMP_RIGHT)
        mute_val &= ~DAC_BMP_RIGHT;
    iret = DAC_SetMute(dac_grp, mute_val, bmp);
    if (iret != CSK_DRIVER_OK)
        goto ERR_EXIT;
    CLOGD("SPK:OK!");

ERR_EXIT:
    if (iret != CSK_DRIVER_OK)
    {
        DAC_Uninitialize(dac_grp);
        return NULL;
    }
    return dac_grp;
}

static void callback_play_audio(uint8_t *data, uint32_t len)
{
    if(m_play_audio_cb != NULL){
        m_play_audio_cb(data, len, m_play_audio_cb_usr_data);
    }
}

static void SPK_DrvEvent(uint32_t event, uint32_t param)
{
    void *dac_grp = (void *)param;
    int ret = 0;
    if (event & CSK_DAC_EVENT_TX_FIFO_UNDERRUN)
    {
        CLOGD("SPK:UNDERFLOW!");
    }

    if (event & CSK_DAC_EVENT_TX_FIFO_EMPTY)
    {
        CLOGD("SPK:EMPTY!");
    }
    if (event & CSK_DAC_EVENT_SEND_COMPLETE)
    {
        uint32_t spk_status = 0x0;
        int ret;
        xos_event_get(&spksta, &spk_status);

        switch (spk_status)
        {
        case SPK_RUNNING_STATE:
            if(xos_msgq_full(dac_play_queue)){
                char *data = NULL;
                xos_msgq_get(dac_play_queue,(void *)&data);
                memset(data,0x0,bytesperframe);
            }
        
            fifo_block_dac_t *addr = dac_mgr.buf + dac_mgr.pos;
            if (++dac_mgr.pos >= DAC_QUEUE_SIZE) dac_mgr.pos = 0;
            //if(dac_recv_count == 1){
                //GPIO_PinWrite(test_gpioa, CSK_GPIO_PIN10, 0);
            //}
            DAC_Send(g_dac_out, (uint32_t *)(dac_mgr.buf + dac_mgr.pos), 320, dac_channel, DAC_TX_FLAG_START_NOW);
            callback_play_audio((uint8_t *)(dac_mgr.buf + dac_mgr.pos), SAMPLECOUNT_16k * BYTESPERSAMPLE * PLAY_CHANNELS);
            ret = xos_msgq_put(dac_play_queue, (void *)&addr);
            //if (XOS_OK != ret) CLOGW("dac_buf.empty");
            
            break;
        case SPK_REQUEST_STOP_STATE:
            xos_sem_put(&stop_done_sem);
            break;
        case SPK_IDLE_STATE:
            break;
        default:
            CLOGE("SPK:dose not support status %d!", spk_status);
        }
    }
}

// void gpio_test(void)
// {
//     static bool first = true;
//     void *res_gpio = NULL;
//     if(first){
//         res_gpio = GPIOB();
//         first = false;
//         GPIO_Initialize(res_gpio, NULL, NULL);
//     }

//     if(GPIO_PinRead(res_gpio, GPIO_BIT(0))){
//         GPIO_PinWrite(res_gpio, GPIO_BIT(0), 0);
//     }else{
//         GPIO_PinWrite(res_gpio, GPIO_BIT(0), 1);
//     }
// }


#define PA_TIMEOUT (1000000) // 6us
#if 0
static void SPK_PaCtrl(bool enable)
{
    void *res_gpio = NULL;
#if CONFIG_SPEAK_PA_CTRL_PA2 || CONFIG_SPEAK_PA_CTRL_PA18
    res_gpio = GPIOA();
#elif CONFIG_SPEAK_PA_CTRL_PB5
    res_gpio = GPIOB();
#else
    #error "Please select correct PA pin."
#endif

    GPIO_Initialize(res_gpio, NULL, NULL);
    IOMuxManager_PinConfigure(SPEAK_CTRL_EN_PAD_GRP, SPEAK_CTRL_EN_PIN, SPEAK_CTRL_EN_FUNC);

#if CONFIG_SPEAK_PA_CTRL_PB5 || CONFIG_SPEAK_PA_CTRL_PA18
    GPIO_SetDir(res_gpio, GPIO_BIT(SPEAK_CTRL_EN_PIN), CSK_GPIO_DIR_OUTPUT);
    GPIO_PinWrite(res_gpio, GPIO_BIT(SPEAK_CTRL_EN_PIN), enable);
#elif CONFIG_SPEAK_PA_CTRL_PA2
    uint32_t time = PA_TIMEOUT;
    if(enable) {
        GPIO_PinWrite(res_gpio, GPIO_BIT(SPEAK_CTRL_EN_PIN), true);
        while (time--) {};
        GPIO_PinWrite(res_gpio, GPIO_BIT(SPEAK_CTRL_EN_PIN), false);
        time = PA_TIMEOUT;
        while (time--) {};
        GPIO_PinWrite(res_gpio, GPIO_BIT(SPEAK_CTRL_EN_PIN), true);
    } else {
        GPIO_PinWrite(res_gpio, GPIO_BIT(SPEAK_CTRL_EN_PIN), enable);
    }
#else
    #error "Please select correct PA pin."
#endif

}
#else
static void SPK_PaCtrl(bool enable)
{

}
#endif

static int32_t SPK_Uninit(void)
{
    int ret;
    SPK_PaCtrl(false);
    void *dac_grp = DAC01();
    ret = DAC_Uninitialize(dac_grp);
    return ret;
}

static int32_t SPK_Init(uint8_t dev_bmp, bool bits16, uint32_t freq)
{
    SPK_PaCtrl(false);
    g_dac_out = SPK_DacInit(dev_bmp, bits16, freq, SPK_DrvEvent);
    if (g_dac_out == NULL)
        return -1;
    xos_event_create(&spksta, SPK_ALL_STATES, 0);
    xos_event_set(&spksta, SPK_IDLE_STATE);
    xos_event_clear(&spksta, SPK_PA_CTRL_EVT);
    xos_sem_create(&stop_done_sem, 0, 0);
    xos_sem_create(&spk_sem, 0, 1);
    return 0;
}

int32_t SPK_Enable(void)
{
    return 0;
}

static int32_t SPK_AsyncSend(uint8_t dev_bmp, const void *data, uint32_t len, bool pending)
{
    int32_t ret = 0;
    ret = DAC_Send(g_dac_out, data, len, dev_bmp, DAC_TX_FLAG_START_NOW);
    return 0;
}

static int32_t SPK_GetAudioFormat(AF_AudioFormat *out)
{
    out->channelCount = 1;
    out->pcmFormat = AF_AUDIOFORMAT_PCMFORMAT_16;
    return 0;
}

int32_t SPK_GetSampleRate(void)
{
    return AF_AUDIOFORMAT_SAMPLERATE_16K;
}

int32_t SPK_Controll(uint8_t dev_bmp, uint8_t bits16, uint32_t freq)
{
    int32_t SR_reg_val, OSR_reg_val;

    xos_event_wait_any(&spksta, SPK_IDLE_STATE);
    switch (freq)
    {
    case 8000:
        SR_reg_val = CSK_DAC_SR_8KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 12000:
        SR_reg_val = CSK_DAC_SR_12KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 16000:
        SR_reg_val = CSK_DAC_SR_16KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 24000:
        SR_reg_val = CSK_DAC_SR_24KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 32000:
        SR_reg_val = CSK_DAC_SR_32KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    case 48000:
        SR_reg_val = CSK_DAC_SR_48KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    case 96000:
        SR_reg_val = CSK_DAC_SR_96KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    case 11025:
        SR_reg_val = CSK_DAC_SR_11P025KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 22050:
        SR_reg_val = CSK_DAC_SR_22P05KHZ;
        OSR_reg_val = CSK_DAC_OSR_250;
        break;
    case 44100:
        SR_reg_val = CSK_DAC_SR_44P1KHZ;
        OSR_reg_val = CSK_DAC_OSR_125;
        break;
    default:
        CLOGE("%s: CANNOT support sample rate: %d", __func__, freq);
        return -1;
    }

    // Get DAC device group
    void *dac_grp = DAC01();
    if (dac_grp == NULL)
        return -1;

    int iret = DAC_Control(dac_grp, SR_reg_val | OSR_reg_val, 0);

    if (iret != CSK_DRIVER_OK)
    {
        CLOGE("SPK:DAC_Control reset samplerate  failed !iret=%d", iret);
        return -1;
    }
    CLOGD("SPK set the sample rate %d OK!", freq);
    return CSK_DRIVER_OK;
}

static int32_t SPK_Mute(void)
{
    int32_t ret = DAC_SetMute(g_dac_out, 1, CH_BMP_LEFT);
    ASSERT(ret == 0, "DAC_SetMute(%d)", ret);
    return 0;
}

static int32_t SPK_Unmute(void)
{
    int32_t ret = DAC_SetMute(g_dac_out, 0, CH_BMP_LEFT);
    ASSERT(ret == 0, "DAC_SetMute(%d)", ret);
    return 0;
}

static int32_t SPK_Start(void)
{
    xos_sem_get(&spk_sem);
    SPK_PaCtrl(true);
    xos_event_clear_and_set(&spksta, SPK_IDLE_STATE, SPK_RUNNING_STATE);
    xos_sem_put(&spk_sem);

    dac_mgr.pos = 0;
    dac_mgr.buf = (fifo_block_dac_t *)&dac_fifo[0];
    memset(dac_fifo, 0, sizeof(dac_fifo));

    for(int i = 1; i < DAC_QUEUE_SIZE; i++){
        fifo_block_dac_t *addr = dac_mgr.buf + i;
        if(!xos_msgq_full(dac_play_queue)){
            xos_msgq_put(dac_play_queue, (void *)&addr);
        }
    }

    // DAC_Send(g_dac_out, (uint32_t *)zerobuff, samplecnt, dac_channel, DAC_TX_FLAG_START_NOW);
    return 0;
}

static int32_t SPK_Stop(void)
{
    xos_sem_get(&spk_sem);
    xos_event_clear_and_set(&spksta, SPK_RUNNING_STATE, SPK_REQUEST_STOP_STATE);

    xos_sem_get(&stop_done_sem);
    xos_event_clear_and_set(&spksta, SPK_REQUEST_STOP_STATE, SPK_IDLE_STATE);
    xos_sem_put(&spk_sem);
    SPK_PaCtrl(false);

    char *addr;
    while (!xos_msgq_empty(dac_play_queue))
    {
        int ret = xos_msgq_get(dac_play_queue, (void *)&addr);
        if (XOS_OK != ret)
        {
            CLOGE("assert, %s, line:%d", __FUNCTION__, __LINE__);
        }
    }

    return 0;
}

int32_t get_pcm_freq_int32(pcm_samplerate_e val)
{
    int32_t freq;
    switch (val)
    {
    case samplerate_16000:
        freq = 16000;
        break;
    case samplerate_32000:
        freq = 32000;
        break;
    case samplerate_48000:
        freq = 48000;
        break;
    default:
        CLOGE("the freq_enum [%d]  not support now!", val);
        freq = -1;
        break;
    }
    return freq;
}

int spk_set_play_audio_callback(play_audio_callback_t callback, void *usr_data)
{
    int ret = 0;

    if (callback == NULL) {
        return -1;
    }

    m_play_audio_cb = callback;
    m_play_audio_cb_usr_data = usr_data;
    return ret;
}

int spk_remove_play_audio_callback(void)
{
    int ret = 0;

    m_play_audio_cb = NULL;
    m_play_audio_cb_usr_data = NULL;
    return ret;
}

//TODO：临时代码，目前默认每帧音频640字节
uint8_t first_audio_buf[640 * 2];
int send_audio_to_playqueue(uint32_t *audio_src, uint32_t len)
{
    if(dac_init_flag == 0){
        CLOGE("dac play not initialized");
        return 0;
    }

    if(dac_start_flag == 0){
        CLOGI("send_audio_to_playqueue first");
        dac_start_flag = 1;
        // dac_play_start();
        memcpy((uint8_t *)first_audio_buf, (uint8_t *)audio_src, bytesperframe);
        for(int i = 0; i < bytesperframe/(BYTESPERSAMPLE * PLAY_CHANNELS); i++){
            *((uint16_t *)first_audio_buf + i * 2 + 1) = 0;
        }

        DAC_Send(g_dac_out, (uint32_t *)first_audio_buf, 320, dac_channel, DAC_TX_FLAG_START_NOW);
        //gpio_test();
        return 0;
    }

    int ret = XOS_ERR_LAST_;
    char *addr = NULL;

    ret = xos_msgq_get(dac_play_queue, (void *)&addr);
    if(XOS_OK != ret){
        CLOGE("xos_msgq_get dac_play_queue failed: %d", ret);
    }else{
        memcpy((uint8_t *)addr, (uint8_t *)audio_src, bytesperframe);
        for(int i = 0; i < bytesperframe/(BYTESPERSAMPLE * PLAY_CHANNELS); i++){
            *((uint16_t *)addr + i * 2 + 1) = 0;
        }
    }

    return ret;
}

static void set_play_frame_lenth(uint32_t freq)
{

    switch (freq)
    {
    case 16000:
        bytesperframe = SAMPLECOUNT_16k * BYTESPERSAMPLE * PLAY_CHANNELS;
        break;
    case 32000:
        bytesperframe = SAMPLECOUNT_32k * BYTESPERSAMPLE * PLAY_CHANNELS;
        break;
    case 48000:
        bytesperframe = SAMPLECOUNT_48k * BYTESPERSAMPLE * PLAY_CHANNELS;
        break;
    default:
        CLOGE("%s: unsupport  %d samplerate!", __FUNCTION__, freq);
        assert(0);
    };

    samplecnt = bytesperframe >> 1;
}

uint8_t dac_play_init(void)
{
    if(dac_init_flag == 1){
        return 0;
    }

    SPK_Init(DAC_BMP_STEREO, USE_16BITS, curr_freq);
    set_play_frame_lenth(curr_freq);
    xos_msgq_create(dac_play_queue, DAC_QUEUE_SIZE - 1, sizeof(char *), 0);

    dac_mgr.queue = dac_play_queue;

    CLOGI("samplecnt: %d, dac_channel: 0x%x", samplecnt, dac_channel);

    dac_init_flag = 1;
    return 0;
}

uint8_t dac_play_Controll(uint8_t freq, uint8_t channls, uint8_t bits16)
{
    if(dac_init_flag == 0){
        CLOGE("dac play not initialized");
        return 0;
    }

    int32_t freq_32 = get_pcm_freq_int32(freq);

    if (freq_32 < 0)
    {
        CLOGE("%s: the freq %d is wrong!!! ", __FUNCTION__, freq_32);
        return 1;
    }

    if (curr_freq != freq_32)
    {
        int ret = SPK_Controll(DAC_BMP_LEFT, USE_16BITS, freq_32);
        if (ret)
        {
            CLOGE("dac_play_Controll failed ret=%d", ret);
            return 1;
        }
        curr_freq = freq_32;
        set_play_frame_lenth(freq_32);
    }

    // CLOGI("dac_play_Controll curr_freq=%d,bytesperframe=%d", curr_freq, bytesperframe);
    return 0;
}

uint8_t dac_play_start(void)
{
    if(dac_init_flag == 0){
        CLOGE("dac play not initialized");
        return 0;
    }
    CLOGI("dac_play_start");
    return SPK_Start();
}

uint8_t dac_play_stop(void)
{
    if(dac_init_flag == 0){
        CLOGE("dac play not initialized");
        return 0;
    }

    dac_start_flag = 0;

    return SPK_Stop();
}

uint8_t dac_play_resume(void)
{
    return 0;
}

uint8_t dac_play_suspend(void)
{
    return 0;
}

void dac_play_set_volumn(uint8_t volumn)
{
    if(dac_init_flag == 0){
        CLOGE("dac play not initialized");
        return;
    }

    void *dac_grp = DAC01();
    if (volumn == 0) {
        DAC_SetMute(dac_grp, DAC_BMP_STEREO, CH_BMP_STEREO);
        return;
    } else {
        DAC_SetMute(dac_grp, 0, CH_BMP_STEREO);
    }
    uint32_t vol_flag = DAC_VOL_FLAG_A_RIGHT | DAC_VOL_FLAG_A_LEFT | DAC_VOL_FLAG_D_RIGHT | DAC_VOL_FLAG_D_LEFT;
    DAC_SetVolume(dac_grp, DAC_GAIN_A_VAL(volumn * 3 -24) | (DAC_GAIN_A_VAL(volumn * 3 - 24) << 16),
                            DAC_GAIN_D_VAL(0) | (DAC_GAIN_D_VAL(0) << 16), vol_flag);
}
