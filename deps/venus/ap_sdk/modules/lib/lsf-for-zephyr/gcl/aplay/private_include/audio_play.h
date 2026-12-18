#ifndef __AUDIO_PLAY_H
#define __AUDIO_PLAY_H

#include "task_play.h"


typedef enum
{
    pcm_process_nothing = 0,
    pcm_mix_only = 1,
    pcm_resample_only = 2,
    pcm_mix_resample = 3
} pcm_formate_process_e;

typedef struct
{
    uint8_t in_samprate_e;             //原始的采样率枚举变量型
    uint8_t out_samprate_e;            //处理后的采样率枚举变量型
    uint8_t channels;                  //单声道(1)，双声道(2)
    uint8_t bits;                      //位深，一般是16bit. 16bit(1)
    uint8_t resample_scale;            //重采样后，数据增多的倍数
    int in_samprate_int;               //原始采样率数值
    int out_samprate_int;              //采样后的采样率数值
    int trigger_lvl;                   //一帧音频的bytes大小
    void *local_buff;                  //原始音频或者音量改变后数据存放
    void *mix_buff;                    //混音后数据存放
    void *resample_buff;               //重采样后数据存放
    ResampleContext *resample_hdl;     //重采样句柄
    VolumeContext *volume_control_hdl; //音量调节句柄
    pcm_formate_process_e pcm_proc;
} pcm_proc_t;

void play_init(void);
void play_uninit(void);
int play_module_config(pcm_samplerate_e samplrate, pcm_mode_e channels, pcm_bitwidth_e bitswidth, int wait_timeout);
int play_module_start(int wait_timeout);
int play_module_stop(int wait_timeout);
int play_module_suspend(int wait_timeout);
int play_module_resume(int wait_timeout);
void play_set_pcm_volume(int vol);
//获取buf剩余大小是否满足
int is_pcmdata_buf_enough(int32_t size);
int send_pcmdata_to_play_noringbuff(void *buff, int32_t size);
int send_pcmdata_to_play(void *buff, int32_t size, int wait_ms);

#endif