#ifndef __TASK_PLAY_H__
#define __TASK_PLAY_H__

#include "pcm_resample.h"
#include "volume.h"
#include "play_ring_buffer.h"
// #include "sdkinc.h"
#include "urpc_api.h"

#ifndef URPC_PACKED
#define URPC_PACKED             __attribute__((packed))
#endif
#define SAMPLECOUNT_16k (160) // 10ms
#define SAMPLECOUNT_24k (240) // 10ms
#define SAMPLECOUNT_32k (320) // 10ms
#define SAMPLECOUNT_48k (480) // 10ms
#define USE_16BITS (1)
#define BYTESPERSAMPLE (2) // 2bytes per sample

#define AP2CP_CMD_TIMEOUT (80) // ap2cp 核间通信等待时间
#define RINGBUFF_TIMEOUT (200)
#define PCM_SEND_MAX_BYTES (1600) //发送给play module的pcm音频如果需要混音、重采样处理，则最大不能超过1600个字节

#define FETCH_PLAY_STATUS (-1)

typedef enum
{
    pcm_mono = 1,
    pcm_stereo = 2
} pcm_mode_e;

typedef enum
{
    samplerate_11025 = 0,
    samplerate_16000,
    samplerate_22050,
    samplerate_24000,
    samplerate_32000,
    samplerate_44100,
    samplerate_48000
} pcm_samplerate_e;

typedef enum
{
    pcm_16bits = 1,
    pcm_32bits = 2
} pcm_bitwidth_e;

enum
{
    playmodule_OK = 0,
    playmodule_wrong_para = -1,
    playmodule_wrong_status = -2,
    playmodule_play_cmd_timeout = -3,
    playmodule_ap2cp_cmd_timeout = -4,
    playmodule_ap2cp_cmd_exec_failed = -5,
    playmodule_resample_init_failed = -6,
    playmodule_mix_failed = -7,
    playmodule_resample_failed = -8,
};

typedef enum
{
    play_state_fetchinit = FETCH_PLAY_STATUS,
    play_state_idle = 0,
    play_state_configed,
    play_state_running,
    play_state_suspend,
    play_state_resume, //是否需要？？？
    play_state_count
} play_status_e;

typedef enum
{
    play_cmd_config,
    play_cmd_start,
    play_cmd_resume,
    play_cmd_suspend,
    play_cmd_stop,
    play_cmd_count,
    play_cmd_set_dac_volume,
} play_cmd_msg_e;

typedef struct
{
    int32_t trigger_lvl;
    uint8_t channels;
    uint8_t bits;
    uint8_t freq;
} URPC_PACKED play_config_para_t;

typedef union
{
    play_config_para_t para;
    uint8_t data[12];
} URPC_PACKED play_cmd_frame_t;

typedef struct
{
    play_cmd_msg_e msg;
    play_cmd_frame_t frame;
} play_cmd_msg_t;

// δV = 10 ^ (δdB / 20)
//	<dB>	<V(Q10)>	<dB>	<V(Q10)>
// -20dB: 0.100(102);	-9dB: 0.355( 364);
// -19dB: 0.112(115);	-8dB: 0.398( 408);
// -18dB: 0.126(129);	-7dB: 0.447( 458);
// -17dB: 0.141(144);	-6dB: 0.501( 513);
// -16dB: 0.158(162);	-5dB: 0.562( 575);
// -15dB: 0.178(182);	-4dB: 0.631( 646);
// -14dB: 0.200(205);	-3dB: 0.708( 725);
// -13dB: 0.224(229);	-2dB: 0.794( 813);
// -12dB: 0.251(257);	-1dB: 0.891( 912);
// -11dB: 0.282(289);	0dB: 1.000(1024);
// -10dB: 0.316(324);
typedef enum
{
    e_volume_history_flag = -1,
    e_volume_minus_15db = 0,
    e_volume_minus_14db = 1,
    e_volume_minus_13db = 2,
    e_volume_minus_12db = 3,
    e_volume_minus_11db = 4,
    e_volume_minus_10db = 5,
    e_volume_minus_9db = 6,
    e_volume_minus_8db = 7,
    e_volume_minus_7db = 8,
    e_volume_minus_6db = 9,
    e_volume_minus_5db = 10,
    e_volume_minus_4db = 11,
    e_volume_minus_3db = 12,
    e_volume_minus_2db = 13,
    e_volume_minus_1db = 14,
    e_volume_0db = 15,
    e_volume_count
} volume_e;

typedef enum
{
    e_sound_welcome = 0,
    e_sound_wakeup = 1,
    e_sound_pwr_off = 2,
    e_sound_degree_16_1 = 3,
    e_sound_degree_16_2 = 4,
    e_sound_degree_17_1 = 5,
    e_sound_degree_17_2 = 6,
    e_sound_degree_18_1 = 7,
    e_sound_degree_18_2 = 8,
    e_sound_degree_19_1 = 9,
    e_sound_degree_19_2 = 10,
    e_sound_degree_20 = 11,
    e_sound_degree_21 = 12,
    e_sound_degree_22 = 13,
    e_sound_degree_23 = 14,
    e_sound_degree_24 = 15,
    e_sound_degree_25 = 16,
    e_sound_degree_26 = 17,
    e_sound_degree_27 = 18,
    e_sound_degree_28 = 19,
    e_sound_degree_29 = 20,
    e_sound_degree_30 = 21,
    e_sound_degree_31 = 22,
    e_sound_degree_32 = 23,
    e_sound_mode_cool = 24,
    e_sound_mode_humid = 25,
    e_sound_mode_wind = 26,
    e_sound_mode_hot = 27,
    e_sound_speed_high = 28,
    e_sound_speed_mid = 29,
    e_sound_speed_low = 30,
    e_sound_speed_inc = 31,
    e_sound_speed_max = 32,
    e_sound_speed_dec = 33,
    e_sound_speed_min = 34,
    e_sound_speed_mute = 35,
    e_sound_speed_auto = 36,
    e_sound_wind_lr_on = 37,
    e_sound_wind_lr_off = 38,
    e_sound_wind_ud_on = 39,
    e_sound_wind_ud_off = 40,
    e_sound_wind_lrud_on = 41,
    e_sound_wind_lrud_off = 42,
    e_sound_sleep_on_1 = 43,
    e_sound_sleep_on_2 = 44,
    e_sound_sleep_off = 45,
    e_sound_vol_inc = 46,
    e_sound_vol_max = 47,
    e_sound_vol_dec = 48,
    e_sound_vol_min = 49,
    e_sound_voice_off = 50,
    e_sound_humid_on = 51,
    e_sound_humid_off = 52,
    e_sound_disp_on = 53,
    e_sound_disp_off = 54,
    e_sound_psave_on = 55,
    e_sound_psave_off = 56,
    e_sound_need_pwr_on = 57,
    e_sound_invalid = 58,
    e_sound_count
} sound_type_e;

void play_proc_task(void *p1, void *p2, void *p3);
play_status_e play_status(play_status_e new);
void send_msg_to_play(play_cmd_msg_e msg_id, void *frame);
int play_cmd_exec_result(int wait_timeout);
void *play_get_ringbuff(void);
void play_ap2cp_cmd_respone(void *rlt);
void play_stream_init(void);
void *Play_Producer_AcquireFrame(void);
void Play_Producer_ReleaseFrame(void *frame);
bool is_play_end(void);
void set_play_end_callback(void *callback);

#define PLAY_MODULE_RINGBUFF_EMPTY (0x1 << 0)            ///< RINGBUFF EMPTY
#define PLAY_MODULE_RINGBUFF_UNDERLOW (0x1 << 1)         ///< RINGBUFF 中字节数少于两帧
#define PLAY_MODULE_AP2CP_FRAME_SEND_COMPLETE (0x1 << 2) ///< ap2cp一帧数据发送完成

typedef void (*PLAY_MODULE_RINGBUFF_STATUS_CALLBACK_F)(int a_len, uint32_t event);
void play_ringbuff_status_cb_register(PLAY_MODULE_RINGBUFF_STATUS_CALLBACK_F cb_func);

#endif
