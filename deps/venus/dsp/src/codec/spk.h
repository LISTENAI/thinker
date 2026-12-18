#ifndef __CSK_SPK_APPLICATION_HEADER__
#define __CSK_SPK_APPLICATION_HEADER__

#include "stdint.h"
#include <xos.h>

#define SAMPLECOUNT_16k (160) // 10ms
#define SAMPLECOUNT_32k (320) // 10ms
#define SAMPLECOUNT_48k (480) // 10ms
#define USE_16BITS (1)
#define BYTESPERSAMPLE (2) // 2bytes per sample
#define DAC_PLAY_FRAMES (6)

#define PLAY_CHANNELS (2)

#ifndef BITS
#define BITS(HB,LB)			    ((2<<(HB))-(1<<(LB)))
#endif

#ifndef BIT
#define BIT(x)                 (1<<x)
#endif

#define SPK_IDLE_STATE          BIT(0)
#define SPK_RUNNING_STATE       BIT(1)
#define SPK_REQUEST_STOP_STATE  BIT(2)
#define SPK_ALL_STATES          BITS(0,2)
#define SPK_PA_CTRL_EVT         BIT(3)

#define SPK_PA_TIME_US  (xos_usecs_to_cycles(10))

#define DAC_QUEUE_SIZE      (DAC_PLAY_FRAMES)
#define MAX_SAMPLES (SAMPLECOUNT_48k) // 10ms
#define MAX_CHANNEL_NUM (2) // 2 channels
typedef uint16_t fifo_block_dac_t[MAX_CHANNEL_NUM * MAX_SAMPLES];

typedef struct {
	XosMsgQueue	*queue;
	fifo_block_dac_t *buf;
	uint32_t	  cnt;
	uint32_t	  pos;
} fifo_dac_t;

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

typedef void (*play_audio_callback_t)(uint8_t *audio_src, uint32_t len, void *usr_data);

uint8_t dac_play_init(void);
int send_audio_to_playqueue(uint32_t *audio_src, uint32_t len);
int spk_set_play_audio_callback(play_audio_callback_t callback, void *usr_data);
int spk_remove_play_audio_callback(void);

uint8_t dac_play_Controll(uint8_t freq, uint8_t channls, uint8_t bits16);
uint8_t dac_play_start(void);
uint8_t dac_play_stop(void);
uint8_t dac_play_resume(void);
uint8_t dac_play_suspend(void);
void dac_play_set_volumn(uint8_t volumn);

#endif
