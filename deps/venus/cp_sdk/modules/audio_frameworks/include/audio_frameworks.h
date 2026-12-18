/*
 * Project:      audio frameworks
 */

#ifndef __AUDIO_FRAMEWORKS_H
#define __AUDIO_FRAMEWORKS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

struct AF_EchoSample {
    uint16_t ch0;
    uint16_t ch1;
} __attribute__((packed));

#define AF_AUDIOFORMAT_PCMFORMAT_16 0
#define AF_AUDIOFORMAT_PCMFORMAT_32 1

typedef struct _tag_AudioFormat
{
    int channelCount; // 1/2/3/4/5/6/...
    int pcmFormat; // 16bit/32bit
} AF_AudioFormat;

#define AF_ECHOTYPE_SOFTWARE 0
#define AF_ECHOTYPE_HARDWARE 1

typedef struct _AF_AudioInDevice_tag AF_AudioInDevice;
typedef struct _AF_AudioOutDevice_tag AF_AudioOutDevice;

typedef struct _tag_AudioFrameworksConfig
{
    AF_AudioInDevice *audioInDevice;
    AF_AudioOutDevice *audioOutDevice;

    AF_AudioFormat audioInFormat;
    AF_AudioFormat audioOutFormat;

    int echoType; // hardware/software

    void *inStreamBuf;
    void *echoStreamBuf;

    void *outStreamBuf;

    void *waveOut_Buf;
    void *waveIn_Buf_Audio;
    void *waveIn_Buf_Echo;

    void *resampleSwapBuf;
} AF_AudioFrameworksConfig;

#define AF_SAMPLE_RATE_16K 0
#define AF_SAMPLE_RATE_48K 1

#define AF_IN_BUF_FRAME_COUNT  7
#define AF_OUT_BUF_FRAME_COUNT  4

#define AF_ECHO_CELL_SIZE       2
#define AF_ECHO_CHANNEL_COUNT   1
#define AF_ECHO_BUF_FRAME_COUNT  (AF_IN_BUF_FRAME_COUNT + 2)

#define AF_WAVEIN_ECHO_CHANNEL_COUNT   2

#define AF_AUDIOFORMAT_PCMFORMAT_16_SIZE    2
#define AF_AUDIOFORMAT_PCMFORMAT_32_SIZE    4

#define AF_SAMPLE_RATE_16K_FRAME_SIZE 160
#define AF_SAMPLE_RATE_48K_FRAME_SIZE 480

enum{
    AF_1_CHANNEL = 1,
    AF_2_CHANNEL,
    AF_3_CHANNEL,
    AF_4_CHANNEL,
    AF_5_CHANNEL,
    AF_6_CHANNEL,
};
#define AF_STATIC_DECLARE_CONFIG(configVarName,  \
                        inDevice, inSampleRate, inCellFormat, inChannelCount, \
                        outDevice, outSampleRate, outCellFormat, outChannelCount, \
                        echoType)   \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_inBuf[inCellFormat##_SIZE * inChannelCount * inSampleRate##_FRAME_SIZE * AF_IN_BUF_FRAME_COUNT];  \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_echoBuf[ AF_ECHO_CELL_SIZE * AF_ECHO_CHANNEL_COUNT * outSampleRate##_FRAME_SIZE * AF_ECHO_BUF_FRAME_COUNT];    \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_outBuf[outCellFormat##_SIZE * outChannelCount * outSampleRate##_FRAME_SIZE * AF_OUT_BUF_FRAME_COUNT];  \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_waveOutBuf[outCellFormat##_SIZE * outChannelCount * outSampleRate##_FRAME_SIZE];  \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_waveInBuf_Audio[inCellFormat##_SIZE * inChannelCount * inSampleRate##_FRAME_SIZE];  \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_waveInBuf_Echo[AF_ECHO_CELL_SIZE * AF_WAVEIN_ECHO_CHANNEL_COUNT * inSampleRate##_FRAME_SIZE];  \
__attribute__((section (".sharedmem.bss"), aligned(32)))    \
static uint8_t configVarName##_resampleSwapBuf[AF_ECHO_CELL_SIZE * AF_ECHO_CHANNEL_COUNT * inSampleRate##_FRAME_SIZE];  \
    \
AF_AudioFrameworksConfig configVarName = {  \
    &inDevice, \
    &outDevice, \
    {inChannelCount, inCellFormat},   \
    {outChannelCount, outCellFormat},   \
    echoType,   \
    configVarName##_inBuf,   \
    configVarName##_echoBuf,     \
    configVarName##_outBuf,   \
    configVarName##_waveOutBuf,    \
    configVarName##_waveInBuf_Audio,  \
    configVarName##_waveInBuf_Echo, \
    configVarName##_resampleSwapBuf, \
};
// TODO: 带上buf size in bytes


void AF_Init(const AF_AudioFrameworksConfig *config);

// 真正开始数据流
int AF_Run(void);

// 一直等到指定sample数
int AF_WaveIn( const void *audioBlock,
                const void *echoBlock,
                int in_sampleCount);

int AF_WaveOut_Start(void);

int AF_WaveOut(const uint32_t *music_pcm, const int in_sampleCount);

int AF_WaveOut_End(void);

#endif /* __AUDIO_FRAMEWORKS_H */
