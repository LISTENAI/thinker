/*
 * Project:      audio stream frameworks
 */

#ifndef __AUDIO_STREAM_H
#define __AUDIO_STREAM_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "common.h"

struct AudioStream;

typedef struct AudioStream* AudioStreamHandle;


typedef struct _tag_AudioStreamConfig
{
    int cellSize; // in bytes
    int channelCount;
    int sampleCountPerFrame;
    int frameCount_In;
    int frameCount_Out;

    int frameCount_InternalBuf;
} AudioStreamConfig;

AudioStreamHandle AudioStream_ctor(const AudioStreamConfig *config, const void *pcmBuffer, int pcmBufferLen);

// 按 frame------------------------------------------------------------

// 按frame
bool AudioStream_is_writeable(AudioStreamHandle h);

// 按frame
// uint8_t frame_buf[inFrameCount*SamplesPerFrame]
// stampOffset      in samples
int AudioStream_insert_inframe(AudioStreamHandle h, const void *frameBuf);

int AudioStream_Producer_AcquireFrame(AudioStreamHandle h, void **out_frame);

// in_frame供调试校验，等于head
int AudioStream_Producer_ReleaseFrame(AudioStreamHandle h, void *in_frame);

// 按 1 frame ------------------------------------------------------------

// 1: ==当前帧界； 2：<= 下个帧界；3：> 下个帧界
enum {
    AUDIOSTREAM_EQ_CUR_FRAMEEDGE = 1,
    AUDIOSTREAM_LE_NEXT_FRAMEEDGE,
    AUDIOSTREAM_GT_NEXT_FRAMEEDGE
};
int AudioStream_Consumer_CheckTailAgainstFrame(AudioStreamHandle h);

// TODO: 支持连续acqire? 似乎目前没这场景
int AudioStream_Consumer_AcquireFrame(AudioStreamHandle h,
                                    void **out_frameBuf);

int AudioStream_Consumer_ReleaseFrame(AudioStreamHandle h, void *in_buffer);

// race condition: 修改了 W.tail
/// TODO: 要参数volatile?
int AudioStream_Consumer_ForceAcquireFrame(AudioStreamHandle h,
                                    void **out_frameBuf, int *out_gap_SampleCount);

//------------------------------------------------------------

// (非连续)可用空间的大小, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Producer_AvailSlotCount(AudioStreamHandle self);

// 可能返回非连续buffer，用两个指针表示, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Producer_AcquireBuffer(AudioStreamHandle self, int in_SampleCount,
    volatile void **out_buffer, int *out_buffer_SampleCount,
    volatile void **out_wrap_buffer, int *out_wrap_buffer_SampleCount);

// 释放buffer，可能不连续。按sample[c0, c1, c2...]计数
int32_t
AudioStream_Producer_ReleaseBuffer(AudioStreamHandle self, int in_SampleCount, void *in_buffer);

// ------------------------------------------------------------

// (非连续)可用空间的大小, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Consumer_AvailSlotCount(AudioStreamHandle self);

// 可能返回非连续buffer，用两个指针表示, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Consumer_AcquireBuffer(AudioStreamHandle self, int in_SampleCount,
    volatile void **out_buffer, int *out_buffer_SampleCount,
    volatile void **out_wrap_buffer, int *out_wrap_buffer_SampleCount);

// 释放buffer，可能不连续。按sample[c0, c1, c2...]计数
int32_t
AudioStream_Consumer_ReleaseBuffer(AudioStreamHandle self, int in_SampleCount, void *in_buffer);

// ------------------------------------------------------------

int AudioStream_dtor(AudioStreamHandle h);

#endif /* __AUDIO_STREAM_H */
