/*
 * Project:      audio stream frameworks
 */
#include "audio_stream.h"
#include "app_utils.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include <xtensa/xos.h>
#include <xtensa/xos_log.h>

enum {
    Consumer_waitFrame_Get = 1000,
    Consumer_waitFrame_Put,
    Consumer_releaseFrame_TryGet,
    DataFramesIncrement_handler_Put,

    Consumer_isEmpty,
    Consumer_acquireFrame,

    Producer_isFull = 2000,
    Producer_waitFrame_Take,
    Producer_waitFrame_Give,
    Producer_acquireFrame,
    Producer_releaseFrame_Take,
    EmptyFramesIncrement_push_responser_Give,

    ScanDevice_ISR_Entry = 3000,
    ScanDevice_ISR_Exit,
    ScanDevice_ISR_IsStopping,

    ScanDevice_stop_Entry,
    ScanDevice_stop_Exit,

    ScanDevice_start_Entry,
    ScanDevice_start_Exit,

    AudioStream_Producer_acquireFrame,
    AudioStream_Producer_releaseFrame,
    AudioStream_Consumer_acquireFrame,
    AudioStream_Consumer_releaseFrame,
};

//------------------------------------------------------------
#define MACROS_TO_INLINES
#define STATIC_INLINE static inline
typedef int BOOL;
#define TRUE 1
#define FALSE 0
typedef int FIFO_SIZE_T;                // optional: some signed type
#define FIFO_T AudioStreamFifo          // optional, name of queue type
typedef uint8_t FIFO_CELL_T;           // true unit in fifo = byte
// #define FIFO_NO_DS
#include "fifo.h"
//------------------------------------------------------------

#define INSIDE( m, x, M) ((m <= x) && (x < M))

struct AudioStream {
    AudioStreamFifo fifo;
    int frameCount_InternalBuf;

    int cellSize;
    int channelCount;

    int sampleCountPerFrame;
    int frameCount_In;
    int frameCount_Out;

    // private
    int in_sampleCount; // frameCount_In * sampleCountPerFrame
    int out_sampleCount; // frameCount_Out * sampleCountPerFrame

    int fifoUnitCountPerSample;
    int fifoUnitCountPerFrame;
    int fifoUnitCount_2Frames;

    int in_fifoUnitCount;
    int out_fifoUnitCount;
};

static int s_instanceTag = 0;

static struct AudioStream AudioStream_Instance0;
static struct AudioStream AudioStream_Instance1;
static struct AudioStream AudioStream_Instance2;

// usb_demo需要增加两个对象
static struct AudioStream AudioStream_Instance3;
static struct AudioStream AudioStream_Instance4;

static AudioStreamHandle AudioStream_newInstance(void)
{
    if (s_instanceTag == 0) {
        s_instanceTag++;
        return &AudioStream_Instance0;
    } else if (s_instanceTag == 1) {
        s_instanceTag++;
        return &AudioStream_Instance1;
    } else if (s_instanceTag == 2) {
        s_instanceTag++;
        return &AudioStream_Instance2;
    } else if (s_instanceTag == 3) {
        s_instanceTag++;
        return &AudioStream_Instance3;
    } else if (s_instanceTag == 4) {
        s_instanceTag++;
        return &AudioStream_Instance4;
    }

    return NULL;
}

// TODO: 所有函数加assert

AudioStreamHandle AudioStream_ctor(const AudioStreamConfig *config,
        const void *pcmBuffer, int pcmBufferLen)
{
    // TODO: 隐含了ringbuf必须为frame整数倍? 参数检查?

    AudioStreamHandle handle = AudioStream_newInstance();
    if (handle == NULL) return NULL;

    int fifoUnitCount = pcmBufferLen / sizeof(FIFO_CELL_T);
    fifo_init(&(handle->fifo), (FIFO_CELL_T *) pcmBuffer, fifoUnitCount);

    handle->cellSize = config->cellSize;
    handle->channelCount = config->channelCount;

    handle->sampleCountPerFrame = config->sampleCountPerFrame;
    handle->frameCount_InternalBuf = config->frameCount_InternalBuf;

    handle->frameCount_In = config->frameCount_In;
    handle->frameCount_Out = config->frameCount_Out;

    handle->in_sampleCount = handle->frameCount_In * handle->sampleCountPerFrame;
    handle->out_sampleCount = handle->frameCount_Out * handle->sampleCountPerFrame;

    handle->fifoUnitCountPerSample = handle->channelCount * handle->cellSize / sizeof(FIFO_CELL_T);
    handle->fifoUnitCountPerFrame = handle->sampleCountPerFrame * handle->fifoUnitCountPerSample;
    handle->fifoUnitCount_2Frames = 2 * (handle->fifoUnitCountPerFrame);

    handle->in_fifoUnitCount = handle->in_sampleCount * handle->fifoUnitCountPerSample;
    handle->out_fifoUnitCount = handle->out_sampleCount * handle->fifoUnitCountPerSample;

    return handle;
}

bool AudioStream_is_writeable(AudioStreamHandle h)
{
    // TODO: 隐含了ringbuf必须为frame整数倍?
    int nContEmptySlots = fifo_lavail(&(h->fifo));

    if (nContEmptySlots >= (h->in_fifoUnitCount)) {
        return true;
    }
    return false;
}

// uint8_t frame_buf[inFrameCount*SamplesPerFrame]
// stampOffset      in samples
int AudioStream_insert_inframe(AudioStreamHandle h,
                                const void *frameBuf)
{
    FIFO_T *q = &(h->fifo);

    // rotate fifo
    fifo_ins_blk( q, (FIFO_CELL_T *)frameBuf, h->in_fifoUnitCount);

    return AF_OK;
}

int
AudioStream_Producer_AcquireFrame(AudioStreamHandle h, void **out_frame)
{
    // 不要求 ringbuf size 必须为frame整数倍
    FIFO_T *q = &(h->fifo);

    // 还是改为老版本的逻辑, 否则无法与acquire buffer一起用, 测试用例麻烦
    int availContUnits = fifo_lavail(q);
    int nAvailEmptyFifoUnit = fifo_avail(q);

    if (availContUnits < (h->fifoUnitCountPerFrame)) {
        return AF_ERROR;
    }

    *out_frame = (void *) q->tail.l;

    xos_log_write(AudioStream_Producer_acquireFrame,
              (uint32_t) availContUnits/(h->in_fifoUnitCount),
              (uint32_t) nAvailEmptyFifoUnit/(h->in_fifoUnitCount));

    return AF_OK;
}

// in_frame供调试校验，等于head
int
AudioStream_Producer_ReleaseFrame(AudioStreamHandle h, void *in_frame)
{
    // TODO: check params
    FIFO_T *q = &(h->fifo);

    // 如果in_buffer不是tail.l, 则race condition发生了, APP_ASSERT
    APP_ASSERT(in_frame == q->tail.l); // l that they do own!!!

    int requestedUnits = h->fifoUnitCountPerFrame;
    fifo_swallow_slots (q, requestedUnits);

    xos_log_write(AudioStream_Producer_releaseFrame, 0, 0);

    return 0;
}

int AudioStream_dtor(AudioStreamHandle h)
{
    s_instanceTag--;
    return AF_OK;
}

// ------------------------------------------------------------

int AudioStream_Consumer_CheckTailAgainstFrame(AudioStreamHandle h)
{
    // TODO: 隐含了frame 3个起? 若2个呢?
    // 当前帧界:head + framesize
    // 下个帧界:head + 2*framesize

    FIFO_T *q = &(h->fifo);

    // 带wrap的减法
    // tail.r that they do not own!!!
    int gapFifoUnits = (q->tail.r) - (q->head.l);
    if (gapFifoUnits < 0) {
        gapFifoUnits += (q->size);
    }

    // 最经常路径, 快速结束
    if (gapFifoUnits > h->fifoUnitCount_2Frames) {
        // > 下个帧界    tail - head > 2framesize
        return AUDIOSTREAM_GT_NEXT_FRAMEEDGE;
    }

    if (gapFifoUnits == h->fifoUnitCountPerFrame) {
        // == 当前帧界
        return AUDIOSTREAM_EQ_CUR_FRAMEEDGE;
    } else if (gapFifoUnits <= h->fifoUnitCount_2Frames) {
        // <= 下个帧界   tail - head <= 2framesize
        return AUDIOSTREAM_LE_NEXT_FRAMEEDGE;
    }

    return 0;
}

// 需要坚持head是否frame边界吧? 万一之前填了几个sample呢? 存在么?
int AudioStream_Consumer_AcquireFrame(AudioStreamHandle h,
                                    void **out_frameBuf)
{
    FIFO_T *q = &(h->fifo);

    int availContUnits = fifo_lused(q);

    // 可用总空间(非连续)的大小
    int nAvailDataFifoUnit = fifo_len(q);

    if (availContUnits < (h->fifoUnitCountPerFrame)) {
        // 不足1 frame, 则
        return AF_ERROR;
    }

    *out_frameBuf = (void *)(q->head.l);

    xos_log_write(AudioStream_Consumer_acquireFrame,
                  (uint32_t) nAvailDataFifoUnit/(h->out_fifoUnitCount),
                  (uint32_t) 0);

    return AF_OK;
}

int AudioStream_Consumer_ReleaseFrame(AudioStreamHandle h, void *in_buffer)
{
    (void)in_buffer;

    FIFO_T *q = &(h->fifo);

    // rotate fifo
    fifo_drop(q, h->fifoUnitCountPerFrame);

    xos_log_write(AudioStream_Consumer_releaseFrame,0, 0);

    return AF_OK;
}

// 与producer race condition: 修改了 tail
int AudioStream_Consumer_ForceAcquireFrame(AudioStreamHandle h,
                void **out_frameBuf, int *out_gap_SampleCount)
{
    FIFO_T *q = &(h->fifo);

    // 隐含了ringbuf必须为frame整数倍?
    int dataFifoUnits = fifo_lused(q);
    int gapFifoUnits = h->fifoUnitCountPerFrame - dataFifoUnits;
    APP_ASSERT(gapFifoUnits >= 0);

    // tail前进至frame边界, 这是producer的api
    fifo_swallow(q, gapFifoUnits);

    *out_frameBuf = (void *)(q->head.l);
    *out_gap_SampleCount = gapFifoUnits / h->fifoUnitCountPerSample;

    return AF_OK;
}

// ------------------------------------------------------------

// (非连续)可用空间的大小, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Producer_AvailSlotCount(AudioStreamHandle h)
{
    int nAvailFifoUnit = fifo_avail(&(h->fifo));

    int32_t nAvailSampleSlot = nAvailFifoUnit / h->fifoUnitCountPerSample;

    return nAvailSampleSlot;
}

// 可能返回非连续buffer，用两个指针表示, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Producer_AcquireBuffer(AudioStreamHandle h, int in_SampleCount,
    volatile void **out_buffer, int *out_buffer_SampleCount,
    volatile void **out_wrap_buffer, int *out_wrap_buffer_SampleCount)
{
    // TODO: check sample count valid
    FIFO_T *q = &(h->fifo);

    int availContUnits = fifo_lavail(q);

    int requestedUnits = in_SampleCount * h->fifoUnitCountPerSample;

    int wrapUnits = requestedUnits - availContUnits;
    *out_buffer = (void *) q->tail.l;

    if (wrapUnits <= 0) {
        // no wrap
        *out_buffer_SampleCount = in_SampleCount;

        *out_wrap_buffer = NULL;
        *out_wrap_buffer_SampleCount = 0;
    } else {
        // has wrap
        *out_buffer_SampleCount = availContUnits / h->fifoUnitCountPerSample;

        *out_wrap_buffer = q->base;
        *out_wrap_buffer_SampleCount = wrapUnits / h->fifoUnitCountPerSample;
    }

    return 0;
}

// 释放buffer，可能不连续。按sample[c0, c1, c2...]计数
int32_t
AudioStream_Producer_ReleaseBuffer(AudioStreamHandle h, int in_SampleCount, void *in_buffer)
{
    // TODO: check params
    FIFO_T *q = &(h->fifo);

    // 如果in_buffer不是tail.r, 则race condition发生了, APP_ASSERT
    APP_ASSERT(in_buffer == q->tail.l); // l that they do own!!!

    int requestedUnits = in_SampleCount * h->fifoUnitCountPerSample;
    fifo_swallow_slots (q, requestedUnits);

    return 0;
}

// \------------------------------------------------------------

// (非连续)可用空间的大小, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Consumer_AvailSlotCount(AudioStreamHandle h)
{
    FIFO_T *q = &(h->fifo);
    int nAvailFifoUnit = fifo_len(q);

    int32_t nAvailSampleSlot = nAvailFifoUnit / h->fifoUnitCountPerSample;

    return nAvailSampleSlot;
}

// 可能返回非连续buffer，用两个指针表示, 按sample[c0, c1, c2...]计数
int32_t
AudioStream_Consumer_AcquireBuffer(AudioStreamHandle h, int in_SampleCount,
    volatile void **out_buffer, int *out_buffer_SampleCount,
    volatile void **out_wrap_buffer, int *out_wrap_buffer_SampleCount)
{
    // TODO: check sample count valid

    FIFO_T *q = &(h->fifo);

    int availContUnits = fifo_lused(q);

    int requestedUnits = in_SampleCount * h->fifoUnitCountPerSample;

    int wrapUnits = requestedUnits - availContUnits;
    *out_buffer = q->head.l; // l that they own!!!

    if (wrapUnits <= 0) {
        // no wrap
        *out_buffer_SampleCount = in_SampleCount;

        *out_wrap_buffer = NULL;
        *out_wrap_buffer_SampleCount = 0;
    } else {
        // has wrap
        *out_buffer_SampleCount = availContUnits / h->fifoUnitCountPerSample;

        *out_wrap_buffer = q->base;
        *out_wrap_buffer_SampleCount = wrapUnits / h->fifoUnitCountPerSample;
    }

    return 0;
}

// 释放buffer，可能不连续。按sample[c0, c1, c2...]计数
int32_t
AudioStream_Consumer_ReleaseBuffer(AudioStreamHandle h, int in_SampleCount, void *in_buffer)
{
    // TODO: check params

    (void) in_buffer;

    FIFO_T *q = &(h->fifo);

    // 如果in_buffer不是head.r, 则race condition发生了, APP_ASSERT
    APP_ASSERT(in_buffer == q->head.r); // r that they do not own!!!

    int requestedUnits = in_SampleCount * h->fifoUnitCountPerSample;
    fifo_drop (q, requestedUnits);

    return 0;
}
