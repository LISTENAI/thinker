#include "audio_frameworks.h"

#include "audio_stream.h"
#include "app_utils.h"

#include <string.h>

#include <xtensa/config/core.h>
#include <xtensa/xos.h>
#include <xtensa/xtutil.h>

#include "ivResample.h"

#include "af_audio_device.h"
#include "audio_frameworks.h"

// trace -----------------------------------------------------
#if configUSE_trcRecorder

    #include "trcRecorder.h"

    #define PRIO_ISR_CLASSD     3
    #define PRIO_ISR_PDM2PCM    3

    traceHandle s_ClassdTraceHandle = NULL;
    traceHandle s_Pdm2pcmTraceHandle = NULL;

    traceString waveIn_frame;
    traceString traceWaveIn;

#endif

// utilities ------------------------------------------------
#define MIN(a,b) (((a)<(b))?(a):(b))
#define MAX(a,b) (((a)>(b))?(a):(b))

// audio HAL config------------------------------------------
static AF_AudioInDevice *_audioInDevice;
static AF_AudioOutDevice *_audioOutDevice;

// AF runtime config-----------------------------------------
static bool _audioIn_NeedResample;
static bool _audioOut_NeedResample;
static bool _audioEcho_NeedResample;

static int _echoType;

static AF_AudioFormat _audioInFormat;
static AF_AudioFormat _audioOutFormat;

// 录音: 16k FS - 10ms frame - 160 samples
// 20kB; 10frame = 1s
// __attribute__((section (".data_edlm.bss")))
static uint8_t *_inBuf;

// classd发送10ms frame, 是480sample/frame, 降采样为10ms的160samples, 给回声stream
// 16k FS - 10ms frame - 160 samples
// 6kB
// __attribute__((section (".data_edlm.bss")))
static uint8_t *_echoBuf;

// 8 frames, 480 words/frame = 15 kB
// __attribute__((section (".data_edlm.bss")))
static uint8_t *_outBuf;

static uint32_t _out_stream_cell_size; // bytes
static uint32_t _out_stream_channel_count;
static uint32_t _out_stream_sample_size; // cell_size * channel_count : bytes
static uint32_t _out_stream_frame_size; // 不同采样率不同 48k:480 16k:160
static uint32_t _out_stream_frame_count;
static uint32_t _out_stream_watermark;
//------------------------------------------------------------
// typedef XosSem* XosSemHandle_t;
static XosSem AF_ClassdSemaphore_NeedData;

// audioStream on-chip for classd
static AudioStreamHandle AF_ClassdStream;

// DMA Burst size = 4 word
// static uint32_t _out_stream_cell_size = 4; // bytes
// static uint32_t AF_CLASSD_FRAME_COUNT = 8;
// static uint32_t _out_stream_frame_size = 240;
// static uint32_t _out_stream_stream_watermark = (_out_stream_frame_size * AF_CLASSD_FRAME_COUNT / 2);

// // 8 frames, 480 words/frame = 15 kB
// __attribute__((section (".data_edlm.bss"), aligned(32)))
// static uint8_t s_ClassdStreamBuf[_out_stream_cell_size * _out_stream_frame_size * AF_CLASSD_FRAME_COUNT];

// 10ms frame: 160 sample * 2 channel * 16bit
//audio stream: 480 words/frame
static AudioStreamConfig _outStreamConfig;

// TODO: 也由外部配置? 目前写死
// TODO: 不需要额外的凑整buf 直接用classd stream上的frame 不移动tail就行了
// WaveOut暂存用户数据的内部ddr buf, 以凑整frame再写入片上classd frame
// __attribute__((aligned(32)))
// static uint8_t AF_WaveOut_Buf[480 * 2];
static uint8_t *AF_WaveOut_Buf;

// 其中有多少个Sample
static int AF_WaveOut_Buf_AvailSamples;

enum {
    AF_WAVEOUT_SESSION_INACTIVE,
    AF_WAVEOUT_SESSION_ACTIVE
};
static int AF_SessionStatus;

// \------------------------------------------------------------

static int AF_Classd_Error = 0;

// \------------------------------------------------------------
enum {
    AF_AUDIOOUT_STATUS_IDLE,
    AF_AUDIOOUT_STATUS_DATA_LE_1FRAME,
    AF_AUDIOOUT_STATUS_DATA_GT_1FRAME
};
static int AF_AudioOutStatus;
static void* AF_ClassdCurrentFrame;

static AudioStreamHandle AF_AudioStream;
static AudioStreamHandle AF_EchoStream;

static uint32_t AF_AUDIOSTREAM_CELL_SIZE; // bytes
static uint32_t AF_AUDIOSTREAM_CHANNELS;
static uint32_t AF_AUDIOSTREAM_SAMPLE_SIZE; // bytes
static uint32_t AF_AUDIOSTREAM_FRAME_SIZE;   // in sample
static uint32_t AF_AUDIOSTREAM_FRAMES;    // in frame
// // 录音: 16k FS - 10ms frame - 160 samples
// // 20kB; 10frame = 1s
// __attribute__((section (".data_edlm.bss"), aligned(32)))
// static uint8_t audioBuf[2*6*160*16];

static AudioStreamConfig _audioStreamConfig;

static uint32_t _ECHOSTREAM_CELL_SIZE; // bytes
static uint32_t _ECHOSTREAM_CHANNELS;
static uint32_t _ECHOSTREAM_FRAME_SIZE;   // in sample
static uint32_t _ECHOSTREAM_FRAMES;    // in frame
// // classd发送10ms frame, 是480sample/frame, 降采样为10ms的160samples, 给回声stream
// // 16k FS - 10ms frame - 160 samples
// // 6kB
// __attribute__((section (".data_edlm.bss"), aligned(32)))
// static uint8_t echoBuf[2*1*480*18];

// 回声按真实播放存, 480 samples = 480 short
static AudioStreamConfig _echoStreamConfig;

// resample 配置-----------------------------------------------

// __attribute__((section (".data_edlm.bss"), aligned(32)))
// static uint8_t AF_ResampleSwapBuf[160 * 2];
static uint8_t *AF_ResampleSwapBuf;
RESAMPLE m_tResample;

// ------------------------------------------------------------

static uint32_t AF_RECORD_FRAMESIZE;

// WaveIn暂存录音数据的内部ddr buf
// __attribute__((aligned(32)))
// static uint8_t AF_WaveIn_Buf_Audio[AF_RECORD_FRAMESIZE * 6 * 2]; // 6channel 2bytes
static uint8_t *AF_WaveIn_Buf_Audio;

// __attribute__((aligned(32)))
// static uint8_t AF_WaveIn_Buf_Echo[AF_RECORD_FRAMESIZE * 2 * 2]; // 2channel 2bytes
static uint8_t *AF_WaveIn_Buf_Echo;
// 其中多少个Sample已经读走了
static int AF_WaveIn_Buf_EmptySamples;
// ------------------------------------------------------------

static XosSem AF_Pdm2pcmSemaphore_TooMuchData;

//state the global variable
static uint32_t PDM2PCM_OVERFLOW = 0;

int static AF_pdm2pcm_frame_count = 0;

// \------------------------------------------------------------
// \------------------------------------------------------------
int
AF_Port_GetEchoType()
{
    return _echoType;
}

int
AF_Port_GetInFrameSampleCount()
{
    return AF_AUDIOSTREAM_FRAME_SIZE * AF_AUDIOSTREAM_CHANNELS;
}

AudioStreamHandle
AF_Port_GetInputStream(void)
{
    return AF_AudioStream;
}

AudioStreamHandle
AF_Port_GetEchoStream(void)
{
    return AF_EchoStream;
}

// \------------------------------------------------------------
int static AF_classd_frame_count = 0;
int static log_count = 0;

int
AF_Port_AudioOutDeivce_NotifyError(void)
{
    //record error occur times
    AF_Classd_Error++;
    return 0;
}

//package audio out send function
static void
AF_AudioOutDevice_SendFrame(const void *frame){
    int32_t val = 0;
    ivStatus iStatus;

    // 480 short for classd
    val = _audioOutDevice->Async_StreamFromBuf((const uint32_t*)frame , _out_stream_frame_size , 1);
    //check if the class-d device can be used
    APP_ASSERT(val == 0);

    if (_echoType == AF_ECHOTYPE_SOFTWARE) {
        // 作为软件回声，发给echo buffer queue
        // TODO: 联调不发回声
        if (AudioStream_is_writeable(AF_EchoStream)) {
            AF_classd_frame_count++;
            log_count++;

            // int32_t echoSlotsCountBefore = AudioStream_Consumer_AvailSlotCount(AF_EchoStream);

            AudioStream_insert_inframe(AF_EchoStream, frame);

            // int32_t echoSlotsCountAfter = AudioStream_Consumer_AvailSlotCount(AF_EchoStream);

    //        CLOGD("%4d %4d %4d %4d\r", frame_count, echoSlotsCountBefore, echoSlotsCountAfter, echoSlotsCountAfter - echoSlotsCountBefore); // 看来中断中的log打不出来

    //        if (log_count == 100) {
    //           CLOGD("ClassdISR echo frame %4d: before: %4d after: %4d diff: %4d\r\n", frame_count, echoSlotsCountBefore, echoSlotsCountAfter, echoSlotsCountAfter - echoSlotsCountBefore); // 看来中断中的log打不出来
    //            log_count = 0;
    //        }

        } else {
            // TODO: 如果没有读或读的太慢, 数据一直在写, 需要处理数据覆盖丢弃, 目前的使用场景肯定有算法侧在读
    //        CLOGD("...: %d\r\n", frame_count); // 看来中断中的log打不出来
    //        __nds32__break(0x2C);
            APP_ASSERT(false);
        }
    }
}


static int
AF_AudioOut_Init(void) {
    int32_t ret = XOS_OK;

    // binary semaphore
    ret = xos_sem_create(& AF_ClassdSemaphore_NeedData, XOS_SEM_WAIT_PRIORITY, 1);
    APP_ASSERT( XOS_OK == ret );

    // audio out 状态 = IDLE
    AF_AudioOutStatus = AF_AUDIOOUT_STATUS_IDLE;
    // 当前帧=第一帧，清0, 强改W.tail, 排斥producer
    int out_gap_SampleCount = 0;
    AudioStream_Consumer_ForceAcquireFrame(AF_ClassdStream, &AF_ClassdCurrentFrame, &out_gap_SampleCount);
    memset(AF_ClassdCurrentFrame, 0, _out_stream_frame_size * _out_stream_cell_size);

    return 0;
}

void
AF_Port_AudioOutDeivce_NotifyDataSent(bool inISRContext)
{
    APP_ASSERT(inISRContext == true);

    int tailVSframe = AudioStream_Consumer_CheckTailAgainstFrame(AF_ClassdStream);

    switch (AF_AudioOutStatus) {

    case AF_AUDIOOUT_STATUS_IDLE:

        switch(tailVSframe) {
            // W.tail == 当前帧界
            case AUDIOSTREAM_EQ_CUR_FRAMEEDGE:
                // 当前帧必为全0帧，不改变当前帧
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);

                // 状态仍为 IDLE
                break;

            // W.tail <= 下个帧界
            // TODO: w.tail正好在帧界上的时候, 不用ForceAcquireFrame, ForceAcquireFrame蕴含了必然有间隔
            case AUDIOSTREAM_LE_NEXT_FRAMEEDGE:
            {
                // release当前帧
                AudioStream_Consumer_ReleaseFrame(AF_ClassdStream, AF_ClassdCurrentFrame);
                // 当前帧 = force acquire下个帧
                int out_gap_SampleCount;
                AudioStream_Consumer_ForceAcquireFrame(AF_ClassdStream,
                    &AF_ClassdCurrentFrame, &out_gap_SampleCount);
                // TODO: 当前帧补0 指针+法修正 目前只是恰好数值对
                memset(AF_ClassdCurrentFrame + out_gap_SampleCount, 0, out_gap_SampleCount*_out_stream_cell_size);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);

                // 状态 = 待发data少于等于1帧
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_DATA_LE_1FRAME;
            }
                break;

            // W.tail > 下个帧界
            case AUDIOSTREAM_GT_NEXT_FRAMEEDGE:
                // release当前帧
                AudioStream_Consumer_ReleaseFrame(AF_ClassdStream, AF_ClassdCurrentFrame);
                // 当前帧 = acquire下个帧
                AudioStream_Consumer_AcquireFrame(AF_ClassdStream, &AF_ClassdCurrentFrame);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);
                // 状态 = 待发data大于1帧
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_DATA_GT_1FRAME;
                break;

            default:
                break;
        } // switch
        break;

    // 待发data大于1帧
    case AF_AUDIOOUT_STATUS_DATA_GT_1FRAME:

        switch(tailVSframe) {
            // W.tail <= 下个帧界
            // TODO: w.tail正好在帧界上的时候, 不用ForceAcquireFrame, ForceAcquireFrame蕴含了必然有间隔
            case AUDIOSTREAM_LE_NEXT_FRAMEEDGE:
            {
                // release当前帧
                AudioStream_Consumer_ReleaseFrame(AF_ClassdStream, AF_ClassdCurrentFrame);
                // 当前帧 = acquire下个帧
                int out_gap_SampleCount;

                // if (w.tail == 下个帧界) {
                //     AudioStream_Consumer_AcquireFrame();
                // } else if (w.tail < 下个帧界) {
                AudioStream_Consumer_ForceAcquireFrame(AF_ClassdStream,
                        &AF_ClassdCurrentFrame, &out_gap_SampleCount);
                // }

                // TODO: 当前帧补0 指针+法修正 目前只是恰好数值对
                memset(AF_ClassdCurrentFrame + out_gap_SampleCount, 0, out_gap_SampleCount*_out_stream_cell_size);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);

                // 状态 = 待发data少于等于1帧
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_DATA_LE_1FRAME;
            }
                break;

            // W.tail > 下个帧界
            case AUDIOSTREAM_GT_NEXT_FRAMEEDGE:
                // release当前帧
                AudioStream_Consumer_ReleaseFrame(AF_ClassdStream, AF_ClassdCurrentFrame);
                // 当前帧 = acquire下个帧
                AudioStream_Consumer_AcquireFrame(AF_ClassdStream, &AF_ClassdCurrentFrame);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);
                // 状态 = 待发data大于1帧
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_DATA_GT_1FRAME;
                break;

            default:
                break;
        } // switch
        break;

    // 待发data少于等于1帧
    case AF_AUDIOOUT_STATUS_DATA_LE_1FRAME:
        switch(tailVSframe) {
            // W.tail == 当前帧界
            case AUDIOSTREAM_EQ_CUR_FRAMEEDGE:
                // 当前帧清0
                memset(AF_ClassdCurrentFrame, 0, _out_stream_frame_size*_out_stream_cell_size);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);
                // 状态 = IDLE
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_IDLE;
                break;

            // W.tail <= 下个帧界
            // TODO: w.tail正好在帧界上的时候, 不用ForceAcquireFrame, ForceAcquireFrame蕴含了必然有间隔
            case AUDIOSTREAM_LE_NEXT_FRAMEEDGE:
            {
                // release当前帧
                AudioStream_Consumer_ReleaseFrame(AF_ClassdStream, AF_ClassdCurrentFrame);
                // 当前帧 = acquire下个帧
                int out_gap_SampleCount;
                AudioStream_Consumer_ForceAcquireFrame(AF_ClassdStream,
                    &AF_ClassdCurrentFrame, &out_gap_SampleCount);
                // TODO: 当前帧补0 指针+法修正 目前只是恰好数值对
                memset(AF_ClassdCurrentFrame + out_gap_SampleCount, 0, out_gap_SampleCount*_out_stream_cell_size);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);

                // 状态 = 待发data少于等于1帧
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_DATA_LE_1FRAME;
            }
                break;

            // W.tail > 下个帧界
            case AUDIOSTREAM_GT_NEXT_FRAMEEDGE:
                // release当前帧
                AudioStream_Consumer_ReleaseFrame(AF_ClassdStream, AF_ClassdCurrentFrame);
                // 当前帧 = acquire下个帧
                AudioStream_Consumer_AcquireFrame(AF_ClassdStream, &AF_ClassdCurrentFrame);
                // 发当前帧
                AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);
                // 状态 = 待发data大于1帧
                AF_AudioOutStatus = AF_AUDIOOUT_STATUS_DATA_GT_1FRAME;
                break;

            default:
                break;
        } // switch
        break;

    default:
        break;
    } // outer switch

    // 水线触发，TODO：只比水线低一点？高一点？多点？
    if (AudioStream_Consumer_AvailSlotCount(AF_ClassdStream) <= _out_stream_watermark) {
        // 如果电平没有置位，才置位它
        if (0 == xos_sem_test(& AF_ClassdSemaphore_NeedData )) {
            xos_sem_put_max(& AF_ClassdSemaphore_NeedData, 1);

            /* Now the task has been unblocked a context switch should be performed if
            xHigherPriorityTaskWoken is equal to pdTRUE. */
        }
    }
}

int AF_WaveOut_Start(void)
{
    // 标记新的session开始
    AF_SessionStatus = AF_WAVEOUT_SESSION_ACTIVE;

    // 清0, 没必要
    // AF_WaveOut_Buf[_out_stream_frame_size * _out_stream_cell_size];

    // 以sample计数的位置
    AF_WaveOut_Buf_AvailSamples = 0;

    // 播放开始前, 取消静音
    _audioOutDevice->Unmute();

    return 0;
}

// 写数据至classdStream
static int AF_FillClassdStream(const uint32_t *samplesData, const int in_sampleCount)
{
    if ((samplesData == NULL) || (in_sampleCount == 0)) {
        return 0;
    }

    int leftSampleCount = in_sampleCount;
    const uint8_t *thisData = (uint8_t *)samplesData;
    do {
            {
                int32_t slotsCount = AudioStream_Producer_AvailSlotCount(AF_ClassdStream);

                if (slotsCount > 0) {
                    // 以sample计数
                    // 本次要填的sampleCount = min(AudioStream剩余空间, 剩余的sampleCount)
                    int writeCount = MIN(slotsCount, leftSampleCount);

                    // 占据一段空间
                    volatile void *buffer = NULL;
                    int buffer_SampleCount = 0;
                    volatile void *buffer_wrap = NULL;
                    int buffer_wrap_SampleCount = 0;

                    int32_t ret = \
                    AudioStream_Producer_AcquireBuffer(AF_ClassdStream, writeCount,
                        &buffer, &buffer_SampleCount, &buffer_wrap, &buffer_wrap_SampleCount);
                    APP_ASSERT(ret == 0);

                    // TODO: 指针+法的修正 uint32_t -> sample size
                    // data分两段memcpy：W.tail, wrap
                    memcpy ((void *)buffer, thisData, (buffer_SampleCount) * _out_stream_sample_size);
                    if(buffer_wrap_SampleCount != 0 && buffer_wrap != NULL)
                    {
                        memcpy ((void *)buffer_wrap, thisData + buffer_SampleCount * _out_stream_sample_size, (buffer_wrap_SampleCount) * _out_stream_sample_size);
                    }

                    // 释放空间，wrap W.tail
                    AudioStream_Producer_ReleaseBuffer(AF_ClassdStream, writeCount, (void *)buffer);

                    // 剩余的sampleCount -= 本次填的sampleCount
                    leftSampleCount -= writeCount;
                    thisData += writeCount * _out_stream_sample_size;
                }
            }

            if (leftSampleCount > 0) {
                // 等待 电平sema:need data - 起码100个起
                // TODO：可能1个sample空也电平触发了，不好，有个下限值吧
                // 用户可能参数就写1个sample，约定256起。
                xos_sem_get(& AF_ClassdSemaphore_NeedData);
            }

        } while(leftSampleCount > 0);

     return 0;
}


//!!!! TODO: 需要根据sampleSize调整

// 用户可能参数就写1个sample，约定256起。
// sample 是short，单声道16bit
// TODO: 简化为16k FS
int AF_WaveOut(const uint32_t *music_pcm, const int in_sampleCount)
{
    // check params & status
    if (music_pcm == NULL || in_sampleCount == 0) {
        return 1;
    }

    if (AF_SessionStatus != AF_WAVEOUT_SESSION_ACTIVE) {
        return 1;
    }

    // TODO: block并发，WaveOut服务锁：mutex waveOutServiceLock
    // {
    //     if (classd 状态 != IDLE) {
    //         taskEXIT_CRITICAL()
    //         return ERR_BUSY
    //     }
    // }

    // 应用层数据流 => 片上，填满，以sample(word)为单位
    // in_sampleCount + buf_remain_samples > frame size
    // Y
    //     memcpy buf_remain_samples-> stream
    //     memcpy (frame size-buf_remain_samples) -> stream
    //     *frames: in_sampleCount / frame_size -> stream
    //     in_sampleCount % frame_size -> buf_remain_samples
    // N
    //     append in_sampleCount -> buf_remain_samples

/*
 TODO:
 session的第一次classd stream灌入数据时 应该先填满 最后才移动tail 避免数据太少冲击
   而其后的连续write 应该尽快给足一个frame 让classd最快有数据可播放
*/
    if (in_sampleCount + AF_WaveOut_Buf_AvailSamples < _out_stream_frame_size) {
        /* 数据量不能填满一个classd frame，暂存凑整buffer */

        // TODO: DMA对比
        memcpy(AF_WaveOut_Buf + AF_WaveOut_Buf_AvailSamples*_out_stream_sample_size, music_pcm, in_sampleCount * _out_stream_sample_size);
        AF_WaveOut_Buf_AvailSamples += in_sampleCount;
        return 0;

    }

    // else 数据量可以填满一个及以上classd frame
    int leftSampleCount = in_sampleCount;
    // TODO: 根据sampleSize修正指针+法
    uint8_t *current_p = (uint8_t *)music_pcm;

    // 1st: 凑整buffer的残留 + 音乐数据凑整 -> 补满一个classd frame
    if (AF_WaveOut_Buf_AvailSamples > 0) {
        AF_FillClassdStream((uint32_t *)AF_WaveOut_Buf, AF_WaveOut_Buf_AvailSamples);

        int headFractionSampleCount = _out_stream_frame_size - AF_WaveOut_Buf_AvailSamples;
        AF_FillClassdStream((uint32_t *)current_p, headFractionSampleCount);
        current_p += headFractionSampleCount * _out_stream_sample_size;
        leftSampleCount -= headFractionSampleCount;
    }

    // 2nd: 填n个完整frame -> classdStream
    int frameCount = leftSampleCount / _out_stream_frame_size;
    int fractionSampleCount = leftSampleCount % _out_stream_frame_size;

    if (frameCount > 0) {
        int todoSampleCount = _out_stream_frame_size * frameCount;
        AF_FillClassdStream((uint32_t *)current_p, todoSampleCount );
        current_p += todoSampleCount * _out_stream_sample_size;
    }

    // 3rd: 零头samples 不满一个frameSize的数据 留存在凑整buffer
    if (fractionSampleCount > 0) {
       memcpy(AF_WaveOut_Buf, current_p, fractionSampleCount * _out_stream_sample_size);
       AF_WaveOut_Buf_AvailSamples = fractionSampleCount;
    }
    // 零头samples == 0时, 复位AF_WaveOut_Buf_AvailSamples
    else {
       AF_WaveOut_Buf_AvailSamples = 0;
    }

    return 0;
}

int AF_WaveOut_End(void)
{
    // 如果凑整frame中有零头sample数据
    if (AF_WaveOut_Buf_AvailSamples > 0) {
        // 补0并填入classd片上stream
        memset(AF_WaveOut_Buf + AF_WaveOut_Buf_AvailSamples * _out_stream_sample_size, 0,
                (_out_stream_frame_size - AF_WaveOut_Buf_AvailSamples) * _out_stream_sample_size);
        AF_FillClassdStream((uint32_t *)AF_WaveOut_Buf, _out_stream_frame_size);
    }

    // 标记session结束
    AF_SessionStatus = AF_WAVEOUT_SESSION_INACTIVE;

    // 以sample计数的位置
    AF_WaveOut_Buf_AvailSamples = 0;

    // 播放完毕, 彻底静音, 避免电流声
    // TODO: 凑整frame中最后的零头数据(毫秒级)播放不出来, 等传输完成?
    _audioOutDevice->Mute();

    return 0;
}

// ------------------------------------------------------------
// ------------------------------------------------------------
// ------------------------------------------------------------

int
AF_Port_AudioInDeivce_NotifyError(void)
{
    PDM2PCM_OVERFLOW++;
    return 0;
}

int
AF_Port_AudioInDeivce_NotifyNewData(bool inISRContext)
{
    APP_ASSERT(inISRContext == true);

 //    int32_t audioSlotsCount = AudioStream_Consumer_AvailSlotCount(AF_AudioStream);
	// int32_t echoSlotsCount = AudioStream_Consumer_AvailSlotCount(AF_EchoStream);
	// int audioFrames = audioSlotsCount/AF_AUDIOSTREAM_FRAME_SIZE;
	// int echoFrames = echoSlotsCount/_ECHOSTREAM_FRAME_SIZE;

	// CLOG("s a:%d e:%d\r\n", audioFrames, echoFrames);

    // 水线触发
    // TODO: 似乎不需要 max(min(应用需要的, 目前可用的), 128)
    if (AudioStream_Consumer_AvailSlotCount(AF_AudioStream) >= 256) {
        // 如果电平没有置位，才置位它
        if (0 == xos_sem_test(& AF_Pdm2pcmSemaphore_TooMuchData)) {
            xos_sem_put_max(& AF_Pdm2pcmSemaphore_TooMuchData, 1);

            /* Now the task has been unblocked a context switch should be performed. */
        }
    }

    return 0;
}

static int
AF_AudioIn_Init(void)
{
    int32_t ret = XOS_OK;

    // binary semaphore
    ret = xos_sem_create(& AF_Pdm2pcmSemaphore_TooMuchData, XOS_SEM_WAIT_PRIORITY, 1);
    APP_ASSERT( XOS_OK == ret );

    return 0;
}

//------------------------------------------------------------
static int
AF_ReadAudioStreamFrame(const void *audioBlock,
                                    const void *echoBlock,
                                    bool need_resample)
{
    //TODO: check params

    // 音频框架数据流 => 应用层buf, sample[c0, c1, ...]为单位

    uint8_t *userAudio = (uint8_t *)audioBlock;
    uint8_t *userEcho = (uint8_t *)echoBlock;

    bool trace_started = false;

    int slotsCount;
    do {
        // 检查 min(AF_AudioStream, echoStream)，是否有足够的sample
        int32_t audioSlotsCount = AudioStream_Consumer_AvailSlotCount(AF_AudioStream);
        int32_t echoSlotsCount = AudioStream_Consumer_AvailSlotCount(AF_EchoStream);

    #if configUSE_trcRecorder
        int audioFrames = audioSlotsCount/AF_AUDIOSTREAM_FRAME_SIZE;
        int echoFrames = echoSlotsCount/_ECHOSTREAM_FRAME_SIZE;
        if (!trace_started) {
            vTracePrintF(waveIn_frame, "s a:%d e:%d", audioFrames, echoFrames);
            trace_started = true;
        } else {
            vTracePrintF(waveIn_frame, "a:%d e:%d", audioFrames, echoFrames);
        }
//        CLOGD("s a:%d e:%d\r\n", audioFrames, echoFrames);

    #endif

        // APP_ASSERT(echoSlotsCount/_ECHOSTREAM_FRAME_SIZE >= audioSlotsCount/AF_AUDIOSTREAM_FRAME_SIZE);
        slotsCount = MIN(audioSlotsCount, echoSlotsCount);

        if (slotsCount < AF_RECORD_FRAMESIZE) {

#if configUSE_trcRecorder
            vTracePrintF(waveIn_frame, "t s");
#endif

            // 等待 电平sema:data - 256个起, 比160一frame多, 确保唤醒时可以resample一个frame
            xos_sem_get(& AF_Pdm2pcmSemaphore_TooMuchData);

#if configUSE_trcRecorder
            vTracePrintF(waveIn_frame, "t e");
#endif

        }

    } while(slotsCount < AF_RECORD_FRAMESIZE);

    // 以sample计数么
    int readCount = AF_RECORD_FRAMESIZE;

    // CLOGD("read: %d = MIN(audio: %d, echo: %d), todo: %d, echo-audio=%d\r\n", readCount, audioSlotsCount, echoSlotsCount, todoSampleCount, (echoSlotsCount - audioSlotsCount));

    // CLOGD("pdm %d classd %d\r\n", AF_pdm2pcm_frame_count, AF_classd_frame_count);

    // audio
    {
        // 占据一段空间
        void *buffer = NULL;

        int32_t ret = \
        AudioStream_Consumer_AcquireFrame(AF_AudioStream, &buffer);
        APP_ASSERT(ret == 0);

        // audio
        memcpy (userAudio, (void *)buffer, (AF_RECORD_FRAMESIZE) * AF_AUDIOSTREAM_SAMPLE_SIZE);

        // 释放空间，wrap W.tail head
        AudioStream_Consumer_ReleaseFrame(AF_AudioStream, buffer);
    }

    // echo
    {
        // 占据一段空间
        void *buffer = NULL;

        int32_t ret = \
        AudioStream_Consumer_AcquireFrame(AF_EchoStream, &buffer);
        APP_ASSERT(ret == 0);

        // resample {----------------------------------------------------
        uint16_t *sampleResult;
        uint16_t *sampleSwap;

        if (_audioEcho_NeedResample) {
            ivStatus iStatus;
            // static uint8_t AF_ResampleSwapBuf[160 * 2];
            int32_t nInputSize = _ECHOSTREAM_FRAME_SIZE; // 480
            int32_t nOutputSize = AF_RECORD_FRAMESIZE; // 160
            // TODO: 降采样为10ms的160samples
            iStatus = ReSample(&m_tResample, (ivPInt16)buffer, (ivPInt16)AF_ResampleSwapBuf,
                                (ivPInt32)&nInputSize, (ivPInt32)&nOutputSize);
            APP_ASSERT((nInputSize == _ECHOSTREAM_FRAME_SIZE) && (nOutputSize == AF_RECORD_FRAMESIZE) && (iStatus == ivErr_OK));

            // 160个
            sampleSwap = (uint16_t *) AF_ResampleSwapBuf;
        } else {
            sampleSwap = (uint16_t *) buffer;
        }

        // 320个
        sampleResult = (uint16_t *) userEcho;

        for (int i = 0; i < AF_RECORD_FRAMESIZE; ++i) { // 160
            sampleResult[2*i] = sampleSwap[i];
            sampleResult[2*i + 1] = sampleSwap[i];
        }

        // }----------------------------------------------------

        // 释放空间，wrap R.head
        AudioStream_Consumer_ReleaseFrame(AF_EchoStream, buffer);
    }

#if configUSE_trcRecorder
    vTracePrintF(waveIn_frame, "e");
#endif
    return 0;
}

int
AF_WaveIn( const void *audioBlock,
                const void *echoBlock,
                int in_sampleCount)
{
    // TODO:场景，录音或回声一直后台在进行，会强制推进R.head，违反lock-free.
    // 若用户waveIn忽然进来，需要临界区保护R.head
    // 目前算法侧必然快速接收数据, 该场景不考虑

    // TODO: check params & status

    // TODO: 临界区 - block并发，WaveIn服务锁：mutex waveInServiceLock

    // 音频框架数据流 => 应用层buf, sample[c0, c1, ...]为单位

    // int ret = AudioStream_Producer_AvailSlotCount(AF_AudioStream);
    // CLOGD("R %d\r\n", ret);

    if ((PDM2PCM_OVERFLOW > 0) || (AF_Classd_Error > 0)) {
        // CLOGD("PDM2PCM OVERFLOW %d, CLASSD HARDWARE ERROR %d\r\n", PDM2PCM_OVERFLOW, AF_Classd_Error);
        PDM2PCM_OVERFLOW = 0;
        AF_Classd_Error = 0;
    }

    uint8_t *userAudio = (uint8_t *)audioBlock;
    uint8_t *userEcho = (uint8_t *)echoBlock;

    // 用户请求in_sampleCount, 分段: 残留frame + N*frame + 尾frame
    int residueSampleCount = AF_RECORD_FRAMESIZE - AF_WaveIn_Buf_EmptySamples;
    int middleFrameCount = (in_sampleCount - residueSampleCount) / AF_RECORD_FRAMESIZE;
    int tailFrameSampleCount = (in_sampleCount - residueSampleCount) % AF_RECORD_FRAMESIZE;

#if configUSE_trcRecorder
    vTracePrintF(traceWaveIn, "s IN:%d r:%d m:%d t:%d",
                in_sampleCount, residueSampleCount, middleFrameCount, tailFrameSampleCount);
#endif

    // 1st: 残留frame -> 用户buf
    if (residueSampleCount > 0) {
        uint8_t *bufAudio = ((uint8_t *)AF_WaveIn_Buf_Audio) + AF_WaveIn_Buf_EmptySamples * AF_AUDIOSTREAM_SAMPLE_SIZE;
        uint8_t *bufEcho = ((uint8_t *)AF_WaveIn_Buf_Echo) + AF_WaveIn_Buf_EmptySamples * sizeof(struct AF_EchoSample);

        memcpy(userAudio, bufAudio, residueSampleCount * AF_AUDIOSTREAM_SAMPLE_SIZE);
        memcpy(userEcho, bufEcho, residueSampleCount * sizeof(struct AF_EchoSample));

        userAudio += residueSampleCount * AF_AUDIOSTREAM_SAMPLE_SIZE;
        userEcho += residueSampleCount * sizeof(struct AF_EchoSample);

#if configUSE_trcRecorder
        vTracePrintF(traceWaveIn, "1");
#endif
    }

    // 2nd: n个完整frame -> 用户buf
    for (int i = 0; i < middleFrameCount; ++i)
    {
        AF_ReadAudioStreamFrame(userAudio, userEcho, true);

        userAudio += AF_RECORD_FRAMESIZE * AF_AUDIOSTREAM_SAMPLE_SIZE;
        userEcho += AF_RECORD_FRAMESIZE * sizeof(struct AF_EchoSample);

#if configUSE_trcRecorder
        vTracePrintF(traceWaveIn, "2");
#endif
    }

    // 3rd: 尾frame留存一部分
    if ( tailFrameSampleCount > 0) {
        AF_ReadAudioStreamFrame(AF_WaveIn_Buf_Audio, AF_WaveIn_Buf_Echo, true);

        memcpy(userAudio, AF_WaveIn_Buf_Audio, tailFrameSampleCount * AF_AUDIOSTREAM_SAMPLE_SIZE);
        memcpy(userEcho, AF_WaveIn_Buf_Echo, tailFrameSampleCount * sizeof(struct AF_EchoSample));

        AF_WaveIn_Buf_EmptySamples = tailFrameSampleCount;

#if configUSE_trcRecorder
        vTracePrintF(traceWaveIn, "3");
#endif
    } else {
        AF_WaveIn_Buf_EmptySamples = AF_RECORD_FRAMESIZE;
    }

#if configUSE_trcRecorder
        vTracePrintF(traceWaveIn, "e");
#endif
    return 0;
}

// 真正开始数据流
int
AF_Run(void)
{
#if configUSE_trcRecorder
    s_ClassdTraceHandle = xTraceSetISRProperties("ISRClassd", PRIO_ISR_CLASSD);
    s_Pdm2pcmTraceHandle = xTraceSetISRProperties("ISRPdm2pcm", PRIO_ISR_PDM2PCM);
    waveIn_frame = xTraceRegisterString("waveIn_Readframe");
    traceWaveIn = xTraceRegisterString("waveIn");;
#endif

    // 启动录音
    _audioInDevice->Enable();
    _audioInDevice->StartStream();

    // 先彻底静音, 避免电流声
    _audioOutDevice->Mute();

    // 启动classd 播音
    _audioOutDevice->Enable();
    // 发全0帧, pending = 1
    AF_AudioOutDevice_SendFrame(AF_ClassdCurrentFrame);

    return 0;
}

static void
AF_ResampleInit(void)
{
    ivStatus iStatus;

    iStatus = ReSample_Init(&m_tResample, 48000, 16000, RS_DEFAULT);
    if (ivErr_OK != iStatus) {
        ivAssert(ivFalse);
    }

    return;
}

// TODO: 按对象整理配置步骤
void
AF_Init(const AF_AudioFrameworksConfig *config)
{
// audio HAL config------------------------------------------
    _audioInDevice = config->audioInDevice;
    _audioOutDevice = config->audioOutDevice;

    int inSampleRate = _audioInDevice->GetSampleRate();
    int outSampleRate = _audioOutDevice->GetSampleRate();

// 获取静态配置------------------------------------------------------------
    AF_AUDIOSTREAM_FRAMES = AF_IN_BUF_FRAME_COUNT;
    _out_stream_frame_count = AF_OUT_BUF_FRAME_COUNT;

// 从config参数获取配置------------------------------------------------------------
    _audioInFormat = config->audioInFormat;
    _audioOutFormat = config->audioOutFormat;

    _echoType = config->echoType;

    _inBuf = config->inStreamBuf;
    _echoBuf = config->echoStreamBuf;

    _outBuf = config->outStreamBuf;

    AF_WaveOut_Buf = config->waveOut_Buf;
    AF_WaveIn_Buf_Audio = config->waveIn_Buf_Audio;
    AF_WaveIn_Buf_Echo  = config->waveIn_Buf_Echo;

    AF_ResampleSwapBuf = config->resampleSwapBuf;

    // 计算
    switch (_audioOutFormat.pcmFormat) {
        case AF_AUDIOFORMAT_PCMFORMAT_16:
            _out_stream_cell_size = 2;
            break;
        case AF_AUDIOFORMAT_PCMFORMAT_32:
            _out_stream_cell_size = 4;
            break;
        default:
            APP_ASSERT(false);
            break;
    }
    _out_stream_channel_count = _audioOutFormat.channelCount;
    _out_stream_sample_size = _out_stream_cell_size * _audioOutFormat.channelCount;
    // 计算
    switch (outSampleRate) {
        case AF_AUDIOFORMAT_SAMPLERATE_16K:
            _out_stream_frame_size = 160; // 不同采样率不同 48k:480 16k:160
            break;
        case AF_AUDIOFORMAT_SAMPLERATE_48K:
            _out_stream_frame_size = 480; // 不同采样率不同 48k:480 16k:160
            break;
        default:
            APP_ASSERT(false);
            break;
    }
    _out_stream_watermark = (_out_stream_frame_size * _out_stream_frame_count / 2);

// \------------------------------------------------------------
    AF_AUDIOSTREAM_CHANNELS = _audioInFormat.channelCount;

    if (_audioInFormat.pcmFormat == AF_AUDIOFORMAT_PCMFORMAT_16) {
        AF_AUDIOSTREAM_CELL_SIZE = 2;
    } else if (_audioInFormat.pcmFormat == AF_AUDIOFORMAT_PCMFORMAT_32) {
        AF_AUDIOSTREAM_CELL_SIZE = 4;
    }

    AF_AUDIOSTREAM_SAMPLE_SIZE = AF_AUDIOSTREAM_CELL_SIZE * AF_AUDIOSTREAM_CHANNELS;

    // 计算
    switch (inSampleRate) {
        case AF_AUDIOFORMAT_SAMPLERATE_16K:
            AF_AUDIOSTREAM_FRAME_SIZE = 160;
            break;
        default:
            APP_ASSERT(false);
            break;
    }

    AF_RECORD_FRAMESIZE = AF_AUDIOSTREAM_FRAME_SIZE;
    AF_WaveIn_Buf_EmptySamples = AF_RECORD_FRAMESIZE;

    int inBuf_SizeInBytes = AF_AUDIOSTREAM_CELL_SIZE * AF_AUDIOSTREAM_CHANNELS * AF_AUDIOSTREAM_FRAME_SIZE * AF_AUDIOSTREAM_FRAMES;

    _audioStreamConfig.cellSize = AF_AUDIOSTREAM_CELL_SIZE;
    _audioStreamConfig.channelCount = AF_AUDIOSTREAM_CHANNELS;
    _audioStreamConfig.sampleCountPerFrame = AF_AUDIOSTREAM_FRAME_SIZE;
    _audioStreamConfig.frameCount_In = 1;
    _audioStreamConfig.frameCount_Out = 1;
    _audioStreamConfig.frameCount_InternalBuf = AF_AUDIOSTREAM_FRAMES;

    // 初始化录音stream
    AF_AudioStream = AudioStream_ctor(&_audioStreamConfig , (const void*)_inBuf , inBuf_SizeInBytes);
    APP_ASSERT(AF_AudioStream !=NULL);

// \------------------------------------------------------------
    // 不同采样率不同 48k:480 16k:160
    switch (outSampleRate) {
        case AF_AUDIOFORMAT_SAMPLERATE_16K:
            _ECHOSTREAM_FRAME_SIZE = 160;
            break;
        case AF_AUDIOFORMAT_SAMPLERATE_48K:
            _ECHOSTREAM_FRAME_SIZE = 480; // 不同采样率不同 48k:480 16k:160
            break;
        default:
            APP_ASSERT(false);
            break;
    }
    _ECHOSTREAM_CELL_SIZE = AF_ECHO_CELL_SIZE; // bytes
    _ECHOSTREAM_CHANNELS = AF_ECHO_CHANNEL_COUNT;
    _ECHOSTREAM_FRAMES = AF_ECHO_BUF_FRAME_COUNT;    // in frame

    int echoBuf_SizeInBytes = _ECHOSTREAM_CELL_SIZE * _ECHOSTREAM_CHANNELS * _ECHOSTREAM_FRAME_SIZE * _ECHOSTREAM_FRAMES;

    _echoStreamConfig.cellSize = _ECHOSTREAM_CELL_SIZE;
    _echoStreamConfig.channelCount = _ECHOSTREAM_CHANNELS;
    _echoStreamConfig.sampleCountPerFrame = _ECHOSTREAM_FRAME_SIZE;
    _echoStreamConfig.frameCount_In = 1;
    _echoStreamConfig.frameCount_Out = 1;
    _echoStreamConfig.frameCount_InternalBuf = _ECHOSTREAM_FRAMES;

    // 初始化回声stream
    AF_EchoStream = AudioStream_ctor(&_echoStreamConfig , (const void*)_echoBuf , echoBuf_SizeInBytes);
    APP_ASSERT(AF_EchoStream !=NULL);

// \------------------------------------------------------------
    _outStreamConfig.cellSize = _out_stream_cell_size;
    _outStreamConfig.channelCount = _out_stream_channel_count;
    _outStreamConfig.sampleCountPerFrame = _out_stream_frame_size;
    _outStreamConfig.frameCount_In = 1;
    _outStreamConfig.frameCount_Out = 1;
    _outStreamConfig.frameCount_InternalBuf = _out_stream_frame_count;

    int _outBuf_SizeInBytes = _out_stream_cell_size * _out_stream_channel_count * _out_stream_frame_size * _out_stream_frame_count;

    AF_ClassdStream = AudioStream_ctor(&_outStreamConfig , (const void*)_outBuf , _outBuf_SizeInBytes);
    APP_ASSERT(AF_ClassdStream != NULL);

// ------------------------------------------------------------
    // TODO: 从AudioDevice中获取参数计算
    _audioIn_NeedResample = false;
    _audioOut_NeedResample = false;
    _audioEcho_NeedResample = false;

    if (AF_RECORD_FRAMESIZE == 160 && _ECHOSTREAM_FRAME_SIZE == 480) {
        _audioEcho_NeedResample = true; // 48k->16k
    }

    AF_ResampleInit();

// \------------------------------------------------------------
    AF_AudioOut_Init();
    AF_AudioIn_Init();

    // AF_ClassdInit();
    _audioInDevice->Init();

    // AF_Pdm2pcmInit();
    _audioOutDevice->Init();

    // 状态复位
    AF_SessionStatus = AF_WAVEOUT_SESSION_INACTIVE;

    return;
}
