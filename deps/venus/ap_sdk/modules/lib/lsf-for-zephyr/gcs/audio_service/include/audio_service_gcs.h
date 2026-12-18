/*
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <zephyr/drivers/gpio.h>

/**
 * @brief   PCM 文件默认配置，使用文件系统路径寻址
 */
#define AUDIO_SVC_PCM_FILE_PATH(path)                                                  \
{                                                                                      \
	.format = AUDIO_SVC_FILE_PCM, .file_path = path,                                   \
	.addressing = AUDIO_SVC_FILE_FS_PATH,                                              \
}

/**
 * @brief   PCM 文件默认配置，使用内存绝对地址寻址
 */
#define AUDIO_SVC_PCM_FILE_ADDR(addr, size)                                            \
{                                                                                      \
	.format = AUDIO_SVC_FILE_PCM, .mem.start_addr = addr, .mem.file_size = size,       \
	.addressing = AUDIO_SVC_FILE_MEM_ADDR,                                             \
}

/**
 * @brief   MP3 文件默认配置，使用文件系统路径寻址
 */
#define AUDIO_SVC_MP3_FILE_PATH(path)                                                  \
{                                                                                      \
	.format = AUDIO_SVC_FILE_MP3, .file_path = path,                                   \
	.addressing = AUDIO_SVC_FILE_FS_PATH,                                              \
}

/**
 * @brief   MP3 文件默认配置，使用内存绝对地址寻址
 */
#define AUDIO_SVC_MP3_FILE_ADDR(addr, size)                                            \
{                                                                                      \
	.format = AUDIO_SVC_FILE_MP3, .mem.start_addr = addr, .mem.file_size = size,       \
	.addressing = AUDIO_SVC_FILE_MEM_ADDR,                                             \
}

/**
 * @brief   PCM 默认配置参数
 */
#define AUDIO_SVC_DEFAULT_PCM_CONFIG()                                                 \
{                                                                                      \
	.sample_rate = AUDIO_SVC_PCM_SAMPLE_RATE_16000, .bits = AUDIO_SVC_PCM_BITS_16,     \
	.channels = 1,                                                                     \
}

/**
 * @brief   默认播放配置（只播放，不获取解码后 PCM 音频）
 */
#define AUDIO_SVC_DEFAULT_PLAY_CONFIG()                                                \
{                                                                                      \
	.is_en_play = true, .pcm_callback = NULL, .pcm_callback_arg = NULL,                \
}

/**
 * @brief   默认解码配置（只获取解码后 PCM 音频，不播放）
 */
#define AUDIO_SVC_DEFAULT_DECODE_CONFIG(func, arg)                                     \
{                                                                                      \
	.is_en_play = false, .pcm_callback = func, .pcm_callback_arg = arg,                \
}

/**
 * @brief	Audio Service 事件
 */
typedef enum {
	AUDIO_SVC_EVT_STARTED,        /* 开始 */
	AUDIO_SVC_EVT_FINISHED,       /* 结束 */
	AUDIO_SVC_EVT_CANCEL_STARTED, /* 开始取消 */
	AUDIO_SVC_EVT_CANCELED,       /* 取消完成 */
} audio_svc_gcs_event_e;

/**
 * @brief	Audio Service 事件回调
 */
typedef void (*audio_svc_gcs_event_cb_t)(audio_svc_gcs_event_e event, void *arg);

/**
 * @brief   Audio 服务初始化配置结构
 * 
 * @note	暂时未实现
 */
typedef struct {
	struct gpio_dt_spec *audio_pa_en;           /* Audio 功放使能引脚 */
	uint32_t start_play_delay;                  /* 开始播放延迟(为了解决功放延迟导致丢失音频数据) */
} audio_svc_init_config_t;

/**
 * @brief   PCM 采样率
 */
typedef enum {
	AUDIO_SVC_PCM_SAMPLE_RATE_16000,            /* 16K */
} audio_svc_pcm_sample_rate_t;

/**
 * @brief   PCM 位深
 */
typedef enum {
	AUDIO_SVC_PCM_BITS_16,                      /* 16bit */
} audio_svc_pcm_bit_width_t;

/**
 * @brief   pcm 播放配置
 */
typedef struct {
	audio_svc_pcm_sample_rate_t sample_rate;    /* PCM 采样率 */
	audio_svc_pcm_bit_width_t bits;             /* PCM 位深 */
	int channels;                               /* PCM 声道 */
} audio_svc_pcm_config_t;

/**
 * @brief   音频文件寻址方式
 */
typedef enum {
	AUDIO_SVC_FILE_FS_PATH,                     /* 通过文件系统路径寻址 */
	AUDIO_SVC_FILE_MEM_ADDR,                    /* 通过内存绝对地址寻址 */
} audio_svc_file_addressing_t;

/**
 * @brief   音频文件格式
 */
typedef enum {
	AUDIO_SVC_FILE_PCM,                         /* PCM 格式 */
	AUDIO_SVC_FILE_MP3,                         /* MP3 格式 */
} audio_svc_file_format_t;

/**
 * @brief   音频文件配置
 */
typedef struct {
	audio_svc_file_format_t format;             /* 音频文件格式 */
	audio_svc_file_addressing_t addressing;     /* 音频文件寻址方式 */
	union {
		const char *file_path;                        /* 文件路径 */
		struct {
			const void *start_addr;             /* 文件绝对地址 */
			uint32_t file_size;                 /* 文件大小 */
		} mem;
	};
} audio_svc_file_t;

/**
 * @brief   PCM 数据结构
 *
 * @note    当解码后的音频数据为单声道数据时，数据排布格式如下：
 *              |L| --> |L| --> |L| --> |L|
 *          当解码后的音频数据为双声道数据时，数据排布格式如下：
 *              |L| --> |R| --> |L| --> |R|
 */
typedef struct {
    void *data;                 /* PCM 音频数据 */
    size_t size;                /* PCM 音频数据长度(字节) */
    int bits;                   /* PCM 位深 */
    int channels;               /* PCM 通道 */
    int sample_rate;            /* PCM 采样率 */
} audio_svc_pcm_t;

/**
 * @brief   PCM 音频数据获取回调
 */
typedef void (*audio_svc_pcm_capture_cb_t)(audio_svc_pcm_t *pcm_stream, void *arg);

/**
 * @brief   音频播放配置
 */
typedef struct {
	bool is_en_play;                                  /* 使能播放 */
	audio_svc_pcm_capture_cb_t pcm_callback;          /* PCM 音频数据获取回调 */
	void *pcm_callback_arg;                           /* 回调用户参数 */
} audio_svc_play_config_t;

/**
 * @brief	Audio 服务初始化
 * 
 * @param[in] config    初始化配置结构
 *
 * @return
 * 		GCL_OCK: 初始化成功
 * 		-GCL_ERR_INVALID_STATE: 重复初始化
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int audio_service_gcs_init(audio_svc_init_config_t *config);

/**
 * @brief   Audio 服务逆初始化
 */
void audio_service_gcs_deinit(void);

/**
 * @brief   设置播放音量
 *
 * @param[in] volume    音量
 *
 * @note    暂时未实现
 *
 * @return
 *      GCL_OCK: 设置成功
 *      -GCL_ERR_INVALID_ARG: volume 超出范围
 */
int audio_service_gcs_set_play_volume(int volume);

/**
 * @brief   开始播放原始 PCM 音频
 *
 * @param[in] file      目标文件(文件系统路径/内存地址)
 * @param[in] config    PCM 音频参数配置
 *
 * @note    异步接口
 * @note    暂时不支持取消运行
 *
 * @return
 *      GCL_OK: 开始播放成功
 *      -GCL_ERR_INVALID_ARG: file 或 config 为 NULL, file 或 config 成员配置错误
 *      -GCL_ERR_NOT_FOUND: PCM 音频文件过小
 *      -GCL_ERR_INVALID_STATE: 前一次运行未结束或焦点获取失败
 */
int audio_service_gcs_play_pcm_start(audio_svc_file_t *file, const audio_svc_pcm_config_t *config);

/**
 * @brief   开始播放/解码音频
 *
 * @param[in] file      目标文件(文件系统路径/内存地址)
 * @param[in] config    播放配置
 *
 * @note    异步接口
 * @note    暂时只支持 mp3 格式
 *
 * @return
 *      GCL_OK: 开始播放/解码成功
 *      -GCL_ERR_INVALID_ARG: file 或 config 为 NULL, file 或 config 成员配置错误
 *      -GCL_ERR_NOT_FOUND: 音频文件过小
 *      -GCL_ERR_INVALID_STATE: 前一次运行未结束或焦点获取失败
 */
int audio_service_gcs_play_start(audio_svc_file_t *file, const audio_svc_play_config_t *config);

/**
 * @brief   取消/打断 Audio 播放/解码
 *
 * @return
 *      GCL_OK: 取消成功
 *      -GCL_ERR_INVALID_STATE: 未开始播放
 */
int audio_service_gcs_play_cancel(void);

/**
 * @brief 设置该组件的焦点index，如果不设置，csp_service将不会调用任何焦点管理API.
 *
 * @param[in] index 对应能力的index
 *
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_INVALID_STATE: 未初始化组件
 */
int audio_service_gcs_enable_focus_mgr(uint8_t index);

/**
 * @brief	添加 Audio Service 事件回调
 *
 * @param[in] callback	事件回调
 * @param[in] arg		用户参数
 *
 * @return
 * 		GCL_OK:	添加成功
 * 		-GCL_ERR_INVALID_ARG: callback 为 NULL 或重复添加同一个 callback
 * 		-GCL_ERR_NO_MEM: 没有足够的内存
 */
int audio_service_gcs_add_event_callback(audio_svc_gcs_event_cb_t callback, void *arg);

/**
 * @brief	删除 Audio Service 状态事件回调
 *
 * @param[in] callback	事件回调
 *
 * @return
 * 		GCL_OK:	删除成功
 * 		-GCL_ERR_INVALID_ARG: callback 为 NULL
 * 		-GCL_ERR_NOT_FOUND: 回调不存在
 */
int audio_service_gcs_remove_event_callback(audio_svc_gcs_event_cb_t callback);

#ifdef __cplusplus
}
#endif
