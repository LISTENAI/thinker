/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "errno_gcp.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief pcm音频编码类型
 * 
 */
typedef struct {
    int rate;                       // 采样比特率
    int channels;                   // 声道数
    int bits;                       // 比特数
} aplay_gcl_fmt_t;

/**
 * @brief 播放状态枚举类型
 * 
 */
typedef enum{
    APLAY_GCL_UNINIT    = BIT(1),      /* 未初始化 */
    APLAY_GCL_IDLE      = BIT(2),      /* 空闲状态 */
    APLAY_GCL_START     = BIT(3),      /* 开始播放 */
    APLAY_GCL_PAUSE     = BIT(4),      /* 暂停播放 */
    APLAY_GCL_RUNNING   = BIT(5),      /* 正在播放 */
    APLAY_GCL_DONE      = BIT(6),      /* 播放完成 */
    APLAY_GCL_STOPED    = BIT(7),      /* 停止完毕 */
} aplay_gcl_play_state_e;

/**
 * @brief 初始化模块
 *
 * @return  GCL_OK : 初始化成功
 */
int aplay_gcl_init(void);

/**
 * @brief 初始化模块
 *
 * @return  GCL_OK : 初始化成功
 */
int aplay_gcl_deinit(void);

/**
 * @brief aplay_gcl模块设置音量大小
 * 
 * @param vol[in] 音量大小：0~10
 * 
 * @return  GCL_OK : 设置成功
 *          <0 : 设置失败
 */
int aplay_gcl_set_pcm_volume(int vol);

/**
 * @brief aplay_gcl模块设置pcm格式
 * 
 * @param fmt[in] 格式参数
 * 
 * @return  GCL_OK : 设置成功
 *          <0 : 设置失败
 */
int aplay_gcl_set_fmt(aplay_gcl_fmt_t* fmt);

/**
 * @brief aplay_gcl模块开始播放
 * 
 * @return  =0 : 成功
 *          <0 : 失败
 */
int aplay_gcl_start(void);

/**
 * @brief aplay_gcl模块开始播放长音频数据
 * 
 * @param path[in]  pcm数据
 * @param param[in] 播放参数
 * 
 * @return  GCL_OK : 播放成功
 *          <0 : 播放失败
 */
int aplay_gcl_write(char* data, uint32_t len);

/**
 * @brief aplay_gcl模块暂停播放音频数据
 * 
 * @return  GCL_OK : 暂停成功
 *          <0 : 暂停失败
 */
int aplay_gcl_pause(void);

/**
 * @brief aplay_gcl模块恢复播放音频数据
 * 
 * @return  GCL_OK : 恢复成功
 *          <0 : 恢复失败
 */
int aplay_gcl_resume(void);

/**
 * @brief aplay_gcl模块停止播放音频数据
 * 
 * @return  GCL_OK : 停止成功
 *          <0 : 停止失败
 */
int aplay_gcl_stop(void);

/**
 * @brief aplay_gcl模块获取当前播放状态
 * 
 * @return  播放状态枚举类型
 */
aplay_gcl_play_state_e aplay_gcl_get_state(void);


typedef void(*aplay_gcl_event_cb_t) (aplay_gcl_play_state_e state, void *event_data, uint32_t event_data_len, void *arg);
/**
 * @brief aplay_gcl模块设置回调函数
 * 
 * @param state[in] aplay状态
 * @param aplay_event_cb[in] 回调函数指针
 * @param arg[in] 用户自定义参数
 * 
 * @return  GCL_OK : 设置成功
 */
int aplay_gcl_add_callback(aplay_gcl_play_state_e state, aplay_gcl_event_cb_t aplay_event_cb, void *arg);

/**
 * @brief aplay_gcl模块移除回调函数
 * 
 * @param aplay_event_cb[in] 回调函数指针
 * 
 * @return  GCL_OK : 设置成功
 */
int aplay_gcl_remove_callback(aplay_gcl_event_cb_t aplay_event_cb);

/**
 * @brief aplay_gcl模块播放完成停止播放音频
 * 
 * @return  =0 : 停止成功
 *          <0 : 停止失败
 */
int aplay_gcl_play_done_stop(void);

#ifdef __cplusplus
}
#endif
