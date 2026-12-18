/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	RECORD_GCL_SAMPLE_RATE_16K,   /* 16KHz 采样率 */
}record_gcl_sample_rate_e;

typedef enum {
	RECORD_GCL_ONE_CHANNEL,				/* 一个声道 */
}record_gcl_num_channels_e;

typedef enum {
	RECORD_GCL_SAMPLE_DEPTH_16BITS, 	/* 16bits */
}record_gcl_sample_depth_e;

/**
 * @brief 录音配置
 * 
 */
typedef struct {
	record_gcl_sample_rate_e sample_rate;		/* 采样率 */
	record_gcl_num_channels_e num_channels;	/* 声道数 */
	record_gcl_sample_depth_e sample_depth;	/* 采样深度 */
}record_gcl_config_t;

/**
 * @brief 录音回调事件
 * 
 */
typedef enum {
	RECORD_GCL_EVENT_START = (1 << 0),   /* 录音开始事件 */
	RECORD_GCL_EVENT_DATA =  (1 << 1),   /* 录音数据回调事件 */
	RECORD_GCL_EVENT_STOP =  (1 << 2),   /* 录音结束事件 */
}record_gcl_event_e;

/**
 * @brief 
 * 
 */
typedef void(*record_gcl_event_cb_t) (record_gcl_event_e event, void *event_data, uint32_t event_data_len, void *arg);

/**  
* @brief 录音初始化
* 
* @param config[in] 指向record配置的指针 
* 
* @return GCL_OK : 初始化成功
* @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
* @retval -GCL_ERR_INVALID_ARG(202) : 参数错误
* @retval -GCL_ERR_NOT_SUPPORTED(204) : 操作或功能不支持
*/
int record_gcl_init(record_gcl_config_t *config);

/**  
* @brief 增加录音回调函数
* 
* @param record_event[in] record_gcl_event_e类型
* @param record_event_cb[in] record_gcl_event_cb_t类型的函数
* @param arg[in] 用户自定义参数
* 
* @return GCL_OK : 成功
* @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
* @retval -GCL_ERR_INVALID_ARG(202) : 参数错误
*/
int record_gcl_add_callback(record_gcl_event_e record_event, record_gcl_event_cb_t record_event_cb, void *arg);

/**  
* @brief 移除录音回调函数
* 
* @return GCL_OK : 成功
* @retval -GCL_ERR_INVALID_ARG(202) : 参数错误()
* @retval -GCL_ERR_NOT_FOUND(206) : 未找打回调函数
*/
int record_gcl_remove_callback(record_gcl_event_cb_t record_event_cb);

/**  
* @brief 开始录音
* 
* @return GCL_OK : 成功
* @retval -GCL_ERR_INVALID_ARG(202) : 参数错误
* @retval -GCL_ERR_INVALID_STATE(203) : 错误状态
*/
int record_gcl_start(void);

/**  
* @brief 停止录音
* 
* @return GCL_OK : 成功
* @retval -GCL_ERR_INVALID_ARG(202) : 参数错误
* @retval -GCL_ERR_INVALID_STATE(203) : 错误状态
*/
int record_gcl_stop(void);

/**  
* @brief 录音逆初始化
* 
* @note 只要返回，就表示操作成功
*/
void record_gcl_deinit(void);

/**  
* @brief 录音通信接口初始化
* 
* @note 
*/
int init_urpc_record(void);
#ifdef __cplusplus
}
#endif