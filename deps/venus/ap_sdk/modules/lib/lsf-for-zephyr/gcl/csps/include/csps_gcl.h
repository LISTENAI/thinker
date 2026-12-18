
/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*CSPS组件音频帧大小 BYTES*/
#define CSPS_FRAME_BYTES    (320)

typedef struct{

    int32_t alg_csps_en;                 /* 0-CSPS OFF; 1-CSPS ON */
    int32_t alg_vad_en;                 /* 0-VAD OFF; 1-VAD ON */
    int32_t alg_vad_threshold;          /* Vad门限 */
    int32_t alg_vad_gap;                /* Vad的末端点GAP */
    int32_t csp_type;                   /* 0: en; 1: cn*/
    int32_t adc_a_gain;                 /* ADC 模块的模拟增益*/
    int32_t adc_d_gain;                 /* ADC 模块的数字增益*/
    int32_t stream_cut_front_ms;        /* 裁剪启动后音频数据的长度，单位为ms*/
    int32_t stream_cut_last_ms;         /* 裁剪停止前音频数据的长度，单位为ms*/
    int32_t stream_direction;           /* 音频流方向，0：Capture使用MIC采集音频，1：playback外部输入音频*/
    int32_t stream_channel_index;       /* 录音通道号，0:左声道有效，1：右声道有效*/
    
}__attribute__((packed)) csps_gcl_params_t;

typedef struct _TCspInfo
{
	int32_t mlp_res_type;				/* 引擎声学模型类型*/
	char  version[64];					/* 引擎版本信息*/
}__attribute__((packed)) csps_gcl_info_t;

/*发音评测组件回调事件定义*/
#define CSPS_CB_EVENT_STREAM_UPDATE   BIT(0)   /*音频数据流更新*/
#define CSPS_CB_EVENT_ENGINE_STARTED  BIT(1)   /*发音评测引擎启动*/
#define CSPS_CB_EVENT_ENGINE_STOPED   BIT(2)   /*发音评测引擎停止*/
#define CSPS_CB_EVENT_ENGINE_ABORTED  BIT(3)   /*发音评测引擎终止*/
#define CSPS_CB_EVENT_ENGINE_RLT      BIT(4)   /*发音评测引擎结果返回*/
#define CSPS_CB_EVENT_ENGINE_VAD_BEGIN  BIT(5) /*VAD检测起始*/
#define CSPS_CB_EVENT_ENGINE_VAD_END    BIT(6) /*VAD检测结束*/
#define CSPS_CB_EVENT_ENGINE_WR_ERR    BIT(7) /*算法引擎数据写入出错*/

typedef void(*csps_gcl_event_cb_t) (uint32_t event, void *event_data, uint32_t event_data_len, void *priv);

/**
 * @brief 初始化发音评测组件（CSPS）
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_init(void);

/**
 * @brief 逆初始化发音评测组件（CSPS）
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_deinit(void);

/**
 * @brief 就绪发音评测组件（CSPS）
 * 
 * @note 该函数会初始化内存块及算法资源，在调用csps_gcl_start之前，必须调用该函数让组件进入就绪状态。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_prepare(void);

/**
 * @brief 复位发音评测组件（CSPS）
 * 
 * @note 该函数会释放内存块及算法资源。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_reset(void);

/**
 * @brief 设置评测功能
 * 
 * @note 拼音or句子等 cspsv2.0中文评测算法版本才支持
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_set_read_type(uint32_t type);

/**
 * @brief 启动发音评测组件（CSPS）
 * 
 * @note 该函数会启动发音评测组件，同步会启动音频流传输
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_start(void);

/**
 * @brief 停止发音评测组件（CSPS）
 * 
 * @note 该函数会停止发音评测组件，同步会停止音频流传输
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_stop(void);

/**
 * @brief 获取组件参数信息
 * 
 * @note 该函数会获取组件参数信息，在设置参数前，建议先使用该函数获取组件当前参数。
 * 
 * @param params[out] 存储参数的结构指针
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * 
 */
extern int csps_gcl_params_get(csps_gcl_params_t* params);

/**
 * @brief 设置组件参数
 * 
 * @note 设置组件参数信息，该参数项将在组件进入就绪态时生效（调用csps_gcl_prepare（））。
 * 
 * @param params[in] 存储参数的结构指针
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * 
 */
extern int csps_gcl_params_set(csps_gcl_params_t* params);

/**
 * @brief 获取组件版本信息
 * 
 * @param info[out] 存储版本信息的结构指针
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_info_get(csps_gcl_info_t* info);

/**
 * @brief 写入音频数据
 * 
 * @note 只有当参数（stream_direction）设置为1（playback）时，可以使用该接口向engine输入音频数据
 * 
 * @param data[in] 音频数据指针
 * @param len[in] 数据长度，固定为CSPS_FRAME_BYTES（320 bytes）
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_stream_write(uint8_t* data,uint32_t len);

/**
 * @brief 触发算法引擎开始执行
 * 
 * @note 该函数会使能评测引擎进行数据处理，在使能引擎后，音频流数据将自动流入引擎处理。
 * 
 * @param phonetic[in] 待评测音标字符串
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_engine_trigger_start(const char* phonetic);


/**
 * @brief 触发停止评测引擎
 * 
 * @note 该函数会触发评测引擎停止评测、计算评测结果并返回。结果将通过异步通知事件进行返回
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_engine_trigger_stop(void);

/**
 * @brief 触发终止评测引擎
 * 
 * @note 该函数会触发终止评测引擎，终止后，评测引擎将直接退出。终止结果将通过异步事件通知应用层。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int csps_gcl_engine_trigger_abort(void);

/**
 * @brief 给组件增加事件回调函数
 * 
 * @param events[in] 待增加的事件位，可以同步注册多个事件位;
 * @param     cb[in] 回调的函数指针;
 * @param   priv[in] 回调函数的私有数据指针;
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * 
 */
extern int csps_gcl_add_callback(uint32_t events,csps_gcl_event_cb_t cb,void* priv);


/**
 * @brief 移除组件的毁掉函数
 * 
 * @param cb[in] 待移除的回调函数
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_NOT_SUPPORTED(204) : 无效操作
 * 
 * 
 */
extern int csps_gcl_remove_callback(csps_gcl_event_cb_t cb);

#ifdef __cplusplus
}
#endif
