/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct{
    float qrcode_thres;
    float qrcode_pixesize;
    float qrcode_probthres;
    float qrcode_nsmthres;
}__attribute__((packed)) qrcode_gcl_params_t;

typedef struct
{
	char  version[64];					/* 引擎版本信息*/
}__attribute__((packed)) qrcode_gcl_info_t;

typedef enum {
    QRCODE_ENGINE_DETECT_RLT = 0,
    QRCODE_ENGINE_RECOGNIZE_RLT,
} rlt_type_e;

/* 二维码识别组件回调事件定义 */
#define QRCODE_CB_EVENT_ENGINE_STARTED         BIT(0)   /* 二维码识别引擎启动 */
#define QRCODE_CB_EVENT_ENGINE_STOPED          BIT(1)   /* 二维码识别引擎停止 */
#define QRCODE_CB_EVENT_ENGINE_STREAM_EVENT    BIT(2)   /* 二维码识别数据流写 */
#define QRCODE_CB_EVENT_ALGO_RLT               BIT(3)   /* 二维码识别算法结果返回 */

typedef void(*qrcode_gcl_event_cb_t) (uint32_t event, void *event_data, uint32_t event_data_len, void *priv);

/**
 * @brief 初始化二维码识别组件
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_init(void);

/**
 * @brief 逆初始化二维码识别组件
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_deinit(void);

/**
 * @brief 就绪二维码识别组件
 * 
 * @note 该函数会初始化内存块及算法资源，在调用qrcode_gcl_start之前，必须调用该函数让组件进入就绪状态。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_prepare(void);

/**
 * @brief 复位二维码识别组件
 * 
 * @note 该函数会释放内存块及算法资源。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_reset(void);

/**
 * @brief 设置组件参数
 * 
 * @note 设置组件参数信息
 * 
 * @param params[in] 存储参数的结构指针
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * 
 */
extern int qrcode_gcl_params_set(qrcode_gcl_params_t* params);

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
extern int qrcode_gcl_info_get(qrcode_gcl_info_t* info);

/**
 * @brief 写入图片数据
 * 
 * @note 该函数可以向engine输入图片数据
 * 
 * @param data[in] 图片数据指针
 * @param len[in] 数据长度
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_stream_write(uint8_t* data, uint32_t len);

/**
 * @brief 触发引擎开始执行算法
 * 
 * @note 该函数会使能引擎进行数据处理，在使能引擎后，数据将自动流入引擎处理。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_engine_start(void);

/**
 * @brief 触发停止引擎执行算法
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_engine_stop(void);

/**
 * @brief 触发引擎执行识别算法
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int qrcode_gcl_engine_recognize(void);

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
extern int qrcode_gcl_add_callback(uint32_t events, qrcode_gcl_event_cb_t cb, void* priv);

/**
 * @brief 移除组件的回调函数
 * 
 * @param cb[in] 待移除的回调函数
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_NOT_SUPPORTED(204) : 无效操作
 * 
 */
extern int qrcode_gcl_remove_callback(qrcode_gcl_event_cb_t cb);

#ifdef __cplusplus
}
#endif
