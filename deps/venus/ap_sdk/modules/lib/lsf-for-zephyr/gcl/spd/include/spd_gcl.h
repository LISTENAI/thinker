/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IMAGE_HEIGHT 480
#define IMAGE_WIDTH  640
#define SPD_FRAME_BYTES (IMAGE_WIDTH * IMAGE_HEIGHT)

typedef struct{
	int32_t sbt_alg_en;                 /* 0-SBT OFF; 1-SBT ON (BodyTrack detect) */
	int32_t spd_alg_en;                 /* 0-SPD OFF; 1-SPD ON */
	float sbt_alg_thold;                /* 人体检测阈值 */
	float sbt_lost_count;               /* 人体跟踪允许丢失的次数 */
	float sbt_iou_thold;                /* 人体跟踪过程中融合两框的IOU阈值 */
	float sbt_pixel_thold;              /* 人体检测框像素值大小阈值 */
}__attribute__((packed)) spd_gcl_params_t;

typedef struct
{
	char  version[64];					/* 引擎版本信息*/
}__attribute__((packed)) spd_gcl_info_t;

/* 坐姿检测组件回调事件定义 */
#define SPD_CB_EVENT_ENGINE_STARTED         BIT(0)   /* 坐姿检测引擎启动 */
#define SPD_CB_EVENT_ENGINE_STOPED          BIT(1)   /* 坐姿检测引擎停止 */
#define SPD_CB_EVENT_ENGINE_STREAM_EVENT    BIT(2)   /* 坐姿检测数据流写 */
#define SPD_CB_EVENT_SPD_ALGO_RLT           BIT(3)   /* 坐姿检测算法结果返回 */

typedef void(*spd_gcl_event_cb_t) (uint32_t event, void *event_data, uint32_t event_data_len, void *priv);

/**
 * @brief 初始化坐姿检测组件（SPD）
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int spd_gcl_init(void);

/**
 * @brief 逆初始化坐姿检测组件（SPD）
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int spd_gcl_deinit(void);

/**
 * @brief 就绪坐姿检测组件（SPD）
 * 
 * @note 该函数会初始化内存块及算法资源，在调用spd_gcl_start之前，必须调用该函数让组件进入就绪状态。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int spd_gcl_prepare(void);

/**
 * @brief 复位坐姿检测组件（SPD）
 * 
 * @note 该函数会释放内存块及算法资源。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int spd_gcl_reset(void);

/**
 * @brief 设置组件参数
 * 
 * @note 设置组件参数信息，该参数项将在组件进入就绪态时生效（调用spd_gcl_prepare（））。
 * 
 * @param params[in] 存储参数的结构指针
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * 
 */
extern int spd_gcl_params_set(spd_gcl_params_t* params);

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
extern int spd_gcl_info_get(spd_gcl_info_t* info);

/**
 * @brief 写入图片数据
 * 
 * @note 该函数可以像engine输入图片数据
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
extern int spd_gcl_stream_write(uint8_t* data,uint32_t len);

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
extern int spd_gcl_engine_start(void);

/**
 * @brief 触发停止引擎执行算法
 * 
 * @note 该函数会触发引擎停止执行坐姿检测、人体检测、行为检测。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int spd_gcl_engine_stop(void);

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
extern int spd_gcl_add_callback(uint32_t events,spd_gcl_event_cb_t cb,void* priv);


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
extern int spd_gcl_remove_callback(spd_gcl_event_cb_t cb);

#ifdef __cplusplus
}
#endif
