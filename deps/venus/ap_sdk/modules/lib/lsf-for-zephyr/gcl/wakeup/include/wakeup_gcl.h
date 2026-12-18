/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct{

}__attribute__((packed)) wakeup_gcl_params_t;

/* 语音唤醒组件回调事件定义 */
#define WAKEUP_CB_EVENT_ENGINE_STARTED         BIT(0)   /* 语音唤醒引擎启动 */
#define WAKEUP_CB_EVENT_ENGINE_STOPED          BIT(1)   /* 语音唤醒引擎停止 */
#define WAKEUP_CB_EVENT_ALGO_RLT               BIT(2)   /* 语音唤醒结果返回 */
#define WAKEUP_CB_EVENT_STREAM_UPDATE          BIT(3)   /* 音频数据流更新 */
#define WAKEUP_CB_EVENT_ENGINE_PAUSED          BIT(4)   /* 语音唤醒引擎暂停 */
#define WAKEUP_CB_EVENT_ENGINE_MODE_CHANGED    BIT(5)   /* 语音唤醒引擎切换模式完成 */

#define MIC_BMP_LEFT        (0x1 << 0)
#define MIC_BMP_RIGHT       (0x1 << 1)
#define MIC_BMP_STEREO      (MIC_BMP_RIGHT | MIC_BMP_LEFT)

typedef void(*wakeup_gcl_event_cb_t) (uint32_t event, void *event_data, uint32_t event_data_len, void *priv);

/**
 * @brief 初始化语言唤醒组件
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_init(void);

/**
 * @brief 逆初始化语音唤醒组件
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_deinit(void);

/**
 * @brief 就绪语音唤醒组件
 * 
 * @note 该函数会初始化内存块及算法资源，在调用wakeup_gcl_start之前，必须调用该函数让组件进入就绪状态。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_prepare(void);

/**
 * @brief 复位语音唤醒组件
 * 
 * @note 该函数会释放内存块及算法资源。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_reset(void);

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
extern int wakeup_gcl_params_set(wakeup_gcl_params_t* params);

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
extern int wakeup_gcl_engine_start(void);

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
extern int wakeup_gcl_engine_stop(void);

/**
 * @brief 触发停止音频流传给算法引擎
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_stream_pause(void);

/**
 * @brief 恢复音频流
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_stream_resume(void);

/**
 * @brief 切换引擎为未唤醒状态
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_switch_engine_state_unwakeup(void);

/**
 * @brief 设置MIC增益
 * 
 * @param    adc_index[in] 0-ADC01  1-ADC23;
 * @param          bmp[in] 设置声道;
 *      #define MIC_BMP_LEFT        (0x1 << 0)
 *      #define MIC_BMP_RIGHT       (0x1 << 1)
 *      #define MIC_BMP_STEREO      (MIC_BMP_RIGHT | MIC_BMP_LEFT)
 * @param gain_a_val_l[in] 左声道模拟增益;
 * @param gain_d_val_l[in] 左声道数字增益;
 * @param gain_a_val_r[in] 右声道模拟增益;
 * @param gain_d_val_r[in] 右声道数字增益;
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_set_mic_gain(uint8_t adc_index, uint8_t bmp,int8_t gain_a_val_l,int8_t gain_d_val_l,int8_t gain_a_val_r,int8_t gain_d_val_r);

/**
 * @brief 设置回采增益
 * 
 * @param          bmp[in] 设置声道;
 *      #define MIC_BMP_LEFT        (0x1 << 0)
 *      #define MIC_BMP_RIGHT       (0x2 << 1)
 *      #define MIC_BMP_STEREO      (0x3 << 0)
 * @param gain_a_val_l[in] 左声道模拟增益;
 * @param gain_d_val_l[in] 左声道数字增益;
 * @param gain_a_val_r[in] 右声道模拟增益;
 * @param gain_d_val_r[in] 右声道数字增益;
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_set_ref_gain(uint8_t bmp,int8_t gain_a_val_l,int8_t gain_d_val_l,int8_t gain_a_val_r,int8_t gain_d_val_r);

/**
 * @brief 设置是否使能调试模式
 * 
 * @param enable[in] 0，不使能；1，使能
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_ARG(202) : 错误参数
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int wakeup_gcl_set_debug_mode(uint8_t enable);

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
extern int wakeup_gcl_add_callback(uint32_t events, wakeup_gcl_event_cb_t cb, void* priv);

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
extern int wakeup_gcl_remove_callback(wakeup_gcl_event_cb_t cb);

#ifdef __cplusplus
}
#endif
