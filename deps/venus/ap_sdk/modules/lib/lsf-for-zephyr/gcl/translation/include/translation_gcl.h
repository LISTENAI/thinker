
/*
* SPDX-License-Identifier: Apache-2.0
*/
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*发音拼读组件回调事件定义*/
#define TRANSLATION_GCL_CB_EVENT_TEXT_RESULT_STREAM   BIT(0)   /*流式翻译结果事件*/
#define TRANSLATION_GCL_CB_EVENT_TEXT_RESULT_FINAL    BIT(1)   /*最后的翻译结果事件*/

typedef void(*translation_gcl_event_cb_t) (uint32_t event, void *event_data, uint32_t event_data_len, void *priv);

/**
 * @brief 初始化翻译组件
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int translation_gcl_init(void);

/**
 * @brief 逆初始化翻译组件
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int translation_gcl_deinit(void);

/**
 * @brief 就绪翻译模块
 * 
 * @note 该函数会初始化内存块及算法资源，在调用翻译执行接口translation_gcl_text之前，必须调用该函数就绪组件。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_NO_MEM(201) : 没有足够内存
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int translation_gcl_prepare(void);

/**
 * @brief 复位翻译组件
 * 
 * @note 该函数会释放内存块及算法资源，如果有翻译算法正在执行，立即打断算法执行
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * 
 */
extern int translation_gcl_reset(void);


/**
 * @brief 执行文本翻译
 * 
 * @note 该函数调用算法执行文本翻译，翻译结果将通过回调事件（TRANSLATION_GCL_CB_EVENT_TEXT_RESULT）返回。
 *       当执行翻译过程中，调用reset/abort命令，会立即终止当前翻译，并返回翻译结果长度为0。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * @retval -GCL_ERR_INVALID_SIZE(205) : 无效的文本长度
 * 
 */
extern int translation_gcl_text(const char* text);

/**
 * @brief 终止翻译流程
 * 
 * @note 该函数会调用当前的翻译终止流程，如果正在翻译，怎会立即取消当前翻译，并回调返回翻译结果长度为0。
 * 
 * @return GCL_OK : 成功
 * @retval -GCL_ERR_INVALID_STATE(203) : 无效状态
 * @retval -GCL_ERR_COMM_FAIL(209) : 通讯失败
 * @retval -GCL_ERR_INVALID_SIZE(205) : 无效的文本长度
 * 
 */
extern int translation_gcl_text_abort(void);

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
extern int translation_gcl_add_callback(uint32_t events,translation_gcl_event_cb_t cb,void* priv);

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
extern int translation_gcl_remove_callback(translation_gcl_event_cb_t cb);
#ifdef __cplusplus
}
#endif
