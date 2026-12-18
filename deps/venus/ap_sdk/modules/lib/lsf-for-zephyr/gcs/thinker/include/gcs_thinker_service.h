#pragma once

#include "thinker_type.h"

#include <zephyr/sys/util.h>
#include <zephyr/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @name 推理选项
 * @{
 */

/** 每次推理都更新形状 */
#define THINKER_GCS_FORWARD_UPDATESHAPE BIT(0)

/**
 * @}
 */

/**
 * @brief 初始化 thinker_service
 *
 * @retval 0 成功
 */
int thinker_service_gcs_init(void);

/**
 * @brief 逆初始化 thinker_service
 */
void thinker_service_gcs_deinit(void);

/**
 * @brief 加载模型
 *
 * @param model 模型数据
 * @param model_size 模型数据大小
 * @param memory_list 返回模型的内存使用清单
 * @param memory_cnt 返回模型的内存使用个数
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int thinker_service_gcs_model_load(const void *model, uint32_t model_size, tMemory **memory_list,
				   uint32_t *memory_cnt);

/**
 * @brief 卸载模型
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int thinker_service_gcs_model_unload(void);

/**
 * @brief 开始运行 thinker_service
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int thinker_service_gcs_start(void);

/**
 * @brief 停止运行 thinker_service
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经停止运行
 */
int thinker_service_gcs_stop(void);

/**
 * @brief 执行一次推理
 *
 * @param inputs 输入数据
 * @param input_cnt 输入数据个数
 * @param outputs 指向输出数据的指针
 * @param output_cnt 指向输出数据个数的指针
 * @param flags 推理选项 (THINKER_GCS_FORWARD_*)
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或未开始运行
 */
int thinker_service_gcs_forward_ex(const tData *inputs, uint32_t input_cnt, tData **outputs,
				   uint32_t *output_cnt, uint32_t flags);

/**
 * @brief 执行一次推理
 *
 * @param inputs 输入数据
 * @param input_cnt 输入数据个数
 * @param outputs 指向输出数据的指针
 * @param output_cnt 指向输出数据个数的指针
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或未开始运行
 */
static inline int thinker_service_gcs_forward(const tData *inputs, uint32_t input_cnt,
					      tData **outputs, uint32_t *output_cnt)
{
	return thinker_service_gcs_forward_ex(inputs, input_cnt, outputs, output_cnt, 0);
}

#ifdef __cplusplus
}
#endif
