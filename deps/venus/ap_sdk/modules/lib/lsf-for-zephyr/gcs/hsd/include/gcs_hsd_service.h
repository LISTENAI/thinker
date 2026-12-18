#pragma once

#include "gcs_hsd_types.h"
#include "hsd_gcl.h"

#include <zephyr/types.h>

#ifdef __cplusplus
extern "C" {
#endif

enum hsd_gcs_work_mode {
	HSD_GCS_WORK_MODE_NORMAL = 0, /* 正常模式 */
	HSD_GCS_WORK_MODE_DEBUG,      /* 调试模式 */
};

struct hsd_gcs_info {
	struct {
		const void *data;
		uint32_t width;
		uint32_t height;
	} frame;

	const head_shoulder_detect *results;
	uint32_t results_cnt;
};

typedef void (*hsd_service_gcs_cb_t)(const struct hsd_gcs_info *info);

/**
 * @brief 初始化 hsd_service
 *
 * @retval 0 成功
 */
int hsd_service_gcs_init(void);

/**
 * @brief 逆初始化 hsd_service
 */
void hsd_service_gcs_deinit(void);

/**
 * @brief 开始运行 hsd_service
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int hsd_service_gcs_start(void);

/**
 * @brief 停止运行 hsd_service
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经停止运行
 */
int hsd_service_gcs_stop(void);

/**
 * @brief 设置工作模式
 *
 * @param mode 工作模式
 * @param _ 保留参数，传 NULL
 *
 * @retval 0 成功
 */
int hsd_service_gcs_work_mode_set(enum hsd_gcs_work_mode mode, void *);

/**
 * @brief 配置参数
 *
 * @param params 参数列表
 * @param params_cnt 参数个数
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int hsd_service_gcs_params_set(const struct hsd_param *params, uint32_t params_cnt);

/**
 * @brief 设置结果回调函数
 *
 * @param cb 结果回调函数指针
 */
void hsd_service_gcs_callback(hsd_service_gcs_cb_t cb);

#ifdef __cplusplus
}
#endif
