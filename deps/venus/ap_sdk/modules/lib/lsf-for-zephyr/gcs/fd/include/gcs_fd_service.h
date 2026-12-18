#pragma once

#include "face_recog_result.h"

#include <zephyr/sys/util.h>
#include <zephyr/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	GCS_FD_STATUS_UNINIT = 0,
	GCS_FD_STATUS_INIT,
	GCS_FD_STATUS_RUNNING,
	GCS_FD_STATUS_PAUSE,
} gcs_fd_status_e;

typedef enum {
	FD_GCS_WORK_MODE_NORMAL = 0, /* 正常模式 */
	FD_GCS_WORK_MODE_DEBUG,	     /* 调试模式 */
} fd_gcs_work_mode_e;

typedef enum {
	FD_GCS_EVENT_RESULT = 0,
} fd_gcs_event_e;

typedef struct {
	fd_gcs_event_e event;
	size_t len;
	void *data;
} fd_gcs_msg_t;

typedef struct {
	/**
	 * 检测框最终门限
	 * 数据类型: float
	 * 范围: (0, 1)
	 */
	float fd_face_detect_thres;

	/**
	 * 检测框最小像素值门限
	 * 数据类型: float
	 * 范围: (0, 640)
	 */
	float fd_face_detect_pixesize;

	/**
	 * 检测框初选门限
	 * 数据类型: float
	 *
	 * 备注: 内部使用
	 */
	float fd_face_detect_probthres;

	/**
	 * 检测框极大值抑制门限
	 * 数据类型: float
	 * 范围:(0, 1)
	 * 备注：不建议修改
	 */
	float fd_face_detect_nsmthres;

	float fd_face_align_thres;

	/**
	 * 质量检测偏航角门限
	 * 数据类型: float
	 * 范围: (0, 180)
	 */
	float fd_face_align_yawthres;

	/**
	 * 质量检测俯仰角门限
	 * 数据类型: float
	 * 范围: (0, 180)
	 */
	float fd_face_align_pitchthres;

	/**
	 * 质量检测翻滚角门限
	 * 数据类型: float
	 * 范围: (0, 180)
	 */
	float fd_face_align_rollthres;

	float fd_face_verify_thres;

	/**
	 * REGU_A参数
	 * 数据类型: float
	 * 范围: 无
	 * 备注：不建议修改
	 */
	float fd_face_verify_regu_a;

	/**
	 * REGU_B参数
	 * 数据类型: float
	 * 范围: 无
	 * 备注：不建议修改
	 */
	float fd_face_verify_regu_b;

	/**
	 * ROI外扩比例
	 * 数据类型: float
	 * 范围: (0, 1)
	 */
	float fd_anti_spoofing_enlarge_scale;

	/**
	 * 活体识别门限
	 * 数据类型: float
	 * 范围: [0, 1)
	 * 备注：0表示关闭活体检测
	 */
	float fd_anti_spoofing_thres;

	/**
	 * 人脸识别方向
	 * 数据类型: uint32_t
	 * 范围： [0, 1]
	 * 备注： 0：表示横屏，1：表示竖屏
	 */
	uint32_t fd_face_transpose;
} __packed fd_service_gcs_params_t;

typedef struct {
	uint32_t feature_dim;
	float feature[MAX_FEATURE_DIMS];
} fd_feature_t;

typedef ifr_face_recog_result_t fd_fact_t;

typedef struct {
	struct {
		const void *data;
		uint32_t width;
		uint32_t height;
	} frame;

	const fd_fact_t *face;
} fd_info_t;

typedef void (*fd_service_gcs_cb)(const fd_info_t *info);

/**
 * @brief 初始化 fd_service
 *
 * @retval 0 成功
 */
int fd_service_gcs_init(void);

/**
 * @brief 逆初始化 fd_service
 */
void fd_service_gcs_deinit(void);

/**
 * @brief 设置工作模式
 *
 * @param mode 工作模式
 * @param _ 保留参数，传 NULL
 * @retval 0 成功
 */
int fd_service_gcs_work_mode_set(fd_gcs_work_mode_e mode, void *);

/**
 * @brief 设置灰度模式
 *
 * @param gray 是否将图像转为灰度图
 * @retval 0 成功
 */
int fd_service_gcs_gray_mode_set(bool gray);

/**
 * @brief 配置参数
 *
 * @param params 存储参数的结构体指针
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int fd_service_gcs_params_set(const fd_service_gcs_params_t *params);

/**
 * @brief 获取当前配置参数
 *
 * @param params 存储参数的结构体指针
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 */
int fd_service_gcs_params_get(fd_service_gcs_params_t *params);

/**
 * @brief 开始运行 fd_service
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经开始运行
 * @retval -GCL_ERR_BUSY 摄像头设备未就绪
 */
int fd_service_gcs_start(void);

/**
 * @brief 停止运行 fd_service
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经停止运行
 */
int fd_service_gcs_stop(void);

/**
 * @brief 最大特征数
 */
#define FEATURES_MAX_COUNT 10

/**
 * @brief 从外部加载特征库
 *
 * @param features 特征库
 * @param count 特征数
 *
 * @retval 0 成功
 * @retval -GCL_ERR_NO_MEM 特征数超过 FEATURES_MAX_COUNT 或内存不足
 */
int fd_service_gcs_features_load(const fd_feature_t *features, uint32_t count);

/**
 * @brief 导出特征库
 *
 * @param features 特征库，需预先按 FEATURES_MAX_COUNT 分配内存
 * @param count 特征数
 *
 * @retval 0 成功
 */
int fd_service_gcs_features_dump(fd_feature_t *features, uint32_t *count);

/**
 * @brief 捕获当前特征，并存储到内部特征库中
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经停止运行
 * @retval -GCL_ERR_NOT_FOUND 当前帧未检测到人脸
 */
int fd_service_gcs_feature_capture(void);

/**
 * @brief 从当前特征库中对比特征，并返回最相似的特征的索引和分数
 *
 * @param index 最相似的特征的索引
 * @param score 最相似的特征的分数
 *
 * @retval 0 成功
 * @retval -GCL_ERR_INVALID_STATE 服务未初始化或已经停止运行
 */
int fd_service_gcs_feature_compare(uint32_t *index, float *score);

/**
 * @brief 设置结果回调函数
 *
 * @param cb 结果回调函数指针
 */
void fd_service_gcs_callback(fd_service_gcs_cb cb);

#ifdef __cplusplus
}
#endif
