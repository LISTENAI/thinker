#include "errno_gcp.h"
#include "face_recog_result.h"
#include "fd_gcl.h"
#include "gcl_heap.h"
#include "gcs_fd_service.h"

#include <stdio.h>

#include <zephyr/device.h>
#include <zephyr/drivers/video.h>
#include <zephyr/kernel.h>

#include <drivers/csk6_video_extend.h>

#if defined(CONFIG_WEBUSB_DEBUG)
#include "gcl_webusb.h"
#include "gcl_webusb_listenai_protocol.h"
#endif /* CONFIG_WEBUSB_DEBUG */

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(gcs_fd_service, CONFIG_LOG_DEFAULT_LEVEL);

#define VIDEO_DEV DT_NODELABEL(dvp)

#define VBUF_NUM     CONFIG_VIDEO_BUFFER_POOL_NUM_MAX
#define IMAGE_WIDTH  640
#define IMAGE_HEIGHT 480

static K_MUTEX_DEFINE(m_mutex);
static K_SEM_DEFINE(m_sem_wait_result, 0, 1);
static K_SEM_DEFINE(m_sem_wait_compare_score, 0, 1);
static K_SEM_DEFINE(m_sem_wait_video_stop, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_start, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_stop, 0, 1);

K_MSGQ_DEFINE(fd_gcs_msgq, sizeof(fd_gcs_msg_t), 10, 4);

static K_THREAD_STACK_DEFINE(task_stack, CONFIG_GCS_FD_SERVICE_TASK_STACK_SIZE);
static struct k_thread gcs_fd_task_thread;
static k_tid_t task_kid;
static void gcs_fd_task_process(void *, void *, void *);

static K_THREAD_STACK_DEFINE(event_stack, CONFIG_GCS_FD_SERVICE_EVENT_STACK_SIZE);
static struct k_thread gcs_fd_event_thread;
static k_tid_t event_kid;
static void gcs_fd_event_process(void *, void *, void *);

typedef struct {
	uint16_t width;
	uint16_t height;
	uint32_t length;
	uint8_t *data;
} __packed frame_t;

typedef struct {
	gcs_fd_status_e state;
	fd_gcs_work_mode_e mode;
	bool gray;

	fd_fact_t faces[MAX_DETECT_FACES];
	uint32_t face_cnt;

	struct {
		float *feature;
		uint32_t feature_dim;
	} features[FEATURES_MAX_COUNT];
	uint32_t feature_cnt;

	uint32_t compare_result_index;
	float compare_result_score;

	fd_info_t info;
	fd_service_gcs_cb info_cb;
} fd_gcs_handle_t;

static fd_gcs_handle_t fd_handle = {
	.state = GCS_FD_STATUS_UNINIT,
};

const struct device *video;

#if defined(CONFIG_WEBUSB_DEBUG)
#define WEBUSB_IMAGE_DIVISOR (5)

#define RESAMPLE_WIDTH	(IMAGE_WIDTH / WEBUSB_IMAGE_DIVISOR)
#define RESAMPLE_HEIGHT (IMAGE_HEIGHT / WEBUSB_IMAGE_DIVISOR)
#define RESAMPLE_BYTES	(RESAMPLE_WIDTH * RESAMPLE_HEIGHT * 3)

static K_THREAD_STACK_DEFINE(webusb_work_q_stack_area, KB(4));
static struct k_work_q webusb_work_q;
static struct k_work webusb_work;

static atomic_t webusb_busy;
static K_SEM_DEFINE(m_sem_wait_send_result, 0, 1);

static uint8_t *webusb_img;
static face_t webusb_face;
static char webusb_text[500];
static char webusb_msg[500];

static void webusb_downsample(const uint8_t *src);
#endif /* CONFIG_WEBUSB_DEBUG */

static int video_device_init(void)
{
	struct video_format fmt;
	struct video_caps caps;
	struct video_buffer *buffers[VBUF_NUM];
	size_t bsize;
	int i = 0;

	video = DEVICE_DT_GET(VIDEO_DEV);
	if (video == NULL) {
		LOG_ERR("video device is not ready");
		return -GCL_ERR_NOT_FOUND;
	}

	if (video_get_caps(video, VIDEO_EP_OUT, &caps)) {
		LOG_ERR("video_get_caps failed");
		return -GCL_ERR_NOT_SUPPORTED;
	}

	while (caps.format_caps[i].pixelformat) {
		const struct video_format_cap *fcap = &caps.format_caps[i];
		LOG_DBG("  %c%c%c%c width [%u; %u; %u] height [%u; %u; %u]",
			(char)fcap->pixelformat, (char)(fcap->pixelformat >> 8),
			(char)(fcap->pixelformat >> 16), (char)(fcap->pixelformat >> 24),
			fcap->width_min, fcap->width_max, fcap->width_step, fcap->height_min,
			fcap->height_max, fcap->height_step);
		i++;
	}

	fmt.pixelformat = VIDEO_PIX_FMT_VYUY;
	fmt.width = IMAGE_WIDTH;
	fmt.height = IMAGE_HEIGHT;
	fmt.pitch = fmt.width * 2;
	if (video_set_format(video, VIDEO_EP_OUT, &fmt)) {
		LOG_ERR("Unable to set video format");
		return -GCL_ERR_NOT_SUPPORTED;
	}

	bsize = fmt.height * fmt.pitch;
	for (i = 0; i < ARRAY_SIZE(buffers); i++) {
		LOG_DBG("Alloc vide buffer: %d", bsize);
		buffers[i] = video_buffer_alloc(bsize);
		if (buffers[i] == NULL) {
			LOG_ERR("Unable to alloc video buffer");
			return -GCL_ERR_NO_MEM;
		}
		video_enqueue(video, VIDEO_EP_OUT, buffers[i]);
	}

	return GCL_OK;
}

static void fd_gcl_event_cb(uint32_t event, void *data, size_t len, void *priv)
{
	fd_gcs_msg_t msg;

	if (event == FD_CB_EVENT_STARTED) {
		k_sem_give(&m_sem_wait_engine_start);
	} else if (event == FD_CB_EVENT_STOPPED) {
		k_sem_give(&m_sem_wait_engine_stop);
	} else if (event == FD_CB_EVENT_RESULT) {
		uint32_t result_cnt;
		memcpy(&result_cnt, data, sizeof(uint32_t));
		if (result_cnt > MAX_DETECT_FACES) {
			LOG_ERR("Invalid result_cnt: %d ", result_cnt);
			return;
		}

		uint8_t *ptr = (uint8_t *)data + sizeof(uint32_t);
		for (uint32_t i = 0; i < result_cnt; i++) {
			memcpy(&fd_handle.faces[i], ptr, sizeof(fd_fact_t));
			ptr += sizeof(fd_fact_t);
		}

		fd_handle.face_cnt = result_cnt;
		fd_handle.info.face = result_cnt > 0 ? &fd_handle.faces[0] : NULL;

		msg.event = FD_GCS_EVENT_RESULT;
		k_msgq_put(&fd_gcs_msgq, &msg, K_NO_WAIT);
	} else if (event == FD_CB_EVENT_COMPARE_SCORE) {
		memcpy(&fd_handle.compare_result_index, &((uint8_t *)data)[0], sizeof(uint32_t));
		memcpy(&fd_handle.compare_result_score, &((uint8_t *)data)[4], sizeof(float));
		k_sem_give(&m_sem_wait_compare_score);
	}
}

int fd_service_gcs_init(void)
{
	int ret;

	if (fd_handle.state != GCS_FD_STATUS_UNINIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = fd_gcl_init();
	if (ret) {
		LOG_ERR("fd_gcl_init failed, ret=%d", ret);
		return ret;
	}

	ret = fd_gcl_add_callback(FD_CB_EVENT_STARTED | FD_CB_EVENT_STOPPED | FD_CB_EVENT_STREAM |
					  FD_CB_EVENT_RESULT | FD_CB_EVENT_COMPARE_SCORE,
				  fd_gcl_event_cb, NULL);
	if (ret) {
		LOG_ERR("fd_gcl_add_callback failed, ret=%d", ret);
		return ret;
	}

	ret = video_device_init();
	if (ret) {
		LOG_ERR("video_device_init failed, ret=%d", ret);
		return ret;
	}

	event_kid = k_thread_create(&gcs_fd_event_thread, event_stack,
				    K_THREAD_STACK_SIZEOF(event_stack), gcs_fd_event_process, NULL,
				    NULL, NULL, CONFIG_GCS_FD_SERVICE_EVENT_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(&gcs_fd_event_thread, "gcs_fd_event_thread");

	fd_handle.state = GCS_FD_STATUS_INIT;

	return GCL_OK;
}

void fd_service_gcs_deinit(void)
{
	struct video_buffer *vbuf;

	fd_gcl_remove_callback(fd_gcl_event_cb);

#if defined(CONFIG_WEBUSB_DEBUG)
	if (webusb_img != NULL) {
		gcl_heap_free(webusb_img);
	}
#endif /* CONFIG_WEBUSB_DEBUG */

	fd_gcl_deinit();

	video_stream_stop(video);
	while (0 == video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000))) {
		LOG_DBG("Release video buffer");
		video_buffer_release(vbuf);
	}

	k_thread_abort(event_kid);
	k_thread_join(event_kid, K_FOREVER);

	for (uint32_t i = 0; i < fd_handle.feature_cnt; i++) {
		if (fd_handle.features[i].feature != NULL) {
			gcl_heap_free(fd_handle.features[i].feature);
		}
	}

	fd_handle.state = GCS_FD_STATUS_UNINIT;
}

int fd_service_gcs_work_mode_set(fd_gcs_work_mode_e mode, void *)
{
#if defined(CONFIG_WEBUSB_DEBUG)
	if (mode == FD_GCS_WORK_MODE_DEBUG) {
		if (webusb_img == NULL) {
			webusb_img = gcl_heap_caps_malloc(
				RESAMPLE_BYTES, GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
		}

		if (webusb_img == NULL) {
			LOG_ERR("webusb_img malloc failed");
		}
	} else {
		if (webusb_img != NULL) {
			gcl_heap_free(webusb_img);
		}
	}
#endif /* CONFIG_WEBUSB_DEBUG */

	fd_handle.mode = mode;

	return GCL_OK;
}

int fd_service_gcs_gray_mode_set(bool gray)
{
	fd_handle.gray = gray;
	return GCL_OK;
}

int fd_service_gcs_params_set(const fd_service_gcs_params_t *params)
{
	fd_gcl_params_t gcl_params;

	if (fd_handle.state != GCS_FD_STATUS_INIT) {
		LOG_ERR("fd service is not init");
		return -GCL_ERR_INVALID_STATE;
	}

	gcl_params.fd_face_detect_thres = params->fd_face_detect_thres;
	gcl_params.fd_face_detect_pixesize = params->fd_face_detect_pixesize;
	gcl_params.fd_face_detect_probthres = params->fd_face_detect_probthres;
	gcl_params.fd_face_detect_nsmthres = params->fd_face_detect_nsmthres;
	gcl_params.fd_face_align_thres = params->fd_face_align_thres;
	gcl_params.fd_face_align_yawthres = params->fd_face_align_yawthres;
	gcl_params.fd_face_align_pitchthres = params->fd_face_align_pitchthres;
	gcl_params.fd_face_align_rollthres = params->fd_face_align_rollthres;
	gcl_params.fd_face_verify_thres = params->fd_face_verify_thres;
	gcl_params.fd_face_verify_regu_a = params->fd_face_verify_regu_a;
	gcl_params.fd_face_verify_regu_b = params->fd_face_verify_regu_b;
	gcl_params.fd_anti_spoofing_enlarge_scale = params->fd_anti_spoofing_enlarge_scale;
	gcl_params.fd_anti_spoofing_thres = params->fd_anti_spoofing_thres;
	gcl_params.fd_face_transpose = params->fd_face_transpose;

	/* 水平翻转 */
	if(gcl_params.fd_face_transpose == 1){
		uint8_t value = 1;
		int ret = video_set_ctrl(video, VIDEO_CID_HFLIP, (void *)&value);
		if(ret){
			LOG_ERR("failed to set camera hflip control, ret: %d", ret);
		}
	}

	return fd_gcl_params_set(&gcl_params);
}

int fd_service_gcs_params_get(fd_service_gcs_params_t *params)
{
	int ret;
	fd_gcl_params_t gcl_params;

	if (fd_handle.state != GCS_FD_STATUS_INIT) {
		LOG_ERR("fd service is not init");
		return -GCL_ERR_INVALID_STATE;
	}

	ret = fd_gcl_params_get(&gcl_params);
	if (ret) {
		LOG_ERR("fd_gcl_params_get failed, ret=%d", ret);
		return ret;
	}

	params->fd_face_detect_thres = gcl_params.fd_face_detect_thres;
	params->fd_face_detect_pixesize = gcl_params.fd_face_detect_pixesize;
	params->fd_face_detect_probthres = gcl_params.fd_face_detect_probthres;
	params->fd_face_detect_nsmthres = gcl_params.fd_face_detect_nsmthres;
	params->fd_face_align_thres = gcl_params.fd_face_align_thres;
	params->fd_face_align_yawthres = gcl_params.fd_face_align_yawthres;
	params->fd_face_align_pitchthres = gcl_params.fd_face_align_pitchthres;
	params->fd_face_align_rollthres = gcl_params.fd_face_align_rollthres;
	params->fd_face_verify_thres = gcl_params.fd_face_verify_thres;
	params->fd_face_verify_regu_a = gcl_params.fd_face_verify_regu_a;
	params->fd_face_verify_regu_b = gcl_params.fd_face_verify_regu_b;
	params->fd_anti_spoofing_enlarge_scale = gcl_params.fd_anti_spoofing_enlarge_scale;
	params->fd_anti_spoofing_thres = gcl_params.fd_anti_spoofing_thres;
	params->fd_face_transpose = gcl_params.fd_face_transpose;

	return GCL_OK;
}

int fd_service_gcs_start(void)
{
	if (fd_handle.state != GCS_FD_STATUS_INIT) {
		LOG_ERR("fd service is not init");
		return -GCL_ERR_INVALID_STATE;
	}

	if (!device_is_ready(video)) {
		LOG_ERR("video device is not ready");
		return -GCL_ERR_BUSY;
	}

	fd_gcl_prepare();
	fd_gcl_engine_start();

	k_sem_take(&m_sem_wait_engine_start, K_FOREVER);

	video_stream_start(video);

	fd_handle.state = GCS_FD_STATUS_RUNNING;

	task_kid = k_thread_create(&gcs_fd_task_thread, task_stack,
				   K_THREAD_STACK_SIZEOF(task_stack), gcs_fd_task_process, NULL,
				   NULL, NULL, CONFIG_GCS_FD_SERVICE_TASK_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(&gcs_fd_task_thread, "gcs_fd_task_thread");

	return GCL_OK;
}

int fd_service_gcs_stop(void)
{
	struct video_buffer *vbuf;

	if (fd_handle.state != GCS_FD_STATUS_RUNNING) {
		return -GCL_ERR_INVALID_STATE;
	}

	fd_handle.state = GCS_FD_STATUS_INIT;

	k_sem_take(&m_sem_wait_video_stop, K_FOREVER);

	video_stream_stop(video);
	while (video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_NO_WAIT) == 0) {
		video_enqueue(video, VIDEO_EP_OUT, vbuf);
	}

	fd_gcl_engine_stop();

	k_thread_abort(task_kid);
	k_thread_join(task_kid, K_FOREVER);

	k_sem_take(&m_sem_wait_engine_stop, K_MSEC(50));
    fd_handle.state = GCS_FD_STATUS_INIT;
	return GCL_OK;
}

int fd_service_gcs_features_load(const fd_feature_t *features, uint32_t count)
{
	if (count > FEATURES_MAX_COUNT) {
		return -GCL_ERR_NO_MEM;
	}

	for (uint32_t i = 0; i < fd_handle.feature_cnt; i++) {
		if (fd_handle.features[i].feature != NULL) {
			gcl_heap_free(fd_handle.features[i].feature);
		}
	}

	fd_handle.feature_cnt = 0;

	for (uint32_t i = 0; i < count; i++) {
		fd_handle.features[i].feature =
			gcl_heap_caps_malloc(sizeof(float) * features[i].feature_dim,
					     GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
		if (fd_handle.features[i].feature == NULL) {
			LOG_ERR("gcl_heap_caps_malloc failed");
			return -GCL_ERR_NO_MEM;
		}
		memcpy(fd_handle.features[i].feature, features[i].feature,
		       sizeof(float) * features[i].feature_dim);
		fd_handle.features[i].feature_dim = features[i].feature_dim;
		fd_handle.feature_cnt += 1;
	}

	return 0;
}

int fd_service_gcs_features_dump(fd_feature_t *features, uint32_t *count)
{
	for (uint32_t i = 0; i < fd_handle.feature_cnt; i++) {
		memset(&features[i], 0, sizeof(fd_feature_t));
		memcpy(features[i].feature, fd_handle.features[i].feature,
		       sizeof(float) * fd_handle.features[i].feature_dim);
		features[i].feature_dim = fd_handle.features[i].feature_dim;
	}

	*count = fd_handle.feature_cnt;

	return 0;
}

int fd_service_gcs_feature_capture(void)
{
	const fd_fact_t *result = fd_handle.info.face;

	if (fd_handle.state != GCS_FD_STATUS_RUNNING) {
		return -GCL_ERR_INVALID_STATE;
	}

	if (!result || result->feature_dim == 0) {
		return -GCL_ERR_NOT_FOUND;
	}

	/* 清理旧的特征 */
	if (fd_handle.feature_cnt == FEATURES_MAX_COUNT) {
		if (fd_handle.features[0].feature != NULL) {
			gcl_heap_free(fd_handle.features[0].feature);
		}
		for (uint32_t i = 0; i < FEATURES_MAX_COUNT - 1; i++) {
			memcpy(&fd_handle.features[i], &fd_handle.features[i + 1],
			       sizeof(fd_handle.features[0]));
		}
		fd_handle.feature_cnt -= 1;
	}

	fd_handle.features[fd_handle.feature_cnt].feature =
		gcl_heap_caps_malloc(sizeof(float) * result->feature_dim,
				     GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);

	memcpy(fd_handle.features[fd_handle.feature_cnt].feature, result->feature,
	       sizeof(float) * result->feature_dim);
	fd_handle.features[fd_handle.feature_cnt].feature_dim = result->feature_dim;
	fd_handle.feature_cnt += 1;

	return GCL_OK;
}

int fd_service_gcs_feature_compare(uint32_t *index, float *score)
{
	int ret;
	fd_gcl_feature_t features[FEATURES_MAX_COUNT];

	if (fd_handle.state != GCS_FD_STATUS_RUNNING) {
		return -GCL_ERR_INVALID_STATE;
	}

	for (uint32_t i = 0; i < fd_handle.feature_cnt; i++) {
		features[i].feature = fd_handle.features[i].feature;
		features[i].feature_dim = fd_handle.features[i].feature_dim;
	}

	ret = fd_gcl_compare(features, fd_handle.feature_cnt);
	if (ret) {
		LOG_ERR("fd_gcl_compare failed, ret=%d", ret);
		return ret;
	}

	ret = k_sem_take(&m_sem_wait_compare_score, K_SECONDS(1));
	if (ret) {
		LOG_ERR("Timeout waiting for compare score, ret=%d", ret);
		return -GCL_ERR_TIMEOUT;
	}

	LOG_DBG("compare done: %d, score: %f", fd_handle.compare_result_index,
		fd_handle.compare_result_score);

	*index = fd_handle.compare_result_index;
	*score = fd_handle.compare_result_score;

#if defined(CONFIG_WEBUSB_DEBUG)
	webusb_face.id = fd_handle.compare_result_index;
	webusb_face.detect_score = fd_handle.compare_result_score;

	snprintf(webusb_msg, sizeof(webusb_msg), "compare: index=%d, score=%f",
		 fd_handle.compare_result_index, fd_handle.compare_result_score);
	k_work_submit_to_queue(&webusb_work_q, &webusb_work);
#endif /* CONFIG_WEBUSB_DEBUG */

	return GCL_OK;
}

void fd_service_gcs_callback(fd_service_gcs_cb cb)
{
	fd_handle.info_cb = cb;
}

static void gcs_fd_result_process(void)
{
#if defined(CONFIG_WEBUSB_DEBUG)
	if (fd_handle.mode == FD_GCS_WORK_MODE_DEBUG && atomic_get(&webusb_busy) == 1) {
		const fd_fact_t *result = fd_handle.info.face;
		if (result) {
			webusb_face.x = result->detect_rect.x;
			webusb_face.y = result->detect_rect.y;
			webusb_face.w = result->detect_rect.w;
			webusb_face.h = result->detect_rect.h;

			snprintf(webusb_text, sizeof(webusb_text),
				 "face_cnt: %d\n"
				 "face: [x: %d, y: %d, w: %d, h: %d]\n"
				 "head: [yaw: %f, pitch: %f, roll: %f, pose: %d]\n"
				 "anti_spoofing: [score: %f, status: %d]\n"
				 "feature_dim: %d\n"
				 "captured_features: %d\n",
				 fd_handle.face_cnt, result->detect_rect.x, result->detect_rect.y,
				 result->detect_rect.w, result->detect_rect.h, result->head_yaw,
				 result->head_pitch, result->head_roll, result->head_pose_status,
				 result->anti_spoofing_score, result->anti_spoofing_status,
				 result->feature_dim, fd_handle.feature_cnt);
		} else {
			webusb_face.x = IMAGE_WIDTH;
			webusb_face.y = IMAGE_HEIGHT;
			webusb_face.w = 0;
			webusb_face.h = 0;
			webusb_face.id = 0;
			webusb_face.detect_score = 0;
			webusb_face.feature_dim = 0;

			snprintf(webusb_text, sizeof(webusb_text),
				 "no face\n\ncaptured_features: %d\n", fd_handle.feature_cnt);
		}

		k_sem_give(&m_sem_wait_send_result);
	}
#endif /* CONFIG_WEBUSB_DEBUG */

	if (fd_handle.info_cb != NULL) {
		fd_handle.info_cb(&fd_handle.info);
	}
}

static void vyuy_to_gray(uint8_t *src)
{
	for (uint32_t i = 0; i < IMAGE_WIDTH * IMAGE_HEIGHT * 2; i += 4) {
		src[i + 0] = 128; // Drop V
		src[i + 2] = 128; // Drop U
	}
}

static void gcs_fd_task_process(void *, void *, void *)
{
	int ret;
	struct video_buffer *vbuf;
	struct video_format fmt;
	frame_t frame;
	uint32_t retries = 0;

	video_get_format(video, VIDEO_EP_OUT, &fmt);

	frame.width = fmt.width;
	frame.height = fmt.height;
	frame.length = fmt.height * fmt.pitch;

	fd_handle.info.frame.width = fmt.width;
	fd_handle.info.frame.height = fmt.height;

	while (fd_handle.state >= GCS_FD_STATUS_RUNNING) {
		ret = video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_FOREVER);
		if (ret != 0) {
			retries++;
			if (retries > 3) {
				LOG_ERR("video_dequeue failed, ret:%d", ret);
				break;
			}
            continue;
		} else {
			retries = 0;
		}

		if (fd_handle.gray) {
			vyuy_to_gray(vbuf->buffer);
		}

		frame.data = vbuf->buffer;
		fd_gcl_stream_write((uint8_t *)&frame, sizeof(frame_t));

		fd_handle.info.frame.data = vbuf->buffer;

#if defined(CONFIG_WEBUSB_DEBUG)
		if (fd_handle.mode == FD_GCS_WORK_MODE_DEBUG && webusb_has_configured() &&
		    atomic_set(&webusb_busy, 1) == 0) {
			webusb_downsample((const uint8_t *)vbuf->buffer);
			k_work_submit_to_queue(&webusb_work_q, &webusb_work);
		}
#endif /* CONFIG_WEBUSB_DEBUG */

		ret = k_sem_take(&m_sem_wait_result, K_SECONDS(1));
		if(ret != 0){
			LOG_ERR("k_sem_take m_sem_wait_result failed: %d", ret);
		}

		k_mutex_lock(&m_mutex, K_FOREVER);
		video_enqueue(video, VIDEO_EP_OUT, vbuf);
		k_mutex_unlock(&m_mutex);
	}

	k_sem_give(&m_sem_wait_video_stop);
}

static void gcs_fd_event_process(void *, void *, void *)
{
	fd_gcs_msg_t msg;

	while (1) {
		k_msgq_get(&fd_gcs_msgq, &msg, K_FOREVER);

		switch (msg.event) {
		case FD_GCS_EVENT_RESULT:
			gcs_fd_result_process();
			k_sem_give(&m_sem_wait_result);
			break;
		}
	}
}

#if defined(CONFIG_WEBUSB_DEBUG)
static void webusb_downsample(const uint8_t *src)
{
	const uint32_t dst_max = WEBUSB_IMAGE_DIVISOR * WEBUSB_IMAGE_DIVISOR;

	for (uint32_t y = 0; y < RESAMPLE_HEIGHT; ++y) {
		for (uint32_t x = 0; x < RESAMPLE_WIDTH; ++x) {
			const uint32_t dst_idx = (y * RESAMPLE_WIDTH + x) * 2;
			uint32_t sum_v0 = 0, sum_y0 = 0, sum_u1 = 0, sum_y1 = 0;

			for (uint8_t dy = 0; dy < WEBUSB_IMAGE_DIVISOR; ++dy) {
				const uint32_t src_y = y * WEBUSB_IMAGE_DIVISOR + dy;
				for (uint8_t dx = 0; dx < WEBUSB_IMAGE_DIVISOR; ++dx) {
					const uint32_t src_x = x * WEBUSB_IMAGE_DIVISOR + dx;
					const uint32_t src_idx = (src_y * IMAGE_WIDTH + src_x) * 2;

					sum_v0 += src[src_idx + 0];
					sum_y0 += src[src_idx + 1];
					sum_u1 += src[src_idx + 2];
					sum_y1 += src[src_idx + 3];
				}
			}

			webusb_img[dst_idx + 0] = sum_v0 / dst_max;
			webusb_img[dst_idx + 1] = sum_y0 / dst_max;
			webusb_img[dst_idx + 2] = sum_u1 / dst_max;
			webusb_img[dst_idx + 3] = sum_y1 / dst_max;
		}
	}
}

static void webusb_work_handler(struct k_work *item)
{
	img_info_t img_info;

	if (webusb_has_configured() && webusb_img != NULL && atomic_get(&webusb_busy) == 1) {
		img_info.width = IMAGE_WIDTH;
		img_info.height = IMAGE_HEIGHT;
		img_info.format = FORMAT_VYUY_422;
		img_info.scale = 1.0f / WEBUSB_IMAGE_DIVISOR;
		webusb_gcl_send_image_info(img_info);

		webusb_gcl_send_bitmap(webusb_img, RESAMPLE_BYTES);

		k_sem_take(&m_sem_wait_send_result, K_FOREVER);
		webusb_gcl_send_face(webusb_face, webusb_text);

		atomic_clear(&webusb_busy);
	}

	if (webusb_has_configured() && strlen(webusb_msg) > 0) {
		webusb_gcl_send_message(webusb_msg);
		memset(webusb_msg, 0, sizeof(webusb_msg));
	}
}

static int fd_service_gcs_works_init(void)
{
	k_work_queue_init(&webusb_work_q);
	k_work_queue_start(&webusb_work_q, webusb_work_q_stack_area,
			   K_THREAD_STACK_SIZEOF(webusb_work_q_stack_area), 5, NULL);

	k_work_init(&webusb_work, webusb_work_handler);

	return 0;
}

SYS_INIT(fd_service_gcs_works_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
#endif /* CONFIG_WEBUSB_DEBUG */
