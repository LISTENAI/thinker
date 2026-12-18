#include "errno_gcp.h"
#include "gcl_heap.h"
#include "gcs_hsd_service.h"
#if defined(CONFIG_WEBUSB_DEBUG)
#include "gcs_hsd_webusb.h"
#endif /* CONFIG_WEBUSB_DEBUG */
#include "hsd_gcl.h"

#include <zephyr/device.h>
#include <zephyr/drivers/video.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

#include <drivers/csk6_video_extend.h>

LOG_MODULE_REGISTER(gcs_hsd_service, CONFIG_GCS_HSD_LOG_LEVEL);

#define VIDEO_DEV    DT_NODELABEL(dvp)
#define VIDEO_WIDTH  (640)
#define VIDEO_HEIGHT (480)

#define VBUF_NUM (CONFIG_VIDEO_BUFFER_POOL_NUM_MAX)

struct hsd_frame {
	uint16_t width;
	uint16_t height;
	uint32_t length;
	uint8_t *data;
} __packed;

enum hsd_gcs_status {
	HSD_GCS_STATUS_UNINIT = 0,
	HSD_GCS_STATUS_INIT,
	HSD_GCS_STATUS_RUNNING,
	HSD_GCS_STATUS_PAUSE,
};

enum hsd_gcs_event {
	HSD_GCS_EVENT_RESULT = 0,
};

struct hsd_gcs_msg {
	enum hsd_gcs_event event;
	const void *data;
	size_t len;
};

struct hsd_gcs_handle {
	enum hsd_gcs_status status;
	enum hsd_gcs_work_mode mode;

	head_shoulder_detect results[5];
	uint32_t result_cnt;

	struct hsd_gcs_info info;
	hsd_service_gcs_cb_t info_cb;
};

static struct hsd_gcs_handle hsd_handle = {
	.status = HSD_GCS_STATUS_UNINIT,
};

static const struct device *video = DEVICE_DT_GET(VIDEO_DEV);

static K_MUTEX_DEFINE(mutex);
static K_SEM_DEFINE(sem_wait_result, 0, 1);
static K_SEM_DEFINE(sem_wait_video_stop, 0, 1);
static K_SEM_DEFINE(sem_wait_engine_started, 0, 1);
static K_SEM_DEFINE(sem_wait_engine_stoppod, 0, 1);

static K_THREAD_STACK_DEFINE(hsd_gcs_task_stack, CONFIG_GCS_HSD_SERVICE_TASK_STACK_SIZE);
static struct k_thread hsd_gcs_task;
static k_tid_t hsd_gcs_task_id;
static void hsd_gcs_task_func(void *, void *, void *);

static K_THREAD_STACK_DEFINE(hsd_gcs_event_task_stack, CONFIG_GCS_HSD_SERVICE_EVENT_STACK_SIZE);
static struct k_thread hsd_gcs_event_task;
static k_tid_t hsd_gcs_event_task_id;
static void hsd_gcs_event_task_func(void *, void *, void *);

K_MSGQ_DEFINE(hsd_gcs_msgq, sizeof(struct hsd_gcs_msg), 10, 4);

static void hsd_gcl_event_cb(uint32_t event, void *data, size_t len, void *priv)
{
	struct hsd_gcs_msg msg;

	if (event == HSD_CB_EVENT_STARTED) {
		k_sem_give(&sem_wait_engine_started);
	} else if (event == HSD_CB_EVENT_STOPPED) {
		k_sem_give(&sem_wait_engine_stoppod);
	} else if (event == HSD_CB_EVENT_RESULT) {
		uint8_t *ptr = (uint8_t *)data;

		uint32_t result_cnt;
		memcpy(&result_cnt, ptr, sizeof(result_cnt));
		ptr += sizeof(result_cnt);

		result_cnt = MIN(result_cnt, ARRAY_SIZE(hsd_handle.results));

		for (uint32_t i = 0; i < result_cnt; i++) {
			memcpy(&hsd_handle.results[i], ptr, sizeof(hsd_handle.results[i]));
			ptr += sizeof(hsd_handle.results[i]);
		}

		hsd_handle.result_cnt = result_cnt;

		hsd_handle.info.results = hsd_handle.results;
		hsd_handle.info.results_cnt = hsd_handle.result_cnt;

		msg.event = HSD_GCS_EVENT_RESULT;
		k_msgq_put(&hsd_gcs_msgq, &msg, K_NO_WAIT);
	}
}

static int hsd_gcs_video_init(void)
{
	struct video_caps caps;
	struct video_format fmt;
	struct video_buffer *vbufs[VBUF_NUM];
	size_t vbuf_size;
	int ret;

	if (!device_is_ready(video)) {
		LOG_ERR("video device %p is not ready", video);
		return -GCL_ERR_NOT_FOUND;
	}

	ret = video_get_caps(video, VIDEO_EP_OUT, &caps);
	if (ret) {
		LOG_ERR("video_get_caps failed: %d", ret);
		return -GCL_ERR_NOT_SUPPORTED;
	}

	for (int i = 0; caps.format_caps[i].pixelformat; i++) {
		const struct video_format_cap *cap = &caps.format_caps[i];
		LOG_DBG("  %c%c%c%c width [%u; %u; %u] height [%u; %u; %u]", (char)cap->pixelformat,
			(char)(cap->pixelformat >> 8), (char)(cap->pixelformat >> 16),
			(char)(cap->pixelformat >> 24), cap->width_min, cap->width_max,
			cap->width_step, cap->height_min, cap->height_max, cap->height_step);
	}

	fmt.pixelformat = VIDEO_PIX_FMT_VYUY;
	fmt.width = VIDEO_WIDTH;
	fmt.height = VIDEO_HEIGHT;
	fmt.pitch = fmt.width * 2;

	ret = video_set_format(video, VIDEO_EP_OUT, &fmt);
	if (ret) {
		LOG_ERR("Unable to set video format: %d", ret);
		return -GCL_ERR_NOT_SUPPORTED;
	}

	vbuf_size = fmt.height * fmt.pitch;
	for (int i = 0; i < ARRAY_SIZE(vbufs); i++) {
		LOG_DBG("Alloc vide buffer: %d", vbuf_size);
		vbufs[i] = video_buffer_alloc(vbuf_size);
		if (vbufs[i] == NULL) {
			LOG_ERR("Unable to alloc video buffer %d of %d", i, ARRAY_SIZE(vbufs));
			return -GCL_ERR_NO_MEM;
		}
		video_enqueue(video, VIDEO_EP_OUT, vbufs[i]);
	}

	return GCL_OK;
}

int hsd_service_gcs_init(void)
{
	int ret;

	if (hsd_handle.status != HSD_GCS_STATUS_UNINIT) {
		return -GCL_ERR_INVALID_STATE;
	}

	ret = hsd_gcl_init();
	if (ret) {
		LOG_ERR("hsd_gcl_init failed, ret=%d", ret);
		return ret;
	}

	ret = hsd_gcl_add_callback(HSD_CB_EVENT_STARTED | HSD_CB_EVENT_STOPPED |
					   HSD_CB_EVENT_RESULT,
				   hsd_gcl_event_cb, NULL);
	if (ret) {
		LOG_ERR("hsd_gcl_add_callback failed, ret=%d", ret);
		return ret;
	}

	ret = hsd_gcs_video_init();
	if (ret) {
		LOG_ERR("hsd_gcs_video_init failed, ret=%d", ret);
		return ret;
	}

	hsd_gcs_event_task_id = k_thread_create(
		&hsd_gcs_event_task, hsd_gcs_event_task_stack,
		K_THREAD_STACK_SIZEOF(hsd_gcs_event_task_stack), hsd_gcs_event_task_func, NULL,
		NULL, NULL, CONFIG_GCS_HSD_SERVICE_EVENT_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(&hsd_gcs_event_task, "hsd_gcs_event_task");

	hsd_handle.status = HSD_GCS_STATUS_INIT;

	return GCL_OK;
}

void hsd_service_gcs_deinit(void)
{
	struct video_buffer *vbuf;

	hsd_gcl_remove_callback(hsd_gcl_event_cb);

#if defined(CONFIG_WEBUSB_DEBUG)
	gcs_hsd_webusb_cleanup();
#endif /* CONFIG_WEBUSB_DEBUG */

	hsd_gcl_deinit();

	video_stream_stop(video);
	while (video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000)) == 0) {
		video_buffer_release(vbuf);
	}

	k_thread_abort(hsd_gcs_event_task_id);
	k_thread_join(hsd_gcs_event_task_id, K_FOREVER);

	hsd_handle.status = HSD_GCS_STATUS_UNINIT;
}

int hsd_service_gcs_start(void)
{
	if (hsd_handle.status != HSD_GCS_STATUS_INIT) {
		LOG_ERR("hsd service is not init: %d", hsd_handle.status);
		return -GCL_ERR_INVALID_STATE;
	}

	hsd_gcl_prepare();
	hsd_gcl_engine_start();

	k_sem_take(&sem_wait_engine_started, K_FOREVER);

	video_stream_start(video);

	hsd_handle.status = HSD_GCS_STATUS_RUNNING;

	hsd_gcs_task_id =
		k_thread_create(&hsd_gcs_task, hsd_gcs_task_stack,
				K_THREAD_STACK_SIZEOF(hsd_gcs_task_stack), hsd_gcs_task_func, NULL,
				NULL, NULL, CONFIG_GCS_HSD_SERVICE_TASK_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(&hsd_gcs_task, "hsd_gcs_task");

	return GCL_OK;
}

int hsd_service_gcs_stop(void)
{
	struct video_buffer *vbuf;

	if (hsd_handle.status != HSD_GCS_STATUS_RUNNING) {
		LOG_ERR("hsd service is not running: %d", hsd_handle.status);
		return -GCL_ERR_INVALID_STATE;
	}

	hsd_handle.status = HSD_GCS_STATUS_PAUSE;

	k_sem_take(&sem_wait_video_stop, K_FOREVER);

	video_stream_stop(video);
	while (video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_NO_WAIT) == 0) {
		video_enqueue(video, VIDEO_EP_OUT, vbuf);
	}

	hsd_gcl_engine_stop();

	k_thread_abort(hsd_gcs_task_id);
	k_thread_join(hsd_gcs_task_id, K_FOREVER);

	k_sem_take(&sem_wait_engine_stoppod, K_FOREVER);

	return GCL_OK;
}

int hsd_service_gcs_work_mode_set(enum hsd_gcs_work_mode mode, void *)
{
#if defined(CONFIG_WEBUSB_DEBUG)
	if (mode == HSD_GCS_WORK_MODE_DEBUG) {
		gcs_hsd_webusb_prepare();
	} else {
		gcs_hsd_webusb_cleanup();
	}
#endif /* CONFIG_WEBUSB_DEBUG */

	hsd_handle.mode = mode;

	return GCL_OK;
}

int hsd_service_gcs_params_set(const struct hsd_param *params, uint32_t params_cnt)
{
	if (hsd_handle.status != HSD_GCS_STATUS_RUNNING) {
		LOG_ERR("hsd service is not running: %d", hsd_handle.status);
		return -GCL_ERR_INVALID_STATE;
	}

	return hsd_gcl_params_set(params, params_cnt);
}

void hsd_service_gcs_callback(hsd_service_gcs_cb_t cb)
{
	hsd_handle.info_cb = cb;
}

static void hsd_gcs_result_handle(void)
{
#if defined(CONFIG_WEBUSB_DEBUG)
	if (hsd_handle.mode == HSD_GCS_WORK_MODE_DEBUG) {
		gcs_hsd_webusb_report(&hsd_handle.info);
	}
#endif /* CONFIG_WEBUSB_DEBUG */

	if (hsd_handle.info_cb != NULL) {
		hsd_handle.info_cb(&hsd_handle.info);
	}
}

static void hsd_gcs_task_func(void *, void *, void *)
{
	struct video_format fmt;
	struct video_buffer *vbuf;
	struct hsd_frame frame;
	uint32_t retries = 0;
	int ret;

	video_get_format(video, VIDEO_EP_OUT, &fmt);

	frame.width = fmt.width;
	frame.height = fmt.height;
	frame.length = fmt.height * fmt.pitch;

	hsd_handle.info.frame.width = fmt.width;
	hsd_handle.info.frame.height = fmt.height;

	while (hsd_handle.status >= HSD_GCS_STATUS_RUNNING) {
		ret = video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000));
		if (ret == 0) {
			retries = 0;
		} else {
			retries++;
			if (retries > 3) {
				LOG_DBG("video_dequeue failed: %d", ret);
				break;
			} else {
				continue;
			}
		}

		frame.data = vbuf->buffer;
		hsd_gcl_stream_write((const uint8_t *)&frame, sizeof(frame));

		hsd_handle.info.frame.data = (const void *)vbuf->buffer;

#if defined(CONFIG_WEBUSB_DEBUG)
		if (hsd_handle.mode == HSD_GCS_WORK_MODE_DEBUG) {
			gcs_hsd_webusb_feed((const uint8_t *)vbuf->buffer);
		}
#endif /* CONFIG_WEBUSB_DEBUG */

		k_sem_take(&sem_wait_result, K_SECONDS(1));

		k_mutex_lock(&mutex, K_FOREVER);
		video_enqueue(video, VIDEO_EP_OUT, vbuf);
		k_mutex_unlock(&mutex);
	}

	k_sem_give(&sem_wait_video_stop);
}

static void hsd_gcs_event_task_func(void *, void *, void *)
{
	struct hsd_gcs_msg msg;

	while (1) {
		k_msgq_get(&hsd_gcs_msgq, &msg, K_FOREVER);

		switch (msg.event) {
		case HSD_GCS_EVENT_RESULT:
			hsd_gcs_result_handle();
			k_sem_give(&sem_wait_result);
			break;
		}
	}
}
