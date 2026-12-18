/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdlib.h>
#include <zephyr/kernel.h>
#include <zephyr/device.h>
#include <drivers/csk6_video_extend.h>
#include "gcs_qrcode_service.h"
#include "qrcode_gcl.h"
#include "errno_gcp.h"
#include "gcl_heap.h"
#ifdef CONFIG_WEBUSB_DEBUG
#include "gcl_webusb_listenai_protocol.h"
#include "gcl_webusb.h"
#endif

#include "zephyr/logging/log.h"
LOG_MODULE_REGISTER(gcs_qrcode_service, CONFIG_LOG_DEFAULT_LEVEL);

#define RETURN_VAL_IF_TRUE(ret_val, cond)               \
	({                                                  \
		if ((cond)) {                                   \
			return (ret_val);                           \
		}                                               \
	})

#define RETURN_IF_TRUE(cond)                            \
	({                                                  \
		if ((cond)) {                                   \
			return;                                     \
		}                                               \
	})

#define SET_RET_AND_GOTO_OUT_IF_TRUE(ret_val, cond)     \
	({                                                  \
		if ((cond)) {                                   \
			ret = ret_val;                              \
			goto out;                                   \
		}                                               \
	})


#define QRCODE_PARAMS_THRES							(0.45)
#define QRCODE_PARAMS_PIXESIZE						(20)
#define QRCODE_PARAMS_PROBTHRES						(0.35)
#define QRCODE_PARAMS_nsmthres						(0.35)

#define GCS_QRCODE_TASK_PRIORITY  CONFIG_GCS_QRCODE_SERVICE_TASK_PRIORITY
#define GCS_QRCODE_TASK_STACK_SIZE  CONFIG_GCS_QRCODE_SERVICE_TASK_STACK_SIZE

#define GCS_QRCODE_EVENT_PRIORITY  CONFIG_GCS_QRCODE_SERVICE_EVENT_PRIORITY
#define GCS_QRCODE_EVENT_STACK_SIZE  CONFIG_GCS_QRCODE_SERVICE_EVENT_STACK_SIZE

#ifdef CONFIG_QRCODE_VIDEO_DEV_DVP
#define VIDEO_DEV    DT_NODELABEL(dvp)
#elif defined (CONFIG_QRCODE_VIDEO_DEV_SW_GENERATOR)
#define VIDEO_DEV    "VIDEO_SW_GENERATOR"
#endif

#define VBUF_NUM     CONFIG_VIDEO_BUFFER_POOL_NUM_MAX
#define IMAGE_HEIGHT (480 / 2)
#define IMAGE_WIDTH  (640 / 2)
#define IMAGE_SIZE   (IMAGE_WIDTH * IMAGE_HEIGHT * 2)

typedef enum {
	GCS_QRCODE_STATUS_UNINIT = 0,
	GCS_QRCODE_STATUS_INIT,
	GCS_QRCODE_STATUS_RUNNING,
} gcs_qrcode_status_e;

typedef enum {
	QRCODE_ENGIEN_STATUS_DETECT = 0,
	QRCODE_ENGIEN_STATUS_RECOGNIZE,
} qrcode_engien_status_e;

typedef enum {
    GCS_EVENT_QRCODE_ALGO_RLT = 0,
} qrcode_gcs_event_e;

typedef struct
{
    qrcode_gcs_event_e event;
    uint16_t len;
    void *data;
}__attribute__((packed)) qrcode_gcs_msg_t;

K_MSGQ_DEFINE(gcs_qrcode_msgq, sizeof(qrcode_gcs_msg_t), 10, 4);

static K_SEM_DEFINE(m_sem_wait_rlt, 0, 1);
static K_SEM_DEFINE(m_sem_wait_video_stop, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_stop, 0, 1);

static K_THREAD_STACK_DEFINE(task_stack, GCS_QRCODE_TASK_STACK_SIZE);
static struct k_thread gcs_qrcode_task_thread;
static k_tid_t task_kid;

static K_THREAD_STACK_DEFINE(event_stack, GCS_QRCODE_EVENT_STACK_SIZE);
static struct k_thread gcs_qrcode_event_thread;
static k_tid_t event_kid;

typedef enum {
    PIX_FMT_VYUY422 = LS_PIX_FMT_BGR888 + 1,
} img_fmt_e;

typedef struct {
    ls_rect rect;
    int frame_cnt;
} filter_factor_t;

#define MAX_QRCODE_DETECT_NUM (10)
#define QRCODE_POSITION_TOLERANCE (5)
#define MAX_CONSECUTIVE_FRAMES_NUM (5)

static filter_factor_t filter_factor[MAX_QRCODE_DETECT_NUM];

typedef struct {
    uint16_t fmt;
    uint16_t width;
    uint16_t height;
    uint32_t len;
    uint8_t* data;
}__attribute__((packed))img_frame_t;

typedef struct{
    gcs_qrcode_status_e state;
	qrcode_service_gcs_params_t params;
	alg_rlt_t alg_rlt;
    qrcode_engien_status_e engien_status;
}__attribute__((packed)) qrcode_gcs_handle_t;

static qrcode_service_gcs_rlt_cb m_qrcode_rlt_cb;
static qrcode_service_gcs_img_info_cb m_qrcode_img_info_cb;

static qrcode_gcs_handle_t qrcode_handle = {
    .state = GCS_QRCODE_STATUS_UNINIT,
};

const struct device *video;

#ifdef CONFIG_WEBUSB_DEBUG
#define WEBUSB_IMAGE_DOWNSAMPLING (2)
#define WEBUSB_IMAGE_SCALE (1.0f / WEBUSB_IMAGE_DOWNSAMPLING)

#define RESAMPLE_HEIGHT (IMAGE_HEIGHT / WEBUSB_IMAGE_DOWNSAMPLING)
#define RESAMPLE_WIDTH (IMAGE_WIDTH / WEBUSB_IMAGE_DOWNSAMPLING)

#define WEBUSB_DATA_MAX_LEN     (4096)
uint8_t *webusb_data;
int webusb_data_len;

static struct k_work_q qrcode_svc_workq;
static K_THREAD_STACK_DEFINE(qrcode_svc_workq_stack, 4096);
struct k_work webusb_work;

enum {
    WEBUSB_IDLE,            // 在webusb空闲时才能更新要发送的图片数据(usb传输的时间大于算法处理的时间，需要丢帧处理)
    WEBUSB_SEND_IMG,        // 表示当前正在发送图片
    WEBUSB_WAIT_SEND_RLT,   // 表示当前可以更新要传输的算法结果，用于确保当前传输的图片和结果是一致的
};
static atomic_t webusb_trans_state = WEBUSB_IDLE;
static K_SEM_DEFINE(m_sem_wait_send_rlt, 0, 1);

static uint8_t *resample_img;
static void webusb_qrcode_rlt_data_fill(alg_rlt_t *rlt, int detect_rlt);
extern void downsample(unsigned char *input_image, unsigned char *output_image, uint32_t img_w, uint32_t img_h, uint8_t downsampling,uint8_t alg_type);
#endif

static void qrcode_gcl_event_cb(uint32_t event, void *event_data, uint32_t event_data_len, void *priv)
{
	int ret;
	uint8_t *pdata;
	qrcode_gcs_msg_t msg;

	if (QRCODE_CB_EVENT_ENGINE_STARTED == event) {

	} else if (QRCODE_CB_EVENT_ENGINE_STOPED == event) {
		k_sem_give(&m_sem_wait_engine_stop);
	} else if (QRCODE_CB_EVENT_ENGINE_STREAM_EVENT == event) {

	} else if (QRCODE_CB_EVENT_ALGO_RLT == event) {
		pdata = (uint8_t *)event_data;
		memcpy(&qrcode_handle.alg_rlt.rlt_type, pdata, 4);
		memcpy(&qrcode_handle.alg_rlt.detect_cnt, &pdata[4], 4);
        if (qrcode_handle.alg_rlt.detect_cnt > MAX_QRCODE_DETECT_NUM) {
            qrcode_handle.alg_rlt.detect_cnt = MAX_QRCODE_DETECT_NUM;
        }
        if (qrcode_handle.alg_rlt.detect_cnt > 0) {
            qrcode_handle.alg_rlt.detect_rlt = gcl_heap_caps_malloc(event_data_len - 8, GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
            if (qrcode_handle.alg_rlt.detect_rlt == NULL) {
                LOG_ERR("gcl_heap_caps_malloc qrcode failed");
                return;
            }
            memcpy(qrcode_handle.alg_rlt.detect_rlt, &pdata[8], event_data_len - 8);
        }

		msg.event = GCS_EVENT_QRCODE_ALGO_RLT;
		msg.data = (uint8_t *)&qrcode_handle.alg_rlt;
		msg.len = sizeof(alg_rlt_t);
		ret = k_msgq_put(&gcs_qrcode_msgq, &msg, K_NO_WAIT);
		if (0 != ret) {
            LOG_ERR("GCS_EVENT_QRCODE_ALGO_RLT msg put err, ret:%d", ret);
        }
	}
}

static void init_callback(void)
{
	int ret = 0;

    uint32_t event = QRCODE_CB_EVENT_ENGINE_STARTED | QRCODE_CB_EVENT_ENGINE_STOPED |
                     QRCODE_CB_EVENT_ENGINE_STREAM_EVENT | QRCODE_CB_EVENT_ALGO_RLT;
	ret = qrcode_gcl_add_callback(event, qrcode_gcl_event_cb, NULL);
}

static void paramter_deinit(qrcode_service_gcs_params_t *params)
{
	params->frame_num = MAX_CONSECUTIVE_FRAMES_NUM;
    params->position_tolerance = QRCODE_POSITION_TOLERANCE;
    params->qrcode_thres = QRCODE_PARAMS_THRES;
	params->qrcode_pixesize = QRCODE_PARAMS_PIXESIZE;
	params->qrcode_probthres = QRCODE_PARAMS_PROBTHRES;
	params->qrcode_nsmthres = QRCODE_PARAMS_nsmthres;
}

static int video_device_init(void)
{
    struct video_format fmt;
    struct video_caps caps;
    struct video_buffer *buffers[VBUF_NUM];
    size_t bsize;
    int i = 0;

    video = DEVICE_DT_GET(VIDEO_DEV);
    if (video == NULL) {
        LOG_ERR("Video device %s not found, "
			"fallback to software generator.",
			"dvp");

        return -GCL_ERR_NOT_FOUND;
    }

    // /* Get capabilities */
    if (video_get_caps(video, VIDEO_EP_OUT, &caps)) {
        LOG_ERR("Unable to retrieve video capabilities");
        return -GCL_ERR_NOT_SUPPORTED;
    }
    while (caps.format_caps[i].pixelformat) {
        const struct video_format_cap *fcap = &caps.format_caps[i];
        /* fourcc to string */
        LOG_DBG("  %c%c%c%c width [%u; %u; %u] height [%u; %u; %u]\n",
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

    /* Size to allocate for each buffer */
    bsize = fmt.height * fmt.pitch;
    /* Alloc video buffers and enqueue for capture */
    for (i = 0; i < ARRAY_SIZE(buffers); i++) {
        LOG_DBG("Alloc vide buffer: %d\n", bsize);
        buffers[i] = video_buffer_alloc(bsize);
        if (buffers[i] == NULL) {
            LOG_ERR("Unable to alloc video buffer");
            return -GCL_ERR_NO_MEM;
        }
        video_enqueue(video, VIDEO_EP_OUT, buffers[i]);
    }

    return GCL_OK;
}

static inline bool is_same_qrcode(ls_rect last_rect, ls_rect cur_ret)
{   
    if ((abs(last_rect.x - cur_ret.x) < qrcode_handle.params.position_tolerance) &&
        (abs(last_rect.y - cur_ret.y) < qrcode_handle.params.position_tolerance) &&
        (abs(last_rect.w - cur_ret.w) < qrcode_handle.params.position_tolerance) &&
        (abs(last_rect.h - cur_ret.h) < qrcode_handle.params.position_tolerance)) {
            return true;
        } else {
            return false;
        }
}

static int qrcode_detect_rlt_filter(alg_rlt_t *rlt)
{
    int detect_rlt = 0;

    for (int i = 0; i < rlt->detect_cnt; i++) {
        if (filter_factor[i].frame_cnt == 0) {
            filter_factor[i].frame_cnt++;
            filter_factor[i].rect = rlt->detect_rlt[i].qrcode_rect;
        } else {
            if (is_same_qrcode(filter_factor[i].rect, rlt->detect_rlt[i].qrcode_rect)) {
                filter_factor[i].frame_cnt++;
                filter_factor[i].rect = rlt->detect_rlt[i].qrcode_rect;
            } else {
                filter_factor[i].frame_cnt = 0;
            }
        }

        if (filter_factor[i].frame_cnt >= qrcode_handle.params.frame_num) {
            detect_rlt |= (1 << i);
        }
    }

    return detect_rlt;
}

static void gcs_event_qrcode_algo_rlt_process(qrcode_gcs_msg_t msg)
{
	alg_rlt_t *rlt = NULL;
    static int detect_rlt = 0;

	if (msg.len != sizeof(alg_rlt_t)){
        return;
    }

	rlt = (alg_rlt_t *)msg.data;
    if (rlt->rlt_type == QRCODE_ENGINE_RECOGNIZE_RLT) {
		LOG_INF("detect_cnt = %d", rlt->detect_cnt);
		for (int i = 0; i < rlt->detect_cnt; i++) {
            LOG_INF("x=%d y=%d w=%d h=%d\n", rlt->detect_rlt[i].qrcode_rect.x, rlt->detect_rlt[i].qrcode_rect.y,
                    rlt->detect_rlt[i].qrcode_rect.w, rlt->detect_rlt[i].qrcode_rect.h);

            LOG_INF("QRCode result:%s\n", rlt->detect_rlt[i].qrcode_result.payload);
        }
        if (m_qrcode_rlt_cb != NULL)
            m_qrcode_rlt_cb(rlt);
	}

    if (rlt->rlt_type == QRCODE_ENGINE_DETECT_RLT) {
        detect_rlt = qrcode_detect_rlt_filter(rlt);

        if (detect_rlt != 0) {
            memset(filter_factor, 0, sizeof(filter_factor));
            qrcode_gcl_engine_recognize();
        } else {
            k_sem_give(&m_sem_wait_rlt);
        }
    } else if (rlt->rlt_type == QRCODE_ENGINE_RECOGNIZE_RLT) {
        k_sem_give(&m_sem_wait_rlt);
    }

#ifdef CONFIG_WEBUSB_DEBUG
    if ((qrcode_handle.params.mode == QRCODE_GCS_WORK_MODE_DEBUG) && webusb_has_configured()) {
        if (atomic_get(&webusb_trans_state) == WEBUSB_SEND_IMG) {
            if ((detect_rlt == 0) || (rlt->rlt_type == QRCODE_ENGINE_RECOGNIZE_RLT)) {
                webusb_qrcode_rlt_data_fill(rlt, detect_rlt);
                k_sem_give(&m_sem_wait_send_rlt);
            }
        }
    }
#endif

    if (NULL != rlt->detect_rlt) {
        gcl_heap_free(rlt->detect_rlt);
        rlt->detect_rlt = NULL;
    }
}

static void gcs_qrcode_event_process(void *param, void *param2, void *param3)
{
	qrcode_gcs_msg_t msg;

	while(1) {
        if(0 < k_msgq_get(&gcs_qrcode_msgq, &msg, K_FOREVER)) {
            continue;
        }
        switch (msg.event) {
		case GCS_EVENT_QRCODE_ALGO_RLT:
			gcs_event_qrcode_algo_rlt_process(msg);
			break;
        }
    }
}

int qrcode_service_gcs_init(void)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (qrcode_handle.state != GCS_QRCODE_STATUS_UNINIT));

    int ret = 0;

    ret = qrcode_gcl_init();
    if (ret != GCL_OK) {
		LOG_ERR("qrcode_gcl_init failed");
		return ret;
	}

	init_callback();
	paramter_deinit(&qrcode_handle.params);
	ret = video_device_init();
    if (ret != GCL_OK){
        LOG_ERR("video_device_init failed");
        return ret;
    }

    event_kid = k_thread_create(&gcs_qrcode_event_thread, event_stack, K_THREAD_STACK_SIZEOF(event_stack), gcs_qrcode_event_process,
                                NULL, NULL, NULL, GCS_QRCODE_EVENT_PRIORITY, 0, K_NO_WAIT);
    k_thread_name_set(event_kid, "gcs_qrcode_event_thread");

	qrcode_handle.state = GCS_QRCODE_STATUS_INIT;

	return ret;
}

void qrcode_service_gcs_deinit(void)
{
    struct video_buffer *vbuf;

    qrcode_gcl_remove_callback(qrcode_gcl_event_cb);

#ifdef CONFIG_WEBUSB_DEBUG
    if (NULL != resample_img) {
        gcl_heap_free(resample_img);
    }
#endif

    qrcode_gcl_deinit();
    video_stream_stop(video);
    while (0 == video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000))) {
		LOG_DBG("Release video buffer");
		video_buffer_release(vbuf);
	}
	k_thread_abort(event_kid);
	k_thread_join(event_kid, K_FOREVER);
    qrcode_handle.state = GCS_QRCODE_STATUS_UNINIT;
}

int qrcode_service_gcs_work_mode_set(qrcode_gcs_work_mode_e mode)
{   
#ifdef CONFIG_WEBUSB_DEBUG
    if (mode == QRCODE_GCS_WORK_MODE_DEBUG) {
        if (resample_img == NULL) {
            resample_img = gcl_heap_caps_malloc(RESAMPLE_WIDTH * RESAMPLE_HEIGHT * 3, GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
            if (NULL == resample_img) {
                LOG_ERR("resample_img malloc failde");
            }
        }

        if (webusb_data == NULL) {
            webusb_data = gcl_heap_caps_malloc(WEBUSB_DATA_MAX_LEN, GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
            if (NULL == webusb_data) {
                LOG_ERR("webusb_data malloc failde");
            }
        }
    } else {
        if (NULL != resample_img) {
            gcl_heap_free(resample_img);
        }

        if (NULL != webusb_data) {
            gcl_heap_free(webusb_data);
        }
    }
#endif
    qrcode_handle.params.mode = mode;

    return 0;
}

int qrcode_service_gcs_params_set(qrcode_service_gcs_params_t *params)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (qrcode_handle.state != GCS_QRCODE_STATUS_INIT));

	int ret = 0;
	qrcode_gcl_params_t gcl_params = { 0 };

	gcl_params.qrcode_thres = params->qrcode_thres;
	gcl_params.qrcode_pixesize = params->qrcode_pixesize;
	gcl_params.qrcode_probthres = params->qrcode_probthres;
	gcl_params.qrcode_nsmthres = params->qrcode_nsmthres;

	ret = qrcode_gcl_params_set(&gcl_params);

	return ret;
}

int qrcode_service_gcs_params_get(qrcode_service_gcs_params_t *params)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (qrcode_handle.state != GCS_QRCODE_STATUS_INIT));

    memcpy(params, &qrcode_handle.params, sizeof(qrcode_service_gcs_params_t));

    return 0;
}

static void gcs_qrcode_task_process(void *param, void *param2, void *param3)
{
	int ret = 0;
	struct video_buffer *vbuf, *last_vbuf;
	struct video_format fmt;
	img_frame_t img;
	static uint32_t retry_count = 0;
    qrcode_img_info_t img_info;

	last_vbuf = NULL;

	/* Get default/native format */
	video_get_format(video, VIDEO_EP_OUT, &fmt);

	while (qrcode_handle.state == GCS_QRCODE_STATUS_RUNNING) {
        ret = video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000));
        if (ret != 0) {
            retry_count++;
            if (retry_count > 3) {
                LOG_ERR("video_dequeue error: %d", ret);
                break;
            }
            LOG_WRN("video_dequeue error: %d", ret);
            continue;
        } else {
            retry_count = 0;
        }

        
        img.fmt = PIX_FMT_VYUY422;
        img.width = IMAGE_WIDTH;
        img.height = IMAGE_HEIGHT;
        img.len = IMAGE_SIZE;
        img.data = vbuf->buffer;

        uint32_t tstamp;
        tstamp = k_uptime_get_32();
        qrcode_gcl_stream_write((uint8_t *)&img, sizeof(img_frame_t));

#ifdef CONFIG_WEBUSB_DEBUG
        if ((qrcode_handle.params.mode == QRCODE_GCS_WORK_MODE_DEBUG) && webusb_has_configured()) {
            if (atomic_get(&webusb_trans_state) == WEBUSB_IDLE) {
                downsample(img.data, resample_img, IMAGE_WIDTH, IMAGE_HEIGHT, WEBUSB_IMAGE_DOWNSAMPLING, 1);
                atomic_set(&webusb_trans_state, WEBUSB_SEND_IMG);
                k_work_submit_to_queue(&qrcode_svc_workq, &webusb_work);
            }
        }
#endif
        img_info.width = IMAGE_WIDTH;
        img_info.height = IMAGE_HEIGHT;
        img_info.data = vbuf->buffer;
        if (m_qrcode_img_info_cb != NULL)
            m_qrcode_img_info_cb(img_info);

        k_sem_take(&m_sem_wait_rlt, K_MSEC(2000));
        tstamp = k_uptime_get_32() - tstamp;
        LOG_DBG("stream write cost time %d ms",tstamp);

		if (last_vbuf != NULL) {
			ret = video_enqueue(video, VIDEO_EP_OUT, last_vbuf);
			if (ret) {
				LOG_ERR("Unable to requeue select video buf");
			}
		}
		last_vbuf = vbuf;
    }

    if (last_vbuf != NULL) {
        ret = video_enqueue(video, VIDEO_EP_OUT, last_vbuf);
        if (ret) {
            LOG_ERR("Unable to requeue select video buf");
        }
    }

    k_sem_give(&m_sem_wait_video_stop);
}

int qrcode_service_gcs_start(void)
{
	RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (qrcode_handle.state != GCS_QRCODE_STATUS_INIT));

    if (!device_is_ready(video)) {
		LOG_ERR("Video device is not ready.");
		return -GCL_ERR_BUSY;
	}

	qrcode_gcl_prepare();
	qrcode_gcl_engine_start();
	video_stream_start(video);
	qrcode_handle.state = GCS_QRCODE_STATUS_RUNNING;

	task_kid = k_thread_create(&gcs_qrcode_task_thread, task_stack, K_THREAD_STACK_SIZEOF(task_stack), gcs_qrcode_task_process,
					NULL, NULL, NULL, GCS_QRCODE_TASK_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(task_kid,"gcs_qrcode_task_thread");

	return GCL_OK;
}

int qrcode_service_gcs_stop(void)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (qrcode_handle.state != GCS_QRCODE_STATUS_RUNNING));

    struct video_buffer *vbuf;
 
    qrcode_handle.state = GCS_QRCODE_STATUS_INIT;
    k_sem_take(&m_sem_wait_video_stop, K_MSEC(50));
    video_stream_stop(video);
    while (0 == video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(200))) {
        video_enqueue(video, VIDEO_EP_OUT, vbuf);
	}

    qrcode_gcl_engine_stop();
    k_thread_abort(task_kid);
    k_thread_join(task_kid, K_FOREVER);
    k_sem_take(&m_sem_wait_engine_stop, K_MSEC(50));

    return GCL_OK;
}

void qrcode_service_gcs_rlt_callback(qrcode_service_gcs_rlt_cb rlt_cb)
{
    m_qrcode_rlt_cb = rlt_cb;
}

void qrcode_service_gcs_img_info_callback(qrcode_service_gcs_img_info_cb img_info)
{
    m_qrcode_img_info_cb = img_info;
}

#ifdef CONFIG_WEBUSB_DEBUG
void downsample(unsigned char *input_image, unsigned char *output_image,
                uint32_t img_w, uint32_t img_h, uint8_t downsampling,
                uint8_t alg_type) {
  uint32_t new_w = img_w / downsampling;
  uint32_t new_h = img_h / downsampling;

  if (alg_type == 0) {
    // Nearest neighbor algorithm
    for (uint32_t y = 0; y < new_h; ++y) {
      for (uint32_t x = 0; x < new_w; ++x) {
        uint32_t input_idx = (y * downsampling * img_w + x * downsampling) * 2;
        uint32_t output_idx = (y * new_w + x) * 2;
        output_image[output_idx] = input_image[input_idx];     // V
        output_image[output_idx + 1] = input_image[input_idx + 1]; // Y
        output_image[output_idx + 2] = input_image[input_idx + 2]; // U
        output_image[output_idx + 3] = input_image[input_idx + 3]; // Y
      }
    }
  } else if (alg_type == 1) {
    // Averaging algorithm
    for (uint32_t y = 0; y < new_h; ++y) {
      for (uint32_t x = 0; x < new_w; ++x) {
        uint32_t output_idx = (y * new_w + x) * 2;
        uint32_t sum_v = 0, sum_y1 = 0, sum_u = 0, sum_y2 = 0;

        for (uint8_t dy = 0; dy < downsampling; ++dy) {
          for (uint8_t dx = 0; dx < downsampling; ++dx) {
            uint32_t input_idx = ((y * downsampling + dy) * img_w + x * downsampling + dx) * 2;

            sum_v += input_image[input_idx];
            sum_y1 += input_image[input_idx + 1];
            sum_u += input_image[input_idx + 2];
            sum_y2 += input_image[input_idx + 3];
          }
        }

        output_image[output_idx] = sum_v / (downsampling * downsampling);
        output_image[output_idx + 1] = sum_y1 / (downsampling * downsampling);
        output_image[output_idx + 2] = sum_u / (downsampling * downsampling);
        output_image[output_idx + 3] = sum_y2 / (downsampling * downsampling);
      }
    }
  } else if (alg_type == 2) {
    // 直接丢掉yuv数据
    int pos = 0;
    // Process every other line.
    for (int pixelY = 0; pixelY < img_h; pixelY += downsampling) { 
        // Work in blocks of 2 pixels, we discard the second.
        for (int pixelX = 0; pixelX < img_w; pixelX += 2 * downsampling) {
            // Position of pixel bytes.
            int start = ((pixelY * img_w) + pixelX) * 2;

            output_image[pos] = input_image[start];
            output_image[pos + 1] = input_image[start + 1];
            output_image[pos + 2] = input_image[start + 2];
            output_image[pos + 3] = input_image[start + 3];

            pos += 4;
        }
    }
  }
}

static void webusb_send_img(uint8_t *data)
{
    img_info_t img_info;
    uint32_t data_len;
    
    img_info.width = IMAGE_WIDTH;
    img_info.height = IMAGE_HEIGHT;
    img_info.format = FORMAT_VYUY_422;
    img_info.scale = WEBUSB_IMAGE_SCALE;

    webusb_gcl_send_image_info(img_info);

    uint32_t dst_width = IMAGE_WIDTH * WEBUSB_IMAGE_SCALE;
    uint32_t dst_height = IMAGE_HEIGHT * WEBUSB_IMAGE_SCALE;
    data_len = dst_width * dst_height * 2;
    if (resample_img != NULL) {
        if (webusb_gcl_send_bitmap(resample_img, data_len) < 0) {
            LOG_WRN("send_bitmap FAILED.");
        }
    }
}

static void webusb_qrcode_rlt_data_fill(alg_rlt_t *rlt, int detect_rlt)
{
    int len;
    int count = 0;

    // memcpy(webusb_data, (uint8_t *)&rlt->detect_cnt, 4);
    webusb_data_len = 4;
    for (int i = 0; i < rlt->detect_cnt; i++) {
        if ((detect_rlt & (1 << i)) == 0) {
            continue;
        }

        count++;
        len = sizeof(ls_rect) + sizeof(int) + rlt->detect_rlt[i].qrcode_result.payload_len;
        if (webusb_data_len + len > WEBUSB_DATA_MAX_LEN) {
            break;
        }

        memcpy(&webusb_data[webusb_data_len], (uint8_t *)&rlt->detect_rlt[i].qrcode_rect, sizeof(ls_rect));
        webusb_data_len += sizeof(ls_rect);
        memcpy(&webusb_data[webusb_data_len], (uint8_t *)&rlt->detect_rlt[i].qrcode_result.payload_len, sizeof(int));
        webusb_data_len += sizeof(int);
        memcpy(&webusb_data[webusb_data_len], rlt->detect_rlt[i].qrcode_result.payload, rlt->detect_rlt[i].qrcode_result.payload_len);
        webusb_data_len += rlt->detect_rlt[i].qrcode_result.payload_len;
    }

    memcpy(webusb_data, (uint8_t *)&count, 4);
}

static void webusb_transfer_rlt_handler(struct k_work *item)
{
    int detect_cnt;

    if (webusb_has_configured()) {
        if (atomic_get(&webusb_trans_state) == WEBUSB_SEND_IMG) {
            webusb_send_img(resample_img);
            k_sem_take(&m_sem_wait_send_rlt, K_FOREVER);
            memcpy((uint8_t *)&detect_cnt, webusb_data, 4);
            if (detect_cnt > 0) {
                webusb_gcl_send_qrcode(webusb_data, webusb_data_len);
            }
            atomic_set(&webusb_trans_state, WEBUSB_IDLE);
        }
    }
}

static int qrcode_service_gcs_works_init(void)
{
	k_work_queue_init(&qrcode_svc_workq);
	k_work_queue_start(&qrcode_svc_workq, qrcode_svc_workq_stack,
			   K_THREAD_STACK_SIZEOF(qrcode_svc_workq_stack), 5, NULL);
	k_work_init(&webusb_work, webusb_transfer_rlt_handler);

	return 0;
}

SYS_INIT(qrcode_service_gcs_works_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
#endif
