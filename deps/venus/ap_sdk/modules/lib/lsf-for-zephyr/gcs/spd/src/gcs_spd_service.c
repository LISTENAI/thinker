/*
 * Copyright (c) 2023, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/kernel.h>
#include <zephyr/device.h>
#include <drivers/csk6_video_extend.h>
#include "gcs_spd_service.h"
#include "spd_gcl.h"
#include "errno_gcp.h"
#include "gcl_heap.h"
#ifdef CONFIG_WEBUSB_DEBUG
#include "gcl_webusb_listenai_protocol.h"
#include "gcl_webusb.h"
#include "webusb_spd_data.h"
#endif

#include "zephyr/logging/log.h"
LOG_MODULE_REGISTER(gcs_spd_service, CONFIG_LOG_DEFAULT_LEVEL);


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


#define SPD_PARAMS_WORK_MODE                        (SPD_GCS_WORK_MODE_NORMAL)
#define SPD_PARAMS_SBT_ALG_EN                       (1)
#define SPD_PARAMS_SPD_ALG_EN                       (1)
#define SPD_PARAMS_SBT_ALG_THOLD                    (0.4)
#define SPD_PARAMS_SBT_LOST_COUNT                   (6)
#define SPD_PARAMS_SBT_IOU_THOLD                    (0.2)
#define SPD_PARAMS_SBT_PIXEL_THOLD                  (15)
#define SPD_PARAMS_SPD_DECISION_TIME                (5)
#define SPD_PARAMS_CAMERA_EXPOSURE                  (0x40)
#define SPD_PARAMS_SPD_HAND_DROP_THOLD				(0)
#define SPD_PARAMS_SPD_HAND_HOLD_FACE_THOLD         (0)
#define SPD_PARAMS_SPD_HAND_NORMAL_THOLD			(0)
#define SPD_PARAMS_SPD_BODY_LAYONTABLE_THOLD		(0)
#define SPD_PARAMS_SPD_BODY_TILTED_THOLD			(0)
#define SPD_PARAMS_SPD_BODY_HUNCHBACK_THOLD         (0)
#define SPD_PARAMS_SPD_BODY_NORMAL_THOLD			(0)
#define SPD_PARAMS_SPD_BODY_LEAVE_THOLD             (0)
#define SPD_DECISION_FRAME_NUM                      (50)

#define GCS_SPD_TASK_PRIORITY  CONFIG_GCS_SPD_SERVICE_TASK_PRIORITY
#define GCS_SPD_TASK_STACK_SIZE  CONFIG_GCS_SPD_SERVICE_TASK_STACK_SIZE

#define GCS_SPD_EVENT_PRIORITY  CONFIG_GCS_SPD_SERVICE_EVENT_PRIORITY
#define GCS_SPD_EVENT_STACK_SIZE  CONFIG_GCS_SPD_SERVICE_EVENT_STACK_SIZE


#ifdef CONFIG_SPD_VIDEO_DEV_DVP
#define VIDEO_DEV    DT_NODELABEL(dvp)
#elif defined (CONFIG_SPD_VIDEO_DEV_SW_GENERATOR)
#define VIDEO_DEV    "VIDEO_SW_GENERATOR"
#endif

#define VBUF_NUM     CONFIG_VIDEO_BUFFER_POOL_NUM_MAX
#define IMAGE_HEIGHT 480
#define IMAGE_WIDTH  640
#define IMAGE_SIZE   (IMAGE_WIDTH * IMAGE_HEIGHT * 2)
#define SPD_TIMER_PERIOD_MS (1000)

static K_MUTEX_DEFINE(m_mutex);
static K_SEM_DEFINE(m_sem_wait_rlt, 0, 1);
static K_SEM_DEFINE(m_sem_wait_video_stop, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_start, 0, 1);
static K_SEM_DEFINE(m_sem_wait_engine_stop, 0, 1);

K_MSGQ_DEFINE(gcs_spd_msgq, sizeof(spd_gcs_msg_t), 10, 4);

static K_THREAD_STACK_DEFINE(task_stack, GCS_SPD_TASK_STACK_SIZE);
static struct k_thread gcs_spd_task_thread;
static k_tid_t task_kid;

static K_THREAD_STACK_DEFINE(event_stack, GCS_SPD_EVENT_STACK_SIZE);
static struct k_thread gcs_spd_event_thread;
static k_tid_t event_kid;

typedef enum {
    PIX_FMT_VYUY422 = PIX_FMT_BGRA8888 + 1,
} img_fmt_e;

enum {
	GCS_SPD_INIT_STATE = 0,
	GCS_SPD_PAUSE_STATE,
	GCS_SPD_RESUME_STATE,
};

typedef struct {
    uint16_t fmt;
    uint16_t width;
    uint16_t height;
    uint32_t len;
    uint8_t* data;
}__attribute__((packed))img_frame_t;

typedef struct {
    SPD_HAND_STAT hand_state;
    uint32_t hand_frame_cnt;
    SPD_BODY_STAT body_state;
    uint32_t body_frame_cnt;
}__attribute__((packed)) spd_decision_element_t;

typedef struct{
    gcs_spd_status_e state;
    spd_service_gcs_params_t params;
    spd_decision_element_t spd_dec_elem;
    spd_alg_rlt_t alg_rlt;
    sit_pos_rlt_t decision_rlt;
    sit_pos_rlt_t report_rlt;
    SPD_HAND_STAT hand_state;
    float hand_score;
    SPD_BODY_STAT body_state;
    float body_score;
    struct video_buffer *last_vbuf;
#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
    struct video_buffer *select_vbuf;
#endif
}__attribute__((packed)) spd_gcs_handle_t;

static uint32_t spd_decision_ts;
static spd_service_gcs_alg_all_rlt m_alg_all_rlt_cb;
static spd_service_gcs_alg_rlt m_alg_cb;
static spd_service_gcs_sit_pos_rlt_cb m_sit_pos_rlt_cb;
static exception_handle_cb m_exception_handle_cb;
static spd_service_gcs_pause_complete_cb m_pause_complete_cb;
static spd_service_gcs_resume_complete_cb m_resume_complete_cb;

static spd_gcs_handle_t spd_handle = {
    .state = GCS_SPD_STATUS_UNINIT,
};

static atomic_t pause_state = GCS_SPD_INIT_STATE;
struct k_timer timer;
const struct device *video;

#ifdef CONFIG_WEBUSB_DEBUG
#define WEBUSB_IMAGE_DOWNSAMPLING CONFIG_IMAGE_DOWNSAMPLING
#define WEBUSB_IMAGE_SCALE (1.0f / WEBUSB_IMAGE_DOWNSAMPLING)
spd_detect_usb_t sit_pos;

#define RESAMPLE_HEIGHT (IMAGE_HEIGHT / WEBUSB_IMAGE_DOWNSAMPLING)
#define RESAMPLE_WIDTH (IMAGE_WIDTH / WEBUSB_IMAGE_DOWNSAMPLING)

static struct k_work_q spd_svc_workq;
static K_THREAD_STACK_DEFINE(spd_svc_workq_stack_area, 4096);
struct k_work webusb_work;

enum {
    WEBUSB_IDLE,            // 在webusb空闲时才能更新要发送的图片数据(usb传输的时间大于算法处理的时间，需要丢帧处理)
    WEBUSB_SEND_IMG,        // 表示当前正在发送图片
    WEBUSB_WAIT_SEND_RLT,   // 表示当前可以更新要传输的算法结果，用于确保当前传输的图片和结果是一致的
};
static atomic_t webusb_trans_state;
static K_SEM_DEFINE(m_sem_wait_send_rlt, 0, 1);

static uint8_t *resample_img;
static void webusb_sit_pos_data_fill(spd_alg_rlt_t *rlt);
extern void downsample(unsigned char *input_image, unsigned char *output_image, uint32_t img_w, uint32_t img_h, uint8_t downsampling,uint8_t alg_type);
#endif

static inline int mutex_lock(void)
{
	return k_mutex_lock(&m_mutex, K_FOREVER);
}

static inline int mutex_unlock(void)
{
	return k_mutex_unlock(&m_mutex);
}

static void spd_gcs_vidoe_buf_enqueue(struct video_buffer *vbuf)
{
    int ret;
    
    mutex_lock();
    if (NULL != vbuf) {
        ret = video_enqueue(video, VIDEO_EP_OUT, vbuf);
        if (ret) {
            LOG_ERR("Unable to requeue select video buf");
        }
    }

    mutex_unlock();
}

static void spd_decision_process(body_detect rlt)
{
    spd_decision_element_t *dec_elem = &spd_handle.spd_dec_elem;
    SPD_HAND_STAT cur_hand_state = SPD_HAND_COUNT;
    SPD_BODY_STAT cur_body_state = SPD_BODY_COUNT;

    float hand_probs_thold[] = {spd_handle.params.spd_hand_drop_thold, 
                                spd_handle.params.spd_hand_hold_face_thold,
                                spd_handle.params.spd_hand_normal_thold};
    float body_probs_thold[] = {spd_handle.params.spd_body_layontable_thold,
                                spd_handle.params.spd_body_tilted_thold,
                                spd_handle.params.spd_body_hunchback_thold,
                                spd_handle.params.spd_body_normal_thold,
                                spd_handle.params.spd_body_leave_thold
    };

    if (rlt.spd_hand_state != SPD_HAND_COUNT) {
        if (rlt.spd_hand_probs[rlt.spd_hand_state] >= hand_probs_thold[rlt.spd_hand_state]) {
            cur_hand_state = rlt.spd_hand_state;
        }
    }
    if (rlt.spd_body_state != SPD_BODY_COUNT) {
        if (rlt.spd_body_probs[rlt.spd_body_state] >= body_probs_thold[rlt.spd_body_state]) {
            cur_body_state = rlt.spd_body_state;
        }
    }

    if (dec_elem->hand_state != cur_hand_state) {
        dec_elem->hand_state = cur_hand_state;
        spd_handle.decision_rlt.spd_hand_state = SPD_HAND_COUNT;
        dec_elem->hand_frame_cnt = 0;
    } else {
        dec_elem->hand_frame_cnt++;
    }

    if (dec_elem->body_state != cur_body_state) {
        dec_elem->body_state = cur_body_state;
        spd_handle.decision_rlt.spd_body_state = SPD_BODY_COUNT;
        dec_elem->body_frame_cnt = 0;
    } else {
        dec_elem->body_frame_cnt++;
    }

#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
    float score_sum, last_score_sum;
    if (spd_handle.select_vbuf == NULL) {
        spd_handle.select_vbuf = spd_handle.last_vbuf;
        spd_handle.last_vbuf = NULL;
    } else {
        if ((spd_handle.hand_state == cur_hand_state) && (spd_handle.body_state == cur_body_state)) {
            last_score_sum = spd_handle.hand_score + spd_handle.body_score;
            score_sum = rlt.spd_hand_probs[cur_hand_state] + rlt.spd_body_probs[cur_body_state];
            if (score_sum > last_score_sum) {
                spd_gcs_vidoe_buf_enqueue(spd_handle.select_vbuf);
                spd_handle.select_vbuf = spd_handle.last_vbuf;
                spd_handle.last_vbuf = NULL;
            }
        } else if (spd_handle.body_state == cur_body_state) {
            if (rlt.spd_body_probs[cur_hand_state] > spd_handle.body_score) {
                spd_gcs_vidoe_buf_enqueue(spd_handle.select_vbuf);
                spd_handle.select_vbuf = spd_handle.last_vbuf;
                spd_handle.last_vbuf = NULL;
            }
        } else if (spd_handle.hand_state == cur_hand_state) {
            if (rlt.spd_hand_probs[cur_body_state] > spd_handle.hand_score) {
                spd_gcs_vidoe_buf_enqueue(spd_handle.select_vbuf);
                spd_handle.select_vbuf = spd_handle.last_vbuf;
                spd_handle.last_vbuf = NULL;
            }
        } else {
            spd_gcs_vidoe_buf_enqueue(spd_handle.select_vbuf);
            spd_handle.select_vbuf = spd_handle.last_vbuf;
            spd_handle.last_vbuf = NULL;
        }
    }
#endif

    if (dec_elem->hand_frame_cnt >= spd_handle.params.spd_frame_num) {
        spd_handle.decision_rlt.spd_hand_state = cur_hand_state;
        dec_elem->hand_frame_cnt = 0;
        spd_handle.hand_state = SPD_HAND_COUNT;
#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
        if (spd_handle.params.mode != SPD_GCS_WORK_MODE_DEBUG) {
            spd_gcs_vidoe_buf_enqueue(spd_handle.decision_rlt.video_img);
            spd_handle.decision_rlt.video_img = spd_handle.select_vbuf;
            spd_handle.select_vbuf = NULL;
        }
#endif
    }

    if (dec_elem->body_frame_cnt >= spd_handle.params.spd_frame_num) {
        spd_handle.decision_rlt.spd_body_state = cur_body_state;
        dec_elem->body_frame_cnt = 0;
        spd_handle.body_state = SPD_BODY_COUNT;
#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
        if (spd_handle.params.mode != SPD_GCS_WORK_MODE_DEBUG) {
            if (spd_handle.select_vbuf != NULL) {
                spd_gcs_vidoe_buf_enqueue(spd_handle.decision_rlt.video_img);
                spd_handle.decision_rlt.video_img = spd_handle.select_vbuf;
                spd_handle.select_vbuf = NULL;
            }
        }
#endif
    }

    LOG_DBG("spd_hand_state: %d spd_body_state: %d hand_state: %d body_state: %d",
            cur_hand_state, cur_body_state, spd_handle.decision_rlt.spd_hand_state, spd_handle.decision_rlt.spd_body_state);
}

static void spd_gcl_event_cb(uint32_t event, void *event_data, uint32_t event_data_len, void *priv)
{
    spd_gcs_msg_t msg;
    int ret;
    
    if (event == SPD_CB_EVENT_ENGINE_STARTED)
    {
        k_sem_give(&m_sem_wait_engine_start);
    }
    else if (event == SPD_CB_EVENT_ENGINE_STOPED)
    {
        k_sem_give(&m_sem_wait_engine_stop);
    }
    else if (event == SPD_CB_EVENT_ENGINE_STREAM_EVENT)
    {

    }
    else if (event == SPD_CB_EVENT_SPD_ALGO_RLT)
    {
        msg.event = GCS_EVENT_SPD_ALGO_RLT;
        msg.data = (uint8_t *)&spd_handle.alg_rlt;
        msg.len = sizeof(spd_alg_rlt_t);
        memcpy(msg.data, event_data, event_data_len);
        ret = k_msgq_put(&gcs_spd_msgq, &msg, K_NO_WAIT);
        if (0 != ret) {
            LOG_ERR("GCS_EVENT_SPD_ALGO_RLT msg put err, ret:%d", ret);
        }
    }
}

static void init_callback(void)
{
	int ret = 0;

    uint32_t event = SPD_CB_EVENT_ENGINE_STARTED | SPD_CB_EVENT_ENGINE_STOPED |
                     SPD_CB_EVENT_ENGINE_STREAM_EVENT | SPD_CB_EVENT_SPD_ALGO_RLT;
	ret = spd_gcl_add_callback(event, spd_gcl_event_cb, NULL);
}

static void paramter_deinit(spd_service_gcs_params_t *params)
{
    params->mode = SPD_PARAMS_WORK_MODE;
    params->sbt_alg_en = SPD_PARAMS_SBT_ALG_EN;
    params->spd_alg_en = SPD_PARAMS_SPD_ALG_EN;
    params->sbt_alg_thold = SPD_PARAMS_SBT_ALG_THOLD;
    params->sbt_lost_count = SPD_PARAMS_SBT_LOST_COUNT;
    params->sbt_iou_thold = SPD_PARAMS_SBT_IOU_THOLD;
    params->sbt_pixel_thold = SPD_PARAMS_SBT_PIXEL_THOLD;
    params->spd_hand_drop_thold = SPD_PARAMS_SPD_HAND_DROP_THOLD;
    params->spd_hand_hold_face_thold = SPD_PARAMS_SPD_HAND_HOLD_FACE_THOLD;
    params->spd_hand_normal_thold = SPD_PARAMS_SPD_HAND_NORMAL_THOLD;
    params->spd_body_layontable_thold = SPD_PARAMS_SPD_BODY_LAYONTABLE_THOLD;
    params->spd_body_tilted_thold = SPD_PARAMS_SPD_BODY_TILTED_THOLD;
    params->spd_body_hunchback_thold = SPD_PARAMS_SPD_BODY_HUNCHBACK_THOLD;
    params->spd_body_normal_thold = SPD_PARAMS_SPD_BODY_NORMAL_THOLD;
    params->spd_body_leave_thold = SPD_PARAMS_SPD_BODY_LEAVE_THOLD;
    params->spd_decision_time = SPD_PARAMS_SPD_DECISION_TIME;
    
    params->camera_exposure = SPD_PARAMS_CAMERA_EXPOSURE;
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

static void gcs_event_spd_decision_process(void)
{
    if (m_sit_pos_rlt_cb != NULL) {
#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
        spd_gcs_vidoe_buf_enqueue(spd_handle.report_rlt.video_img);
        spd_handle.report_rlt = spd_handle.decision_rlt;
        spd_handle.decision_rlt.video_img = NULL;
#endif
        m_sit_pos_rlt_cb(spd_handle.report_rlt);
    }
}

static void gcs_event_spd_algo_rlt_process(spd_gcs_msg_t msg)
{
    spd_alg_rlt_t *rlt = NULL;

    if (msg.len != sizeof(spd_alg_rlt_t)){
        return;
    }

    rlt = (spd_alg_rlt_t *)msg.data;

    // LOG_INF("body detect x = %d\t y=%d\t w=%d\t h=%d\t score=%f\n",
    //             rlt->sit_rlt.rect.x, rlt->sit_rlt.rect.y, 
    //             rlt->sit_rlt.rect.w, rlt->sit_rlt.rect.h, rlt->sit_rlt.score);

    // for (int i = 0; i < rlt->sit_rlt.n_keypoints; i++)
    // {
    //     LOG_INF("point%d=[%f,%f]\n",i,rlt->sit_rlt.keypoints[i].x,rlt->sit_rlt.keypoints[i].y);
    // }

    // //handle
    // for(int i = 0; i < SPD_HAND_COUNT; i++)
    // {
    //     LOG_INF("score:%f   ",rlt->sit_rlt.spd_hand_probs[i]);
    // }

    // //body
    // for (int i = 0; i < SPD_BODY_COUNT; i++)
    // {
    //     LOG_INF("score:%f   ", rlt->sit_rlt.spd_body_probs[i]);
    // }

#ifdef CONFIG_WEBUSB_DEBUG
    if (spd_handle.params.mode == SPD_GCS_WORK_MODE_DEBUG) {
        if (atomic_get(&webusb_trans_state) == WEBUSB_SEND_IMG) {
            webusb_sit_pos_data_fill(rlt);
            k_sem_give(&m_sem_wait_send_rlt);
            // atomic_set(&webusb_trans_state, WEBUSB_WAIT_SEND_RLT);
        }
    }
#endif

    if (rlt->body_count > 0) {
        if (spd_handle.params.spd_alg_en) {
            spd_decision_process(rlt->sit_rlt);
            if (m_alg_cb != NULL) {
                m_alg_cb(rlt);
            }
        }

    } else {
        spd_handle.decision_rlt.spd_hand_state = SPD_HAND_COUNT;
        spd_handle.decision_rlt.spd_body_state = SPD_BODY_COUNT;
    }

    return;
}

static void gcs_spd_event_process(void *param, void *param2, void *param3)
{
    spd_gcs_msg_t msg;

    while(1) {
        if(0 < k_msgq_get(&gcs_spd_msgq, &msg, K_FOREVER)){
            continue;
        }
        switch (msg.event) {
        case GCS_EVENT_SPD_DECISION:
            gcs_event_spd_decision_process();
            break;

        case GCS_EVENT_SPD_ALGO_RLT:
            gcs_event_spd_algo_rlt_process(msg);
            k_sem_give(&m_sem_wait_rlt);
            break;
        }
	}
}

static void spd_timer_process(struct k_timer *timer)
{
    uint32_t interval;
    uint32_t period;
    spd_gcs_msg_t msg;

    msg.len = 0;
    msg.data = NULL;
    if (spd_handle.params.spd_alg_en) {
        spd_decision_ts++;

        interval = spd_decision_ts * SPD_TIMER_PERIOD_MS;
        period = spd_handle.params.spd_decision_time * 1000;

        if (interval >= period) {
            spd_decision_ts = 0;
            msg.event = GCS_EVENT_SPD_DECISION;
            k_msgq_put(&gcs_spd_msgq, &msg, K_NO_WAIT);
        }
    }
}

int spd_service_gcs_init(void)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state != GCS_SPD_STATUS_UNINIT));

    int ret = 0;

    ret = spd_gcl_init();
    if (ret != GCL_OK){
        LOG_ERR("spd_gcl_init failed");
        return ret;
    }
    init_callback();
    paramter_deinit(&spd_handle.params);
#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
    spd_handle.decision_rlt.img_width = IMAGE_WIDTH;
    spd_handle.decision_rlt.img_height = IMAGE_HEIGHT;
#endif
    ret = video_device_init();
    if (ret != GCL_OK){
        LOG_ERR("video_device_init failed");
        return ret;
    }

    event_kid = k_thread_create(&gcs_spd_event_thread, event_stack, K_THREAD_STACK_SIZEOF(event_stack), gcs_spd_event_process,
                                NULL, NULL, NULL, GCS_SPD_EVENT_PRIORITY, 0, K_NO_WAIT);
    k_thread_name_set(event_kid, "gcs_spd_event_thread");

    k_timer_init(&timer, spd_timer_process, NULL);

    spd_handle.state = GCS_SPD_STATUS_INIT;

    return ret;
}

void spd_service_gcs_deinit(void)
{
    struct video_buffer *vbuf;

    spd_gcl_remove_callback(spd_gcl_event_cb);
#ifdef CONFIG_WEBUSB_DEBUG
    if (NULL != resample_img) {
        gcl_heap_free(resample_img);
    }
#endif
    spd_gcl_deinit();
    video_stream_stop(video);
    while (0 == video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000))) {
		LOG_DBG("Release video buffer");
		video_buffer_release(vbuf);
	}
	k_thread_abort(event_kid);
	k_thread_join(event_kid, K_FOREVER);
    spd_handle.state = GCS_SPD_STATUS_UNINIT;
}

int spd_service_gcs_work_mode_set(spd_gcs_work_mode_e mode, spd_service_gcs_alg_rlt cb)
{   
#ifdef CONFIG_WEBUSB_DEBUG
    if (mode == SPD_GCS_WORK_MODE_DEBUG) {
        if (resample_img == NULL) {
            resample_img = gcl_heap_caps_malloc(RESAMPLE_WIDTH * RESAMPLE_HEIGHT * 2, GCL_HEAP_MALLOC_PSRAM|GCL_HEAP_MALLOC_32BYTE);
            if (NULL == resample_img) {
                LOG_ERR("resample_img malloc failde");
            }
        }
    } else {
        if (NULL != resample_img) {
            gcl_heap_free(resample_img);
        }
    }
#endif
    spd_handle.params.mode = mode;
    if (mode == SPD_GCS_WORK_MODE_DEBUG) {
        spd_service_gcs_alg_rlt_callback(cb);
    } else {
        spd_service_gcs_alg_rlt_callback(NULL);
    }

    return 0;
}

int spd_service_gcs_params_set(spd_service_gcs_params_t *params)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state != GCS_SPD_STATUS_INIT));

    int ret = 0;
    spd_gcl_params_t gcl_params = { 0 };

    memcpy(&spd_handle.params, params, sizeof(spd_service_gcs_params_t));
    gcl_params.sbt_alg_en = params->sbt_alg_en;
    gcl_params.spd_alg_en = params->spd_alg_en;
    gcl_params.sbt_alg_thold = params->sbt_alg_thold;
    gcl_params.sbt_lost_count = params->sbt_lost_count;
    gcl_params.sbt_iou_thold = params->sbt_iou_thold;
    gcl_params.sbt_pixel_thold = params->sbt_pixel_thold;

    ret = spd_gcl_params_set(&gcl_params);

    return ret;
}

int spd_service_gcs_params_get(spd_service_gcs_params_t *params)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state != GCS_SPD_STATUS_INIT));

    memcpy(params, &spd_handle.params, sizeof(spd_service_gcs_params_t));

    return 0;
}

static void gcs_spd_task_process(void *param, void *param2, void *param3)
{
    int ret = 0;
    struct video_buffer *vbuf;
    struct video_format fmt;
    img_frame_t img;
    static uint32_t retry_count = 0;
    static bool is_call_cb = true;

    spd_handle.last_vbuf = NULL;

	/* Get default/native format */
	video_get_format(video, VIDEO_EP_OUT, &fmt);

    while (spd_handle.state >= GCS_SPD_STATUS_RUNNING) {
        // 当pause时，图片数据不传给CP，直接丢掉，释放CP核算力给其他引擎
        if (atomic_get(&pause_state) == GCS_SPD_PAUSE_STATE) {
            if (is_call_cb && (m_pause_complete_cb != NULL)) {
                m_pause_complete_cb();
                is_call_cb = false;
            }
            k_msleep(10);
            continue;
        }
        is_call_cb = true;
        ret = video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_MSEC(1000));
        if (ret != 0) {
            retry_count++;
            if (retry_count > 3) {
                LOG_ERR("video_dequeue error: %d", ret);
                if (m_exception_handle_cb != NULL) {
                    m_exception_handle_cb();
                }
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
        img.len = SPD_FRAME_BYTES * 2;
        img.data = vbuf->buffer;
        spd_handle.last_vbuf = vbuf;

        uint32_t tstamp;
        tstamp = k_uptime_get_32();
        spd_gcl_stream_write((uint8_t *)&img, sizeof(img_frame_t));

#ifdef CONFIG_WEBUSB_DEBUG
#if CONFIG_SPD_USB_TRANSFER
        if(webusb_has_configured() && (spd_handle.params.mode == SPD_GCS_WORK_MODE_DEBUG)){
#else
        if ((spd_handle.params.mode == SPD_GCS_WORK_MODE_DEBUG) ) {
#endif
            k_msleep(20);
            if (atomic_get(&webusb_trans_state) == WEBUSB_IDLE) {
                downsample(img.data, resample_img, IMAGE_WIDTH, IMAGE_HEIGHT, WEBUSB_IMAGE_DOWNSAMPLING, 2);
                atomic_set(&webusb_trans_state, WEBUSB_SEND_IMG);
                k_work_submit_to_queue(&spd_svc_workq, &webusb_work);
            }
        }
#endif

        k_sem_take(&m_sem_wait_rlt,K_MSEC(300));
        tstamp = k_uptime_get_32() - tstamp;
        LOG_DBG("stream write cost time %d ms",tstamp);
        if (atomic_get(&pause_state) == GCS_SPD_RESUME_STATE) {
            if (m_resume_complete_cb != NULL) {
                m_resume_complete_cb();
            }
        }

        spd_gcs_vidoe_buf_enqueue(spd_handle.last_vbuf);
        spd_handle.last_vbuf = NULL;
    }
    spd_gcs_vidoe_buf_enqueue(spd_handle.last_vbuf);
    spd_handle.last_vbuf = NULL;

#ifdef CONFIG_SPD_RESULT_WITH_PICTURE
    spd_gcs_vidoe_buf_enqueue(spd_handle.select_vbuf);
    spd_handle.select_vbuf = NULL;
    spd_gcs_vidoe_buf_enqueue(spd_handle.decision_rlt.video_img);
    spd_handle.decision_rlt.video_img = NULL;
    spd_gcs_vidoe_buf_enqueue(spd_handle.report_rlt.video_img);
    spd_handle.report_rlt.video_img = NULL;
#endif

    k_sem_give(&m_sem_wait_video_stop);
}

static void spd_gcs_handle_reset(spd_gcs_handle_t *handle)
{
    handle->spd_dec_elem.hand_state = SPD_HAND_COUNT;
    handle->spd_dec_elem.hand_frame_cnt = 0;
    handle->spd_dec_elem.body_state = SPD_BODY_COUNT;
    handle->spd_dec_elem.body_frame_cnt = 0;
    handle->decision_rlt.spd_body_state = SPD_HAND_COUNT;
    handle->decision_rlt.spd_body_state = SPD_BODY_COUNT;
    handle->hand_state = SPD_HAND_COUNT;
    handle->hand_score = 0;
    handle->body_state = SPD_BODY_COUNT;
    handle->body_score = 0;
}

int spd_service_gcs_start(void)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state != GCS_SPD_STATUS_INIT));

    if (!device_is_ready(video)) {
		LOG_ERR("Video device is not ready.");
		return -GCL_ERR_BUSY;
	}

    spd_decision_ts = 0;

    spd_gcs_handle_reset(&spd_handle);
    video_set_ctrl(video, VIDEO_CID_CAMERA_GAIN_PARAMETERS, &spd_handle.params.camera_exposure);
    spd_gcl_prepare();
    spd_gcl_engine_start();
    k_sem_take(&m_sem_wait_engine_start, K_FOREVER);
    video_stream_start(video);
    spd_handle.state = GCS_SPD_STATUS_RUNNING;

    task_kid = k_thread_create(&gcs_spd_task_thread, task_stack, K_THREAD_STACK_SIZEOF(task_stack), gcs_spd_task_process,
                        NULL, NULL, NULL, GCS_SPD_TASK_PRIORITY, 0, K_NO_WAIT);
    k_thread_name_set(task_kid,"gcs_spd_task_thread");

    k_timer_start(&timer, K_MSEC(SPD_TIMER_PERIOD_MS), K_MSEC(SPD_TIMER_PERIOD_MS));

    return GCL_OK;
}

int spd_service_gcs_stop(void)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state >= GCS_SPD_STATUS_RUNNING));
    
    struct video_buffer *vbuf;
 
    spd_handle.state = GCS_SPD_STATUS_INIT;
    k_timer_stop(&timer);
    k_sem_take(&m_sem_wait_video_stop, K_FOREVER);
    video_stream_stop(video);
    while (0 == video_dequeue(video, VIDEO_EP_OUT, &vbuf, K_NO_WAIT)) {
        video_enqueue(video, VIDEO_EP_OUT, vbuf);
	}

    spd_gcl_engine_stop();
    k_thread_abort(task_kid);
    k_thread_join(task_kid, K_FOREVER);
    k_sem_take(&m_sem_wait_engine_stop, K_MSEC(50));

    return GCL_OK;
}

int spd_service_gcs_pause(spd_service_gcs_pause_complete_cb cb)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state != GCS_SPD_STATUS_RUNNING));

    atomic_set(&pause_state, GCS_SPD_PAUSE_STATE);
    m_pause_complete_cb = cb;

    return GCL_OK;
}

int spd_service_gcs_resume(spd_service_gcs_resume_complete_cb cb)
{
    RETURN_VAL_IF_TRUE(-GCL_ERR_INVALID_STATE, (spd_handle.state != GCS_SPD_STATUS_RUNNING));

    atomic_set(&pause_state, GCS_SPD_RESUME_STATE);
    m_resume_complete_cb = cb;
    return GCL_OK;
}

void spd_service_gcs_sit_pos_rlt_callback(spd_service_gcs_sit_pos_rlt_cb rlt_cb)
{
    m_sit_pos_rlt_cb = rlt_cb;
}

void spd_service_gcs_exception_handle_callback(exception_handle_cb cb)
{
    m_exception_handle_cb = cb;
}

void spd_service_gcs_alg_rlt_callback(spd_service_gcs_alg_rlt cb)
{
    m_alg_cb = cb;
}
void spd_service_gcs_alg_all_rlt_callback(spd_service_gcs_alg_all_rlt cb)
{
    m_alg_all_rlt_cb = cb;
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
#if CONFIG_SPD_RESULT_SEND_USB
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
#else

static void spd_service_gcs_send_img(spd_detect_usb_t *data, uint32_t data_len)
{
    img_info_t img_info;
    uint32_t img_data_len;
    spd_gcs_alg_all_rlt_t sit_pos;
    img_info.width = IMAGE_WIDTH;
    img_info.height = IMAGE_HEIGHT;
    img_info.format = FORMAT_VYUY_422;
    img_info.scale = WEBUSB_IMAGE_SCALE;


    uint32_t dst_width = IMAGE_WIDTH * WEBUSB_IMAGE_SCALE;
    uint32_t dst_height = IMAGE_HEIGHT * WEBUSB_IMAGE_SCALE;
    img_data_len = dst_width * dst_height * 2;
    if (resample_img != NULL) {
        if(m_alg_all_rlt_cb != NULL)
        {
            sit_pos.img_data = resample_img;
            sit_pos.img_len = img_data_len;
            sit_pos.spd_rlt = *data;
            sit_pos.spd_rlt_len = data_len;
            m_alg_all_rlt_cb(&sit_pos);
        }
    }
}
#endif
static void webusb_sit_pos_data_fill(spd_alg_rlt_t *rlt)
{
    int keypoint_index = 0;

    sit_pos.body_count = rlt->body_count;
    if (rlt->body_count > 0) {
        memcpy(&sit_pos.rect, &rlt->sit_rlt.rect,sizeof(rlt->sit_rlt.rect));

        sit_pos.detect_loss_cnt = rlt->sit_rlt.detect_loss_cnt;
        sit_pos.id = rlt->sit_rlt.id;
        sit_pos.score = rlt->sit_rlt.score;

        keypoint_index = 0;
        for (int i = 0; i < rlt->sit_rlt.n_keypoints; i++) {
            sit_pos.keypoints[keypoint_index++] = rlt->sit_rlt.keypoints[i].x;
            sit_pos.keypoints[keypoint_index++] = rlt->sit_rlt.keypoints[i].y;
            sit_pos.keypoints_score[i] = rlt->sit_rlt.keypoints[i].score;
        }

        sit_pos.spd_hand_state = rlt->sit_rlt.spd_hand_state;
        memcpy(sit_pos.spd_hand_probs, rlt->sit_rlt.spd_hand_probs, sizeof(rlt->sit_rlt.spd_hand_probs));
        sit_pos.spd_body_state = rlt->sit_rlt.spd_body_state;
        memcpy(&sit_pos.spd_body_probs, rlt->sit_rlt.spd_body_probs, sizeof(rlt->sit_rlt.spd_body_probs));
    }
}

static void webusb_transfer_rlt_handler(struct k_work *item)
{
    if (atomic_get(&webusb_trans_state) == WEBUSB_SEND_IMG) {
#if CONFIG_SPD_RESULT_SEND_USB
        webusb_send_img(resample_img);
#endif
        k_sem_take(&m_sem_wait_send_rlt, K_FOREVER);
        if (sit_pos.body_count > 0) {
#if CONFIG_SPD_RESULT_SEND_USB
            webusb_gcl_send_sitposture((uint8_t *)&sit_pos, sizeof(spd_detect_usb_t));
        }
#else 
#if CONFIG_SPD_DYNAMIC_DETECTION
            spd_service_gcs_send_img(&sit_pos, sizeof(spd_detect_usb_t));

        }
#else
        }
        spd_service_gcs_send_img(&sit_pos, sizeof(spd_detect_usb_t));
#endif
#endif
        atomic_set(&webusb_trans_state, WEBUSB_IDLE);
    }
}

static int spd_service_gcs_works_init(void)
{
	k_work_queue_init(&spd_svc_workq);
	k_work_queue_start(&spd_svc_workq, spd_svc_workq_stack_area,
			   K_THREAD_STACK_SIZEOF(spd_svc_workq_stack_area), 5, NULL);
	k_work_init(&webusb_work, webusb_transfer_rlt_handler);

	return 0;
}

SYS_INIT(spd_service_gcs_works_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
#endif
