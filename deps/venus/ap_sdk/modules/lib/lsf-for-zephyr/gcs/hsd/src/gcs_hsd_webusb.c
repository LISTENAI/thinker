#include "gcl_heap.h"
#include "gcl_webusb.h"
#include "gcl_webusb_listenai_protocol.h"
#include "gcs_hsd_webusb.h"

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

LOG_MODULE_REGISTER(gcs_hsd_webusb, CONFIG_GCS_HSD_LOG_LEVEL);

#define VIDEO_WIDTH  (640)
#define VIDEO_HEIGHT (480)

#define WEBUSB_IMAGE_DIVISOR (5)

#define RESAMPLE_WIDTH	(VIDEO_WIDTH / WEBUSB_IMAGE_DIVISOR)
#define RESAMPLE_HEIGHT (VIDEO_HEIGHT / WEBUSB_IMAGE_DIVISOR)
#define RESAMPLE_BYTES	(RESAMPLE_WIDTH * RESAMPLE_HEIGHT * 3)

struct webusb_shoulder {
	ifr_rect head_shoulder_rect;
	float score;
	uint32_t detect_loss_cnt;
	uint32_t id;
	uint32_t loss_cnt_thres;
	uint32_t update;
	float iou_score;
} __packed;

struct webusb_gesture {
	uint32_t gesture;
	float score;
	uint32_t status;
	struct {
		uint32_t x;
		uint32_t y;
		uint32_t w;
		uint32_t h;
	} __packed rect;
	uint32_t id;
} __packed;

static K_THREAD_STACK_DEFINE(webusb_work_q_stack_area, KB(4));
static struct k_work_q webusb_work_q;
static struct k_work webusb_work;

static atomic_t webusb_busy;
static K_SEM_DEFINE(sem_wait_send_result, 0, 1);

static uint8_t *webusb_img;
static struct webusb_shoulder webusb_shoulders[5];
static uint32_t webusb_shoulders_cnt;
static struct webusb_gesture webusb_gesture;

static void webusb_downsample(const uint8_t *src);

int gcs_hsd_webusb_prepare(void)
{
	if (webusb_img == NULL) {
		webusb_img = gcl_heap_caps_malloc(RESAMPLE_BYTES,
						  GCL_HEAP_MALLOC_PSRAM | GCL_HEAP_MALLOC_32BYTE);
	}

	if (webusb_img == NULL) {
		LOG_ERR("webusb_img (%d) malloc failed", RESAMPLE_BYTES);
		return -ENOMEM;
	}

	return 0;
}

void gcs_hsd_webusb_cleanup(void)
{
	if (webusb_img != NULL) {
		gcl_heap_free(webusb_img);
	}
}

void gcs_hsd_webusb_feed(const uint8_t *img)
{
	if (webusb_has_configured() && atomic_set(&webusb_busy, 1) == 0) {
		webusb_downsample(img);
		k_work_submit_to_queue(&webusb_work_q, &webusb_work);
	}
}

void gcs_hsd_webusb_report(const struct hsd_gcs_info *info)
{
	if (atomic_get(&webusb_busy) == 1) {
		memset(webusb_shoulders, 0, sizeof(webusb_shoulders));

		webusb_shoulders_cnt = MIN(info->results_cnt, ARRAY_SIZE(webusb_shoulders));

		for (uint32_t i = 0; i < webusb_shoulders_cnt; i++) {
			const head_shoulder_detect *result = &info->results[i];
			webusb_shoulders[i].head_shoulder_rect.x = result->rect.x;
			webusb_shoulders[i].head_shoulder_rect.y = result->rect.y;
			webusb_shoulders[i].head_shoulder_rect.w = result->rect.w;
			webusb_shoulders[i].head_shoulder_rect.h = result->rect.h;
			webusb_shoulders[i].score = result->score;
			webusb_shoulders[i].detect_loss_cnt = result->detect_loss_cnt;
			webusb_shoulders[i].id = result->id;
			webusb_shoulders[i].loss_cnt_thres = result->loss_cnt_thres;
			webusb_shoulders[i].update = result->update;
			webusb_shoulders[i].iou_score = result->iou_score;
		}

		const head_shoulder_detect *first = &info->results[0];
		webusb_gesture.gesture = first->gesture_state;
		webusb_gesture.score = first->gesture_scores[first->gesture_state];
		webusb_gesture.status = first->gesture_status[first->gesture_state];
		webusb_gesture.rect.x = first->rect.x;
		webusb_gesture.rect.y = first->rect.y;
		webusb_gesture.rect.w = first->rect.w;
		webusb_gesture.rect.h = first->rect.h;
		webusb_gesture.id = first->id;

		k_sem_give(&sem_wait_send_result);
	}
}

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
					const uint32_t src_idx = (src_y * VIDEO_WIDTH + src_x) * 2;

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
		img_info.width = VIDEO_WIDTH;
		img_info.height = VIDEO_HEIGHT;
		img_info.format = FORMAT_VYUY_422;
		img_info.scale = 1.0f / WEBUSB_IMAGE_DIVISOR;
		webusb_gcl_send_image_info(img_info);

		webusb_gcl_send_bitmap(webusb_img, RESAMPLE_BYTES);

		k_sem_take(&sem_wait_send_result, K_FOREVER);
		webusb_gcl_send_shoulder((uint8_t *)webusb_shoulders,
					 sizeof(struct webusb_shoulder) * webusb_shoulders_cnt);
		webusb_gcl_send_gesture((uint8_t *)&webusb_gesture, sizeof(webusb_gesture));

		atomic_clear(&webusb_busy);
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
