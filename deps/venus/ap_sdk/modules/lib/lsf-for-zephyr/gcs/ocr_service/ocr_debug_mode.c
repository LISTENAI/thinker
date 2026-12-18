#include <zephyr/kernel.h>

#include "errno_gcp.h"
#include "scanocr_gcl.h"
#include "ocr_service_gcs.h"

#include <zephyr/cache.h>
#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(ocr_debug_mode, CONFIG_LOG_DEFAULT_LEVEL);

#define DEBUG_THREAD_STACK_SIZE (2048)
#define DEBUG_THREAD_PRIORITY (5)

#define IMG_WIDTH           (128)
#define IMG_HEIGHT          (180)
#define IMG_SIZE            (IMG_WIDTH * IMG_HEIGHT)
#define IMG_MSG_CNT (10)
#define CP2AP_PSARM_OFFSET (0x30000000)
#define CP2AP_PSRAM_ADDRESS(a) ((void*)((uint32_t)a - CP2AP_PSARM_OFFSET))

typedef struct{
	uint8_t* data;
	uint32_t max_len;
	uint32_t real_len;
	uint32_t w;
	uint32_t h;
	uint32_t image_cnt;
	uint32_t data_crc;
	uint32_t crc;
}debug_image_t;

typedef enum{
	e_event_idle = -1,
	e_event_raw = 0,
	e_event_stitch,
	e_event_cutline,
	e_event_ocr,
	e_event_max,
	e_event_scan,
} msg_event_e;

typedef struct{
	msg_event_e event;
    debug_image_t *addr;
}__attribute__((aligned(4))) debug_msgq_t;

K_MSGQ_DEFINE(debug_msgq, sizeof(debug_msgq_t), IMG_MSG_CNT, 4);

static msg_event_e debug_status = e_event_idle;

extern uint32_t gcs_crc32_init(uint32_t polynom);
extern uint32_t gcs_crc32_calc(const void *data, uint32_t size, uint32_t last);

extern void find_and_dispatch_status_cb(ocr_svc_gcs_status_e status);
extern void find_and_dispatch_frame_cb(ocr_svc_gcs_frame_t *frame, ocr_svc_gcs_frame_type_e frame_type);
extern ocr_svc_gcs_work_mode_e ocr_service_gcs_get_work_mode(void);
extern int ocr_service_gcs_set_debug_ack(ocr_svc_gcs_frame_type_e type);

static void dcache_invalidate_aligned_sync(unsigned long start, unsigned long size)
{
	LOG_DBG("Invalid S:%lx, size:%ld", start, size);
	unsigned long s = ROUND_DOWN(start, 32);
	unsigned long e = ROUND_UP(start + size, 32);

	LOG_DBG("Aligned S:%lx, E:%ld", s, e);

	sys_cache_data_invd_range((uint32_t *)s, (e - s));
}

static int parse_debug_image(msg_event_e event, uint8_t *image)
{
	/* check parameters */
	if((CP2AP_PSRAM_ADDRESS(image) == NULL) || (event >= e_event_max)){
		LOG_ERR("[addr]:%p, event:%d", CP2AP_PSRAM_ADDRESS(image), event);
		return -1;
	}
	LOG_DBG("[addr]:%p, event:%d", CP2AP_PSRAM_ADDRESS(image), event);

	/* raw, stitch, cutline */
	__unused debug_image_t *raw_img = NULL;
	__unused debug_image_t *stitch_img = NULL;
	__unused debug_image_t *cutline_img = NULL;
	uint32_t crc32 = 0;
    uint32_t img_cnt = 0;

	/* 1. parse and send raw image */
	if(event == e_event_raw){
		// raw image address
		debug_image_t *raw_img = (debug_image_t *)CP2AP_PSRAM_ADDRESS(image);
		
		dcache_invalidate_aligned_sync((uint32_t)raw_img, sizeof(debug_image_t));

		// print info
		LOG_INF("[RAW][data]:%p, [max_len]:%d, [real_len]:%d, [w]:%d, [h]:%d, [cnt]:%d, [crc]:%x, [crc_d]:%x", 
					CP2AP_PSRAM_ADDRESS(raw_img->data),
					raw_img->max_len,
					raw_img->real_len,
					raw_img->w,
					raw_img->h,
					raw_img->image_cnt,
					raw_img->crc,
					raw_img->data_crc);

		// check parameter
		if((CP2AP_PSRAM_ADDRESS(raw_img->data) == 0) || (raw_img->max_len == 0) || (raw_img->real_len == 0) 
			|| (raw_img->w == 0) || (raw_img->h == 0) || (raw_img->image_cnt == 0)){
			LOG_ERR("ASSERT [RAW][data]:%p, [max_len]:%d, [real_len]:%d, [w]:%d, [h]:%d, [cnt]:%d", 
						CP2AP_PSRAM_ADDRESS(raw_img->data),
						raw_img->max_len,
						raw_img->real_len,
						raw_img->w,
						raw_img->h,
						raw_img->image_cnt);
			return -1;
		}

		dcache_invalidate_aligned_sync((uint32_t)CP2AP_PSRAM_ADDRESS(raw_img->data), raw_img->real_len);

		crc32 = gcs_crc32_calc((const void *)CP2AP_PSRAM_ADDRESS(raw_img->data), raw_img->real_len, 0);
        if(raw_img->data_crc != crc32){
            LOG_ERR(" [CRC_D]: %x, != [crc32]: %x", raw_img->data_crc, crc32);
            return -1;
        }else{
            LOG_DBG("[CRC_D]: %x == [crc32]: %x", raw_img->data_crc, crc32);
        }

		// check cnt
        img_cnt = raw_img->real_len/(raw_img->w*raw_img->h);
        if(raw_img->image_cnt != img_cnt){
            LOG_ERR("[CNT]:%d != [LEN_CNT]:%d", raw_img->image_cnt, img_cnt);
            return -1;
        }else{
            LOG_DBG("[CNT]:%d == [LEN_CNT]:%d", raw_img->image_cnt, img_cnt);
        }
		
		return 0;
	}

	/* 2. parse and send stitch image */
	if(event == e_event_stitch){
		// stitch image address
		debug_image_t *stitch_img = (debug_image_t *)CP2AP_PSRAM_ADDRESS(image);

		dcache_invalidate_aligned_sync((uint32_t)stitch_img, sizeof(debug_image_t));

		// print info
		LOG_INF("[STITCH][data]:%p, [max_len]:%d, [real_len]:%d, [w]:%d, [h]:%d, [cnt]:%d, [crc]:%x, [crc_d]:%x", 
					CP2AP_PSRAM_ADDRESS(stitch_img->data),
					stitch_img->max_len,
					stitch_img->real_len,
					stitch_img->w,
					stitch_img->h,
					stitch_img->image_cnt,
					stitch_img->crc,
					stitch_img->data_crc);

		// check parameter
		if((CP2AP_PSRAM_ADDRESS(stitch_img->data) == 0) || (stitch_img->max_len == 0) || (stitch_img->real_len == 0) 
			|| (stitch_img->w == 0) || (stitch_img->h == 0) || (stitch_img->image_cnt == 0)){
			LOG_ERR("ASSERT [STITCH][data]:%p, [max_len]:%d, [real_len]:%d, [w]:%d, [h]:%d, [cnt]:%d", 
						CP2AP_PSRAM_ADDRESS(stitch_img->data),
						stitch_img->max_len,
						stitch_img->real_len,
						stitch_img->w,
						stitch_img->h,
						stitch_img->image_cnt);
			return -1;
		}

		dcache_invalidate_aligned_sync((uint32_t)CP2AP_PSRAM_ADDRESS(stitch_img->data), stitch_img->real_len);

		crc32 = gcs_crc32_calc(CP2AP_PSRAM_ADDRESS(stitch_img->data), stitch_img->real_len, 0);
        if(stitch_img->data_crc != crc32){
            LOG_ERR("[CRC_D]: %x != [crc32]: %x", stitch_img->data_crc, crc32);
            return -1;
        }else{
            LOG_DBG("[CRC_D]: %x == [crc32]: %x", stitch_img->data_crc, crc32);
        }

		// check cnt
        img_cnt = stitch_img->real_len/(stitch_img->w*stitch_img->h);
        if(stitch_img->image_cnt != img_cnt){
            LOG_ERR("[CNT]:%d != [LEN_CNT]:%d", stitch_img->image_cnt, img_cnt);
            return -1;
        }else{
            LOG_DBG("[CNT]:%d == [LEN_CNT]:%d", stitch_img->image_cnt, img_cnt);
        }
		
		return 0;
	}

	/* 3. parse and send cutline image */
	if(event == e_event_cutline){
		// cutline image address
		debug_image_t *cutline_img = (debug_image_t *)CP2AP_PSRAM_ADDRESS(image);

		dcache_invalidate_aligned_sync((uint32_t)cutline_img, sizeof(debug_image_t)); 

		// print info
		LOG_INF("[CUTLINE][data]:%p, [max_len]:%d, [real_len]:%d, [w]:%d, [h]:%d, [cnt]:%d, [crc]:%x, [crc_d]:%x", 
					CP2AP_PSRAM_ADDRESS(cutline_img->data),
					cutline_img->max_len,
					cutline_img->real_len,
					cutline_img->w,
					cutline_img->h,
					cutline_img->image_cnt,
					cutline_img->crc,
					cutline_img->data_crc);

		// check parameter
		if((CP2AP_PSRAM_ADDRESS(cutline_img->data) == NULL) || (cutline_img->max_len == 0) || (cutline_img->real_len == 0) 
			|| (cutline_img->w == 0) || (cutline_img->h == 0) || (cutline_img->image_cnt == 0)){
			LOG_ERR("ASSERT [CUTLINE][data]:%p, [max_len]:%d, [real_len]:%d, [w]:%d, [h]:%d, [cnt]:%d", 
						CP2AP_PSRAM_ADDRESS(cutline_img->data),
						cutline_img->max_len,
						cutline_img->real_len,
						cutline_img->w,
						cutline_img->h,
						cutline_img->image_cnt);
			return -1;
		}

		dcache_invalidate_aligned_sync((uint32_t)CP2AP_PSRAM_ADDRESS(cutline_img->data), cutline_img->real_len);

		crc32 = gcs_crc32_calc(CP2AP_PSRAM_ADDRESS(cutline_img->data), cutline_img->real_len, 0);
        if(cutline_img->data_crc != crc32){
            LOG_ERR("[CRC_D]: %x != [crc32]: %x", cutline_img->data_crc, crc32);
            return -1;
        }else{
            LOG_DBG("[CRC_D]: %x == [crc32]: %x", cutline_img->data_crc, crc32);
        }

		// check cnt	
        img_cnt = cutline_img->real_len/(cutline_img->w*cutline_img->h);
        if(cutline_img->image_cnt != img_cnt){
            LOG_ERR("[CNT]:%d != [LEN_CNT]:%d", cutline_img->image_cnt, img_cnt);
            return -1;
        }else{
            LOG_DBG("[CNT]:%d == [LEN_CNT]:%d", cutline_img->image_cnt, img_cnt);
        }

		return 0;
	}
	return 0;
}

static ocr_svc_gcs_frame_type_e convert_image_type(msg_event_e image_type)
{
    switch (image_type) {
    case e_event_raw:
        return OCR_SVC_FRAME_ORIGIN;
        break;
    case e_event_stitch:
        return OCR_SVC_FRAME_STITCHED;
        break;
    case e_event_cutline:
        return OCR_SVC_FRAME_CUTLINE;
        break;
    default:
        LOG_ERR("Invalid image type: %d", image_type);
        return -1;
    }
}

static void frame_stream_handler(ocr_svc_gcs_frame_type_e frame_type, uint32_t id, uint8_t* data, uint32_t len, uint16_t width, uint16_t height)
{
	/* Fixme: frame_id and height, width is invalid */
	ocr_svc_gcs_frame_t frame = {
		.frame_id = id,
		.data = data,
		.size = len,
		.height = height,
		.width = width,
	};
	find_and_dispatch_frame_cb(&frame, frame_type);
}

static void debug_thread(void *arg1, void *arg2, void *arg3)
{
    int ret = 0;
    debug_msgq_t msgq;
    debug_image_t *img = NULL;
    ocr_svc_gcs_frame_type_e frame_type = OCR_SVC_FRAME_ORIGIN;

    gcs_crc32_init(0);
	while (1) {
		if(debug_status == e_event_idle){
            ret = k_msgq_get(&debug_msgq, &msgq, K_FOREVER);
            if(ret != 0){
                LOG_ERR("k_msgq_get debug_msgq failed, ret[%d]", ret);
                continue;
            }

            if((msgq.event > e_event_idle) && (msgq.event < e_event_max)){
                debug_status = msgq.event;

                if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                    LOG_INF("[TEST_MODE]status[%d]", debug_status);
                }else if(OCR_SVR_GCS_WORK_MODE_DEBUG == ocr_service_gcs_get_work_mode()){
                    LOG_INF("[DEBUG_MODE]status[%d]", debug_status);
                }
            }
        }else if(debug_status == e_event_raw){
			// parse and check
			ret = parse_debug_image(e_event_raw, (uint8_t*)msgq.addr);
			if(ret != 0){
				LOG_ERR("[DEBUG] parse_raw_image failed: %d", ret);
				debug_status = e_event_idle;
				continue;
			}

            find_and_dispatch_status_cb(OCR_SVC_STA_DEBUG_TEST_STARTED);

            k_msleep(50);

            uint8_t *data = NULL;
            img = (debug_image_t *)CP2AP_PSRAM_ADDRESS(msgq.addr);
            frame_type = convert_image_type(e_event_raw);

            for(int i = 0; (i < img->image_cnt) && (debug_status == e_event_raw); i++){
                data = (uint8_t* )CP2AP_PSRAM_ADDRESS(img->data) + i * img->w * img->h;
                frame_stream_handler(frame_type, i, data, img->w * img->h, img->w, img->h);

                k_msleep(200);
                LOG_DBG("[DEBUG]raw[%d]", i);
            }

            if(debug_status == e_event_raw){
                ocr_service_gcs_set_debug_ack(e_event_raw);
                debug_status = e_event_idle;

                if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                    LOG_INF("[TEST_MODE] raw send done");
                }else if(OCR_SVR_GCS_WORK_MODE_DEBUG == ocr_service_gcs_get_work_mode()){
                    LOG_INF("[DEBUG_MODE] raw send done");
                }
            }

        }else if(debug_status == e_event_stitch){
            if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                // parse and check
                ret = parse_debug_image(e_event_stitch, (uint8_t*)msgq.addr);
                if(ret != 0){
                    LOG_ERR("[DEBUG] parse_stitch_image failed: %d", ret);
                    debug_status = e_event_idle;
                    continue;
                }

                img = (debug_image_t *)CP2AP_PSRAM_ADDRESS(msgq.addr);
                uint8_t *data = (uint8_t *)CP2AP_PSRAM_ADDRESS(img->data);
                frame_type = convert_image_type(e_event_stitch);

                frame_stream_handler(frame_type, 0, data, img->w * img->h, img->w, img->h);
            }

            if(debug_status == e_event_stitch){
                ocr_service_gcs_set_debug_ack(e_event_stitch);
                debug_status = e_event_idle;
                if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                    LOG_INF("[TEST_MODE] stitch send done");
                }
            }

        }else if(debug_status == e_event_cutline){
            if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                // parse and check
                ret = parse_debug_image(e_event_cutline, (uint8_t*)msgq.addr);
                if(ret != 0){
                    LOG_ERR("[DEBUG] parse_cutline_image failed: %d", ret);
                    debug_status = e_event_idle;
                    continue;
                }

                img = (debug_image_t *)CP2AP_PSRAM_ADDRESS(msgq.addr);
                uint8_t *data = (uint8_t *)CP2AP_PSRAM_ADDRESS(img->data);
                frame_type = convert_image_type(e_event_cutline);

                frame_stream_handler(frame_type, 0, data, img->w * img->h, img->w, img->h);
            }

            if(debug_status == e_event_cutline){
                ocr_service_gcs_set_debug_ack(e_event_cutline);
                debug_status = e_event_idle;
                if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                    LOG_INF("[TEST_MODE] cutline send done");
                }
            }

        }else if(debug_status == e_event_ocr){

        }else if(debug_status == e_event_scan){
			find_and_dispatch_status_cb(OCR_SVC_STA_DEBUG_TEST_FINISHED);

			k_msgq_purge(&debug_msgq);
			debug_status = e_event_idle;

            if(OCR_SVR_GCS_WORK_MODE_TEST == ocr_service_gcs_get_work_mode()){
                LOG_INF("[TEST_MODE] stopped");
            }else if(OCR_SVR_GCS_WORK_MODE_DEBUG == ocr_service_gcs_get_work_mode()){
                LOG_INF("[DEBUG_MODE] stopped");
            }
        }
	}
}

void debug_info_evt_handler(uint32_t event, void *event_data, uint32_t event_data_len, void *arg)
{
    LOG_DBG("debug info mode %d", ocr_service_gcs_get_work_mode());
    scanocr_gcl_debug_info_t *debug_info = (scanocr_gcl_debug_info_t *)event_data;
    if(debug_info->image_addr == NULL || debug_info->image_type > e_event_cutline){
        LOG_ERR("debug_info->image_addr[%p] or debug_info->image_type[%d] is invalid", 
                    debug_info->image_addr, 
                    debug_info->image_type);
        return;
    }

    int ret = 0;
    debug_msgq_t msg;
    msg.event = (msg_event_e)(debug_info->image_type);
    msg.addr = (debug_image_t *)(debug_info->image_addr);

    ret = k_msgq_put(&debug_msgq, &msg, K_NO_WAIT);
    if(ret != 0){
        LOG_ERR("k_msgq_put debug_msgq failed, ret[%d]", ret);
    }
}

void break_debug_trans_and_wait_done(void)
{
    ocr_svc_gcs_work_mode_e mode = ocr_service_gcs_get_work_mode();
    if(mode == OCR_SVR_GCS_WORK_MODE_DEBUG || mode == OCR_SVR_GCS_WORK_MODE_TEST){
        if(debug_status == e_event_idle){
            return;
        }else{
            debug_status = e_event_scan;
        }
        
        while(debug_status != e_event_idle){
            k_msleep(2);
        }
    }
}

K_THREAD_DEFINE(debug_thread_id, DEBUG_THREAD_STACK_SIZE, debug_thread, NULL, NULL, NULL, DEBUG_THREAD_PRIORITY, 0, 0);
