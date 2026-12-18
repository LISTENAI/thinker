#include <zephyr/device.h>
#include <zephyr/fs/fs.h>
#include <zephyr/logging/log.h>
#include <zephyr/zephyr.h>

#include "gcl_heap.h"
#include "aplay_gcl.h"
#include "audio_service_gcs.h"
#include "mad.h"

#include "focus_mgr.h"

LOG_MODULE_REGISTER(audio_service_gcs, CONFIG_LOG_DEFAULT_LEVEL);

#define AUDIO_SVC_CHECK(cond, ret_val)                                             \
({                                                                                 \
    if (!(cond)) {                                                                 \
        return (ret_val);                                                          \
    }                                                                              \
})

#define FLASH_BASE DT_REG_ADDR(DT_CHOSEN(zephyr_flash))
#define FLASH_SIZE DT_REG_SIZE(DT_CHOSEN(zephyr_flash))
#define SRAM_BASE DT_REG_ADDR(DT_CHOSEN(zephyr_sram))
#define SRAM_SIZE DT_REG_SIZE(DT_CHOSEN(zephyr_sram))
#define PSRAM_BASE DT_REG_ADDR(DT_NODELABEL(psram_ap))
#define PSRAM_SIZE DT_REG_SIZE(DT_NODELABEL(psram_ap))

#define AUDIO_SVC_MAX_CHANNEL_NUMS     2
#define MP3_MAX_PROCESS_SIZE	       4096
#define PCM_MAX_PROCESS_SIZE	       1280
/* mpeg1 audio layer 3 is 1152, and mpeg2 audio layer 3 is 576 */
#define MP3_MAX_FRAME_SAMPLE_NUMS      (1152)
static uint8_t audio_buf[MP3_MAX_FRAME_SAMPLE_NUMS * AUDIO_SVC_MAX_CHANNEL_NUMS];
static uint8_t mp3_decode_buffer[MP3_MAX_PROCESS_SIZE] __attribute__((aligned(32))) = {0};

static K_SEM_DEFINE(proc_finish_sem, 0, 1);
static K_SEM_DEFINE(canceled_sem, 0, 1);

typedef struct {
	struct k_work work;
	struct k_work cancel_started;
	struct k_work canceled;
	audio_svc_gcs_event_e event;
} audio_evt_work_t;

static struct k_work_q audio_svc_workq;
static audio_evt_work_t s_audio_evt_work;
struct k_work mp3_proc_work;
struct k_work pcm_proc_work;
static K_THREAD_STACK_DEFINE(audio_svc_workq_stack_area, CONFIG_AUDIO_SVC_WORKQ_STACK_SIZE);
static K_EVENT_DEFINE(audio_event_group);

#define AUDIO_ENABLE_STOP_BIT BIT(0)

static int s_focus_idx = -1;
static focus_mgr_event_listener_t m_focus_mgr_event_listener;

static bool is_canceling = false;
static bool is_need_wait_play_fin = false;

typedef struct {
	size_t size;
	size_t file_remind;
	size_t mp3_frame_remind;
	bool is_en_play;
	union {
		struct fs_file_t file;
		const void *addr;
	};
	audio_svc_file_addressing_t addressing;
	union {
		audio_svc_pcm_config_t pcm_config;
		audio_svc_play_config_t proc_config;
	};
} fs_file_handle_t;

typedef struct {
	sys_snode_t node;
	audio_svc_gcs_event_cb_t cb_fn;
	void *arg;
} audio_cb_list_item_t;

static bool is_playing = false;
static fs_file_handle_t s_file_handle;
static sys_slist_t s_cb_list;
static K_MUTEX_DEFINE(audio_svc_mutex);

static int audio_service_gcs_disable_focus_mgr(void);

static void *find_cb_from_list(audio_svc_gcs_event_cb_t cb_fn)
{
	sys_slist_t *list = &s_cb_list;
	audio_cb_list_item_t *item, *tmp;
	k_mutex_lock(&audio_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		if (item->cb_fn == cb_fn) {
			k_mutex_unlock(&audio_svc_mutex);
			return item;
		}
	}
	k_mutex_unlock(&audio_svc_mutex);
	return NULL;
}

static int add_cb_to_list(audio_svc_gcs_event_cb_t cb_fn, void *arg)
{
	if (find_cb_from_list(cb_fn) != NULL) {
		return -GCL_ERR_INVALID_ARG;
	}
	audio_cb_list_item_t *new_item =
		gcl_heap_caps_malloc(sizeof(audio_cb_list_item_t), GCL_HEAP_MALLOC_SRAM);
	if (!new_item) {
		return -GCL_ERR_NO_MEM;
	}
	new_item->cb_fn = cb_fn;
	new_item->arg = arg;
	k_mutex_lock(&audio_svc_mutex, K_FOREVER);
	sys_slist_prepend(&s_cb_list, &new_item->node);
	k_mutex_unlock(&audio_svc_mutex);
	return GCL_OK;
}

static void find_and_dispatch_event_cb(audio_svc_gcs_event_e event)
{
	sys_slist_t *list = &s_cb_list;
	audio_cb_list_item_t *item, *tmp;
	k_mutex_lock(&audio_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		item->cb_fn(event, item->arg);
	}
	k_mutex_unlock(&audio_svc_mutex);
}

static int remove_cb_from_list(audio_svc_gcs_event_cb_t cb_fn)
{
	audio_cb_list_item_t *rm_item = NULL;
	k_mutex_lock(&audio_svc_mutex, K_FOREVER);
	rm_item = find_cb_from_list(cb_fn);
	if (rm_item == NULL) {
		k_mutex_unlock(&audio_svc_mutex);
		return -GCL_ERR_NOT_FOUND;
	}
	sys_slist_t *list = &s_cb_list;
	sys_slist_find_and_remove(list, &rm_item->node);
	k_mutex_unlock(&audio_svc_mutex);
	gcl_heap_free(rm_item);
	return GCL_OK;
}

static void clean_all_cb(void)
{
	sys_slist_t *list = &s_cb_list;
	audio_cb_list_item_t *item, *tmp;

	k_mutex_lock(&audio_svc_mutex, K_FOREVER);
	SYS_SLIST_FOR_EACH_CONTAINER_SAFE (list, item, tmp, node) {
		sys_slist_find_and_remove(list, &item->node);
		gcl_heap_free(item);
	}
	k_mutex_unlock(&audio_svc_mutex);
}

static void file_handle_setup(audio_svc_file_t *file, const void *config)
{
	int ret = 0;
    is_playing = true;
	s_file_handle.mp3_frame_remind = 0;
	s_file_handle.addressing = file->addressing;
	if (file->addressing == AUDIO_SVC_FILE_FS_PATH) {
		struct fs_dirent entry;
		ret = fs_stat(file->file_path, &entry);
		__ASSERT(ret == 0, "fs_stat failed, %d", ret);
		s_file_handle.file_remind = entry.size;
		s_file_handle.size = entry.size;
	} else {
		s_file_handle.file_remind = file->mem.file_size;
		s_file_handle.size = file->mem.file_size;
		s_file_handle.addr = file->mem.start_addr;
	}
	if (file->format == AUDIO_SVC_FILE_PCM) {
		s_file_handle.is_en_play = true;
		memcpy(&s_file_handle.pcm_config, config, sizeof(audio_svc_pcm_config_t));
	} else {
		const audio_svc_play_config_t *play_config = config;
		s_file_handle.is_en_play = play_config->is_en_play;
		memcpy(&s_file_handle.proc_config, play_config, sizeof(audio_svc_play_config_t));
	}
	k_sem_reset(&proc_finish_sem);
}

static void file_handle_clean(void)
{
	s_file_handle.mp3_frame_remind = 0;
	s_file_handle.file_remind = 0;
	if (s_file_handle.addressing == AUDIO_SVC_FILE_FS_PATH) {
		fs_close(&s_file_handle.file);
	}
	if (!is_need_wait_play_fin) {
		if (s_focus_idx >= 0) {
			focus_mgr_release(s_focus_idx);
		}
		is_playing = false;
	}
}

static void audio_start_work_handler(void)
{
	find_and_dispatch_event_cb(AUDIO_SVC_EVT_STARTED);
}

static void audio_finish_work_handler(struct k_work *item)
{

	while (aplay_gcl_get_state() != APLAY_GCL_START) {
		k_msleep(10);
	}
	aplay_gcl_stop();
	if (is_canceling) {
		if (s_focus_idx >= 0) {
			focus_mgr_release(s_focus_idx);
		}
	}

	is_playing = false;
	is_need_wait_play_fin = false;
	if (!is_canceling) {
		find_and_dispatch_event_cb(AUDIO_SVC_EVT_FINISHED);
	}
}

static void audio_cancel_start_work_handler(struct k_work *item)
{
	find_and_dispatch_event_cb(AUDIO_SVC_EVT_CANCEL_STARTED);
}

static void audio_cancel_done_work_handler(struct k_work *item)
{
	find_and_dispatch_event_cb(AUDIO_SVC_EVT_CANCELED);
	k_sem_give(&canceled_sem);
}

static void audio_event_work_handler(struct k_work *item)
{
	audio_evt_work_t *audio_work = CONTAINER_OF(item, audio_evt_work_t, work);
	if (audio_work->event == AUDIO_SVC_EVT_STARTED) {
		// audio_start_work_handler();
	} else if (audio_work->event == AUDIO_SVC_EVT_FINISHED) {
		audio_finish_work_handler(item);
	} else {
		__ASSERT(0, "unexpected event trigger");
	}
}

static void audio_event_dispatch(audio_svc_gcs_event_e event)
{
	if (event == AUDIO_SVC_EVT_CANCEL_STARTED) {
		k_work_submit_to_queue(&audio_svc_workq, &s_audio_evt_work.cancel_started);
	} else if (event == AUDIO_SVC_EVT_CANCELED) {
		k_work_submit_to_queue(&audio_svc_workq, &s_audio_evt_work.canceled);
		k_sem_take(&canceled_sem, K_FOREVER);
	} else {
		s_audio_evt_work.event = event;
		k_work_submit_to_queue(&audio_svc_workq, &s_audio_evt_work.work);
	}
}

static void audio_play_event_handler(aplay_gcl_play_state_e state, void *event_data,
				     uint32_t event_data_len, void *arg)
{
	if (state & APLAY_GCL_START) {
		audio_event_dispatch(AUDIO_SVC_EVT_STARTED);
	} else if (state & APLAY_GCL_DONE) {
		audio_event_dispatch(AUDIO_SVC_EVT_FINISHED);
	}
}

static inline int get_gcl_sample_rate(audio_svc_pcm_sample_rate_t sample_rate)
{
	int gcl_sample_rate = 0;
	switch (sample_rate) {
	case AUDIO_SVC_PCM_SAMPLE_RATE_16000:
		gcl_sample_rate = 16000;
		break;
	default:
		break;
	}
	return gcl_sample_rate;
}

static inline int get_gcl_bit_width(audio_svc_pcm_bit_width_t bits)
{
	if (bits == AUDIO_SVC_PCM_BITS_16) {
		return 16;
	} else {
		return 32;
	}
}

static int setup_pcm_play(void)
{
	int ret = 0;
	aplay_gcl_fmt_t fmt;
	fmt.rate = 16000;
	fmt.channels = 1;
	fmt.bits = 16;
	ret = aplay_gcl_set_fmt(&fmt);
	if (ret != 0) {
		return ret;
	}
	ret = aplay_gcl_start();
	return ret;
}

static inline int mad_scale_proc(mad_fixed_t samp)
{
	samp += (1L << (MAD_F_FRACBITS - 16));
	if (samp >= MAD_F_ONE)
		samp = MAD_F_ONE - 1;
	else if (samp < -MAD_F_ONE)
		samp = -MAD_F_ONE;
	samp >>= (MAD_F_FRACBITS - 15);

	return samp;
}

static enum mad_flow mad_error(void *data, struct mad_stream *stream, struct mad_frame *frame)
{
	if (0x0101 != stream->error) {
		return MAD_FLOW_STOP;
	}
	return MAD_FLOW_CONTINUE;
}

static enum mad_flow mad_input(void *data, struct mad_stream *stream)
{
	fs_file_handle_t *fs_file_handle = data;

	int ret = k_event_wait(&audio_event_group, AUDIO_ENABLE_STOP_BIT, false, K_NO_WAIT);
	if (!(ret & AUDIO_ENABLE_STOP_BIT)) {
		return MAD_FLOW_STOP;
	}
	if (stream->next_frame != NULL) {
		fs_file_handle->mp3_frame_remind = stream->bufend - stream->next_frame;
		if (mp3_decode_buffer == stream->next_frame) {
			if (!fs_file_handle->proc_config.is_en_play) {
				audio_event_dispatch(AUDIO_SVC_EVT_FINISHED);
			}
			return MAD_FLOW_STOP;
		}
		if (mp3_decode_buffer + fs_file_handle->mp3_frame_remind > stream->next_frame) {
			LOG_WRN("MP3 file corrupted, mp3_decode_buffer:%p  stream->next_frame:%p  len:%d",
					mp3_decode_buffer, stream->next_frame, fs_file_handle->mp3_frame_remind);
			for (int i = 0; i < fs_file_handle->mp3_frame_remind; i++) {
				mp3_decode_buffer[i] = stream->next_frame[i];
			}
		} else {
			memcpy(mp3_decode_buffer, stream->next_frame, fs_file_handle->mp3_frame_remind);
		}
	}

	if (fs_file_handle->file_remind > 0) {
		int max_read = MP3_MAX_PROCESS_SIZE - fs_file_handle->mp3_frame_remind;
		int to_read = fs_file_handle->file_remind > max_read
				      ? max_read
				      : fs_file_handle->file_remind;
		int read_size;
		if (fs_file_handle->addressing == AUDIO_SVC_FILE_FS_PATH) {
			read_size = fs_read(&fs_file_handle->file,
					    &mp3_decode_buffer[fs_file_handle->mp3_frame_remind],
					    to_read);
		} else {
			const uint8_t *read_addr = fs_file_handle->addr;
			read_size = to_read;
			memcpy(&mp3_decode_buffer[fs_file_handle->mp3_frame_remind],
			       &read_addr[fs_file_handle->size - fs_file_handle->file_remind],
			       read_size);
		}
		__ASSERT(read_size == to_read, "read err, %d %d", read_size, to_read);
		fs_file_handle->file_remind -= read_size;
		mad_stream_buffer(stream, mp3_decode_buffer,
				  read_size + fs_file_handle->mp3_frame_remind);
		return MAD_FLOW_CONTINUE;
	}
	if (fs_file_handle->file_remind == 0) {
		if (!fs_file_handle->proc_config.is_en_play) {
			audio_event_dispatch(AUDIO_SVC_EVT_FINISHED);
		}
	}
	return MAD_FLOW_STOP;
}

static enum mad_flow mad_output(void *data, struct mad_header const *hdr, struct mad_pcm *pcm)
{
	int ret = k_event_wait(&audio_event_group, AUDIO_ENABLE_STOP_BIT, false, K_NO_WAIT);
	if (!(ret & AUDIO_ENABLE_STOP_BIT)) {
		return MAD_FLOW_STOP;
	}
	fs_file_handle_t *fs_file_handle = data;
	int channels = 0;
	if (hdr->mode == MAD_MODE_SINGLE_CHANNEL) {
		channels = 1;
	} else if ((hdr->mode) == MAD_MODE_DUAL_CHANNEL || (hdr->mode == MAD_MODE_STEREO)) {
		channels = 2;
	} else {
		LOG_WRN("unsupported frame format");
		channels = 1;
	}

	/* Format pcm data */
	for (uint32_t pos = 0; pos < pcm->length; pos++) {
		int left = mad_scale_proc(pcm->samples[0][pos]);
		audio_buf[2 * pos] = left & 0xff;
		audio_buf[2 * pos + 1] = ((left >> 8) & 0xff);
		if (channels == 2) {
			int right = mad_scale_proc(pcm->samples[1][pos]);
			audio_buf[2 * pos + 2] = right & 0xff;
			audio_buf[2 * pos + 3] = ((right >> 8) & 0xff);
		}
	}

	if (fs_file_handle->proc_config.is_en_play) {
		is_need_wait_play_fin = true;
		aplay_gcl_write(audio_buf, pcm->length * 2);
	}
	if (fs_file_handle->proc_config.pcm_callback) {
		audio_svc_pcm_capture_cb_t pcm_capture_cb =
			fs_file_handle->proc_config.pcm_callback;
		void *user_arg = fs_file_handle->proc_config.pcm_callback_arg;
		audio_svc_pcm_t pcm_stream = {
			.bits = hdr->bitrate,
			.sample_rate = hdr->samplerate,
			.size = pcm->length * (hdr->bitrate / 8),
			.channels = channels,
			.data = audio_buf,
		};
		pcm_capture_cb(&pcm_stream, user_arg);
	}
	return MAD_FLOW_CONTINUE;
}

static void mp3_proc_work_handler(struct k_work *item)
{
	audio_start_work_handler();
	struct mad_decoder mad = {0};
	mad_decoder_init(&mad, &s_file_handle, mad_input, NULL, NULL, mad_output, mad_error, NULL);
	mad_decoder_run(&mad, MAD_DECODER_MODE_SYNC);
	mad_decoder_finish(&mad);
	file_handle_clean();
	aplay_gcl_play_state_e aplay_state = aplay_gcl_get_state();
	if (aplay_state == APLAY_GCL_START) {
		aplay_gcl_stop();
	}
	k_sem_give(&proc_finish_sem);
}

static int mp3_process(audio_svc_file_t *file, const audio_svc_play_config_t *config)
{
	int ret = 0;
	/* Fixme: this ret value is invalid */
	ret = setup_pcm_play();
	if (ret != 0) {
		return ret;
	}
	file_handle_setup(file, config);
	if (file->addressing == AUDIO_SVC_FILE_FS_PATH) {
		ret = fs_open(&s_file_handle.file, file->file_path, FS_O_READ);
		if (ret < 0) {
			LOG_ERR("open file %s failed!\n", file->file_path);
			return -GCL_ERR_NOT_FOUND;
		}
	}
	k_work_submit_to_queue(&audio_svc_workq, &mp3_proc_work);
	return GCL_OK;
}

static void pcm_proc_work_handler(struct k_work *item)
{
	audio_start_work_handler();
	int ret;
	fs_file_handle_t *file_handle = &s_file_handle;
	do {
		ret = k_event_wait(&audio_event_group, AUDIO_ENABLE_STOP_BIT, false, K_NO_WAIT);
		if (!(ret & AUDIO_ENABLE_STOP_BIT)) {
			goto __exit;
		}
		int read_size;
		int to_read = file_handle->file_remind > PCM_MAX_PROCESS_SIZE ?
						PCM_MAX_PROCESS_SIZE : file_handle->file_remind;
		if (file_handle->addressing == AUDIO_SVC_FILE_FS_PATH) {
			read_size = fs_read(&file_handle->file, audio_buf, to_read);
		} else {
			const uint8_t *read_addr = file_handle->addr;
			read_size = to_read;
			memcpy(audio_buf, &read_addr[file_handle->size - file_handle->file_remind], to_read);
		}
		is_need_wait_play_fin = true;
		ret = aplay_gcl_write((char *)audio_buf, read_size);
		__ASSERT(ret >= 0, "gcl write failed, ret: %d", ret);
		if (ret < 0) {
			aplay_gcl_stop();
			return;
		}
		file_handle->file_remind -= read_size;
	} while(file_handle->file_remind > 0);
__exit:
	file_handle_clean();
	k_sem_give(&proc_finish_sem);
}

static int pcm_process(audio_svc_file_t *file, const audio_svc_pcm_config_t *config)
{
	int ret = 0;
	/* Fixme: use real pcm parameters */
	ret = setup_pcm_play();
	if (ret != 0) {
		return ret;
	}
	file_handle_setup(file, config);
	if (file->addressing == AUDIO_SVC_FILE_FS_PATH) {
		ret = fs_open(&s_file_handle.file, file->file_path, FS_O_READ);
		if (ret < 0) {
			LOG_ERR("open file %s failed!\n", file->file_path);
			return -GCL_ERR_NOT_FOUND;
		}
	}
	k_work_submit_to_queue(&audio_svc_workq, &pcm_proc_work);
	return GCL_OK;
}

int audio_service_gcs_init(audio_svc_init_config_t *config)
{
    int ret = 0;
    ret = aplay_gcl_init();
    if (ret != 0) {
        return ret;
    }
    uint32_t events = APLAY_GCL_START | APLAY_GCL_DONE;
    ret = aplay_gcl_add_callback(events, audio_play_event_handler, NULL);
    if (ret != 0) {
        aplay_gcl_deinit();
        return ret;
    }
	sys_slist_init(&s_cb_list);
    return 0;
}

void audio_service_gcs_deinit(void)
{
	audio_service_gcs_disable_focus_mgr();
	clean_all_cb();
    aplay_gcl_deinit();
}

int audio_service_gcs_play_pcm_start(audio_svc_file_t *file, const audio_svc_pcm_config_t *config)
{
    AUDIO_SVC_CHECK(file != NULL, -GCL_ERR_INVALID_ARG);
	AUDIO_SVC_CHECK(file->format == AUDIO_SVC_FILE_PCM, -GCL_ERR_INVALID_ARG);
    AUDIO_SVC_CHECK(config != NULL, -GCL_ERR_INVALID_ARG);
    AUDIO_SVC_CHECK(config->sample_rate == AUDIO_SVC_PCM_SAMPLE_RATE_16000,
                     -GCL_ERR_INVALID_ARG);
    AUDIO_SVC_CHECK(config->bits == AUDIO_SVC_PCM_BITS_16, -GCL_ERR_INVALID_ARG);
    AUDIO_SVC_CHECK(config->channels == 1, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	if (file->addressing == AUDIO_SVC_FILE_FS_PATH) {
		struct fs_dirent entry;
		ret = fs_stat(file->file_path, &entry);
		AUDIO_SVC_CHECK(ret == 0, -GCL_ERR_NOT_FOUND);
		if (entry.size < PCM_MAX_PROCESS_SIZE) {
			LOG_ERR("PCM file size must be large than %d bytes", PCM_MAX_PROCESS_SIZE);
			return -GCL_ERR_NOT_SUPPORTED;
		}
	} else {
		AUDIO_SVC_CHECK((file->mem.start_addr >= (void *)FLASH_BASE &&
						file->mem.start_addr < (void *)(FLASH_BASE + FLASH_SIZE)) ||
						(file->mem.start_addr >= (void *)SRAM_BASE &&
						file->mem.start_addr < (void *)(SRAM_BASE + SRAM_SIZE)) ||
						(file->mem.start_addr >= (void *)PSRAM_BASE &&
						file->mem.start_addr < (void *)(PSRAM_BASE + PSRAM_SIZE)) ||
						(file->mem.start_addr >= (void *)PSRAM_BASE &&
						file->mem.start_addr < (void *)(PSRAM_BASE + PSRAM_SIZE)),
						-GCL_ERR_NOT_FOUND);
		if (file->mem.file_size < PCM_MAX_PROCESS_SIZE) {
			LOG_ERR("PCM file size must be large than %d bytes", PCM_MAX_PROCESS_SIZE);
			return -GCL_ERR_NOT_SUPPORTED;
		}
	}
	if (s_focus_idx >= 0) {
		ret = focus_mgr_acquire(s_focus_idx);
		if (ret != 0) {
			LOG_ERR("Get focus failed");
			return -GCL_ERR_INVALID_STATE;
		}
	} else {
		AUDIO_SVC_CHECK(is_playing == false, -GCL_ERR_INVALID_STATE);
	}

	k_event_set(&audio_event_group, AUDIO_ENABLE_STOP_BIT);
	ret = pcm_process(file, config);
	if (ret != GCL_OK) {
		return ret;
	}

    return GCL_OK;
}

int audio_service_gcs_play_start(audio_svc_file_t *file, const audio_svc_play_config_t *config)
{
	AUDIO_SVC_CHECK(file != NULL, -GCL_ERR_INVALID_ARG);
	AUDIO_SVC_CHECK(file->format == AUDIO_SVC_FILE_MP3, -GCL_ERR_INVALID_ARG);
	AUDIO_SVC_CHECK(config != NULL, -GCL_ERR_INVALID_ARG);

	int ret = 0;
	if (file->addressing == AUDIO_SVC_FILE_FS_PATH) {
		struct fs_dirent entry;
		ret = fs_stat(file->file_path, &entry);
		AUDIO_SVC_CHECK(ret == 0, -GCL_ERR_NOT_FOUND);
		if (entry.size < 200) { //MP3 compression ratio often is 1:10
			LOG_ERR("MP3 file size must be large than %d bytes", 200);
			return -GCL_ERR_NOT_SUPPORTED;
		}
	} else {
		AUDIO_SVC_CHECK((file->mem.start_addr >= (void *)FLASH_BASE &&
						file->mem.start_addr < (void *)(FLASH_BASE + FLASH_SIZE)) ||
						(file->mem.start_addr >= (void *)SRAM_BASE &&
						file->mem.start_addr < (void *)(SRAM_BASE + SRAM_SIZE)) ||
						(file->mem.start_addr >= (void *)PSRAM_BASE &&
						file->mem.start_addr < (void *)(PSRAM_BASE + PSRAM_SIZE)) ||
						(file->mem.start_addr >= (void *)PSRAM_BASE &&
						file->mem.start_addr < (void *)(PSRAM_BASE + PSRAM_SIZE)),
						-GCL_ERR_NOT_FOUND);
		if (file->mem.file_size < 200) {
			LOG_ERR("MP3 file size must be large than %d bytes", 200);
			return -GCL_ERR_NOT_SUPPORTED;
		}
	}
	if (s_focus_idx >= 0) {
		ret = focus_mgr_acquire(s_focus_idx);
		if (ret != 0) {
			LOG_ERR("Get focus failed %d", s_focus_idx);
			return -GCL_ERR_INVALID_STATE;
		}
	} else {
		AUDIO_SVC_CHECK(is_playing == false, -GCL_ERR_INVALID_STATE);
	}

	k_event_set(&audio_event_group, AUDIO_ENABLE_STOP_BIT);
	if (file->format == AUDIO_SVC_FILE_MP3) {
		ret = mp3_process(file, config);
		if (ret != GCL_OK) {
			return ret;
		}
	}
	return GCL_OK;
}

int audio_service_gcs_set_play_volume(int volume)
{
    return aplay_gcl_set_pcm_volume(volume);
}

int audio_service_gcs_play_cancel(void)
{
    AUDIO_SVC_CHECK(is_playing == true, -GCL_ERR_INVALID_STATE);
	int ret = 0;
	is_canceling = true;
	audio_event_dispatch(AUDIO_SVC_EVT_CANCEL_STARTED);
	k_event_set(&audio_event_group, 0);
	k_sem_take(&proc_finish_sem, K_FOREVER);
	/* Fixme: ret processing */
	ret = aplay_gcl_stop();
	is_playing = false;
	is_need_wait_play_fin = false;
	audio_event_dispatch(AUDIO_SVC_EVT_CANCELED);
	is_canceling = false;
	return ret;
}

static void focus_mgr_event_cb(focus_mgr_event_e event, uint8_t index, void *arg)
{
	if (event == FOCUS_MGR_EVENT_LOSE_FOCUS && index == s_focus_idx) {
		audio_service_gcs_play_cancel();
	}
}

int audio_service_gcs_enable_focus_mgr(uint8_t index)
{
	s_focus_idx = index;
	m_focus_mgr_event_listener.item_index = s_focus_idx;
	m_focus_mgr_event_listener.events = FOCUS_MGR_EVENT_LOSE_FOCUS;
	m_focus_mgr_event_listener.callback = focus_mgr_event_cb;

	focus_mgr_add_event_listener(&m_focus_mgr_event_listener);
	return 0;
}

static int audio_service_gcs_disable_focus_mgr(void)
{
	s_focus_idx = -1;
	focus_mgr_remove_event_listener(&m_focus_mgr_event_listener);
	return 0;
}

int audio_service_gcs_add_event_callback(audio_svc_gcs_event_cb_t callback, void *arg)
{
	AUDIO_SVC_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return add_cb_to_list(callback, arg);
}

int audio_service_gcs_remove_event_callback(audio_svc_gcs_event_cb_t callback)
{
	AUDIO_SVC_CHECK(callback != NULL, -GCL_ERR_INVALID_ARG);
	return remove_cb_from_list(callback);
}

static int audio_svc_works_init(void)
{
	k_work_queue_init(&audio_svc_workq);
	k_work_queue_start(&audio_svc_workq, audio_svc_workq_stack_area,
			   K_THREAD_STACK_SIZEOF(audio_svc_workq_stack_area), 5, NULL);
	k_thread_name_set(&audio_svc_workq.thread, "audio_svc_workq");
	k_work_init(&s_audio_evt_work.work, audio_event_work_handler);
	k_work_init(&s_audio_evt_work.cancel_started, audio_cancel_start_work_handler);
	k_work_init(&s_audio_evt_work.canceled, audio_cancel_done_work_handler);
	k_work_init(&pcm_proc_work, pcm_proc_work_handler);
	k_work_init(&mp3_proc_work, mp3_proc_work_handler);
	return 0;
}

SYS_INIT(audio_svc_works_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);
