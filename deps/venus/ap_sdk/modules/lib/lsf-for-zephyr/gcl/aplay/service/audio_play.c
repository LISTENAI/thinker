
#include <zephyr.h>
#include "audio_play.h"
// #include "event.h"
// #include "scan_service.h"
#include "play_ring_buffer.h"
#include <pcm_mixer.h>

#include <logging/log.h>
LOG_MODULE_REGISTER(audio_play, CONFIG_LOG_DEFAULT_LEVEL);

#define PLAY_MODULE_DEBUG (0)

static pcm_proc_t *pcm_proc = NULL;

static void play_module_ringbuff_status_get(int32_t avail_audio, uint32_t event)
{
	if (event & PLAY_MODULE_RINGBUFF_EMPTY)
	{
		LOG_INF(" the play module ringbuff is empty now!!");
	}
	if (event & PLAY_MODULE_RINGBUFF_UNDERLOW)
	{
		LOG_INF(" the availabe bytes in play module ringbuff is less than 2frames!");
	}
	if (event & PLAY_MODULE_AP2CP_FRAME_SEND_COMPLETE)
	{
		LOG_INF(" AP2CP frame send complete!");
	}
}

#define STACKSIZE	CONFIG_PLAY_PROC_STACK_SIZE
K_THREAD_STACK_DEFINE(play_proc_stack_area, STACKSIZE);
static struct k_thread play_proc_id;
k_tid_t play_proc_task_tid;
void create_play_proc_task(void)
{
	// LOG_INF("create_play_proc_task");
    // create play_proc_task
	play_proc_task_tid = k_thread_create(&play_proc_id, play_proc_stack_area, K_THREAD_STACK_SIZEOF(play_proc_stack_area),
					(k_thread_entry_t)play_proc_task, NULL,NULL,NULL,
					5, 0, K_NO_WAIT);
	k_thread_name_set(play_proc_task_tid,"play_proc_task");
	k_msleep(10);
}

void delete_play_proc_task(void)
{
	// LOG_INF("delete_play_proc_task");
	k_thread_abort(play_proc_task_tid);
	extern int play_module_deinit_exec(void);
	play_module_deinit_exec();
}

void play_init(void)
{
	create_play_proc_task();
	play_stream_init();
	// play_ringbuff = play_get_ringbuff();
	// __ASSERT(play_ringbuff, "GET play_ringbuff failed");
	pcm_proc = k_malloc(sizeof(pcm_proc_t));
	// __ASSERT(pcm_proc, "GET pcm_proc failed");
	memset(pcm_proc, 0, sizeof(pcm_proc_t)); 
	pcm_proc->local_buff = k_malloc(PCM_SEND_MAX_BYTES);
	pcm_proc->mix_buff = k_malloc(PCM_SEND_MAX_BYTES >> 1);
	pcm_proc->resample_buff = k_malloc(PCM_SEND_MAX_BYTES << 1);
	pcm_proc->resample_hdl = k_malloc(sizeof(ResampleContext));
	pcm_proc->volume_control_hdl = k_malloc(sizeof(VolumeContext));
	memcpy(pcm_proc->resample_hdl, &resample_context_templet, sizeof(ResampleContext));
	memcpy(pcm_proc->volume_control_hdl, &volume_control_templet, sizeof(VolumeContext));
	pcm_proc->bits = pcm_16bits;
	play_ringbuff_status_cb_register(play_module_ringbuff_status_get);
}

void play_uninit(void)
{
	delete_play_proc_task();
	k_free(pcm_proc->local_buff);
	k_free(pcm_proc->mix_buff);
	k_free(pcm_proc->resample_buff);
	k_free(pcm_proc->resample_hdl);
	k_free(pcm_proc->volume_control_hdl);
	k_free(pcm_proc);
}

static int get_pcm_samplerate_int(uint8_t freq)
{
	int val;
	switch (freq)
	{
	case samplerate_11025:
		val = 11025;
		break;
	case samplerate_16000:
		val = 16000;
		break;
	case samplerate_22050:
		val = 22050;
		break;
	case samplerate_24000:
		val = 24000;
		break;
	case samplerate_32000:
		val = 32000;
		break;
	case samplerate_44100:
		val = 44100;
		break;
	case samplerate_48000:
		val = 48000;
		break;
	default:
		return playmodule_wrong_para;
	}
	return val;
}

static int set_pcm_formate(pcm_samplerate_e samplrate, pcm_mode_e channels, pcm_bitwidth_e bitswidth)
{
	__unused int in_samplerate;
	__unused int out_samplerate;

	switch (samplrate)
	{
	case samplerate_11025:
		pcm_proc->out_samprate_e = samplerate_16000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_16k * BYTESPERSAMPLE;
		break;
	case samplerate_16000:
		pcm_proc->out_samprate_e = samplerate_16000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_16k * BYTESPERSAMPLE;
		break;
	case samplerate_22050:
		pcm_proc->out_samprate_e = samplerate_32000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_32k * BYTESPERSAMPLE;
		break;
	case samplerate_24000:
		pcm_proc->out_samprate_e = samplerate_32000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_32k * BYTESPERSAMPLE;
		break;
	case samplerate_32000:
		pcm_proc->out_samprate_e = samplerate_32000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_32k * BYTESPERSAMPLE;
		break;
	case samplerate_44100:
		pcm_proc->out_samprate_e = samplerate_48000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_48k * BYTESPERSAMPLE;
		break;
	case samplerate_48000:
		pcm_proc->out_samprate_e = samplerate_48000;
		pcm_proc->trigger_lvl = SAMPLECOUNT_48k * BYTESPERSAMPLE;
		break;
	default:
		return playmodule_wrong_para;
		break;
	}

	pcm_proc->in_samprate_e = samplrate;
	pcm_proc->channels = channels;
	pcm_proc->in_samprate_int = get_pcm_samplerate_int(pcm_proc->in_samprate_e);
	pcm_proc->out_samprate_int = get_pcm_samplerate_int(pcm_proc->out_samprate_e);

	pcm_proc->pcm_proc = 0;
	if (pcm_proc->out_samprate_e != pcm_proc->in_samprate_e)
	{
		pcm_proc->pcm_proc |= pcm_resample_only;
	}

	if (pcm_proc->channels == pcm_stereo)
	{
		pcm_proc->pcm_proc |= pcm_mix_only;
	}
	return playmodule_OK;
}

static void send_config_cmd_to_play(uint8_t freq, uint8_t channels, uint8_t bits16, int trigg_lvl)
{
	play_cmd_frame_t cmd_frame;
	cmd_frame.para.channels = channels;
	cmd_frame.para.bits = bits16;
	cmd_frame.para.freq = freq;
	cmd_frame.para.trigger_lvl = trigg_lvl;
	send_msg_to_play(play_cmd_config, (void *)&cmd_frame);
}

static void send_start_cmd_to_play(void)
{
	play_cmd_msg_t cmd_frame;
	send_msg_to_play(play_cmd_start, (void *)&cmd_frame);
}

static void send_stop_cmd_to_play(void)
{
	play_cmd_msg_t cmd_frame;
	send_msg_to_play(play_cmd_stop, (void *)&cmd_frame);
}

static void send_resume_cmd_to_play(void)
{
	play_cmd_msg_t cmd_frame;
	send_msg_to_play(play_cmd_resume, (void *)&cmd_frame);
}

static void send_suspend_cmd_to_play(void)
{
	play_cmd_msg_t cmd_frame;
	send_msg_to_play(play_cmd_suspend, (void *)&cmd_frame);
}

/*
 *play_module_config()
 *samplrate：采样率
 *channels:单声道 or 立体声
 *bitswidth:采样位深16位 or 32位
 *wait_ms:阻塞等待时间，单位ms，[0,100]
 */
int play_module_config(pcm_samplerate_e samplrate, pcm_mode_e channels, pcm_bitwidth_e bitswidth, int wait_ms)
{

	// printk("play_module_config: samplrate=%d, channels=%d, bitswidth=%d, wait_ms=%d\r\n", samplrate, channels, bitswidth, wait_ms);
	if (play_status(play_state_fetchinit) != play_state_idle)
	{
		LOG_ERR("the play module should in play_state_idle ");
		return playmodule_wrong_status;
	}

	if ((samplrate < samplerate_11025) || (samplrate > samplerate_48000))
	{
		LOG_ERR("the para samplrate[%d] was wrong!", samplrate);
		return playmodule_wrong_para;
	}

	if ((channels < pcm_mono) || (channels > pcm_stereo))
	{
		LOG_ERR("the para channels[%d] was wrong!", channels);
		return playmodule_wrong_para;
	}

	if (bitswidth != pcm_16bits)
	{
		LOG_ERR("the para bitswidth[%d] was wrong!", bitswidth);
		return playmodule_wrong_para;
	}

	set_pcm_formate(samplrate, channels, bitswidth);

#if PLAY_MODULE_DEBUG
	LOG_INF("in_freq =%d,channels=%d,out_freq=%d", pcm_proc->in_samprate_e, pcm_proc->channels, pcm_proc->out_samprate_e);
	LOG_INF("stream_trigger_lvl=%d,pcm_proc=%d", pcm_proc->trigger_lvl, pcm_proc->pcm_proc);
#endif

	send_config_cmd_to_play(pcm_proc->out_samprate_e, pcm_mono, bitswidth, pcm_proc->trigger_lvl);
	// printk("play_module_config: send_config_cmd_to_play end\r\n");
	return play_cmd_exec_result(wait_ms);
}

/*
 *wait_ms:阻塞等待时间，单位ms，[0,100]
 */
int play_module_start(int wait_ms)
{
	// LOG_INF("play_module_start");

	if (play_status(play_state_fetchinit) != play_state_idle)
	{
		LOG_ERR( "the play module should in play_state_idle ");
		return playmodule_wrong_status;
	}

	if (pcm_proc->pcm_proc & pcm_resample_only)
	{
		if (pcm_proc->resample_hdl->init(pcm_proc->resample_hdl, pcm_mono, pcm_proc->in_samprate_int, pcm_proc->out_samprate_int, 0)) //重采样只针对单声道pcm
		{
			LOG_ERR( "resample_inst init failed!! ");
			return playmodule_resample_init_failed;
		}
	}

	send_start_cmd_to_play();

	// LOG_INF("play_module_start end");
	return play_cmd_exec_result(wait_ms);
}

/*
 *wait_ms:阻塞等待时间，单位ms，[0,100]
 */
int play_module_stop(int wait_ms)
{
	int ret;
	if (play_status(play_state_fetchinit) == play_state_idle)
	{
		return playmodule_OK;
	}
	send_stop_cmd_to_play();
	ret = play_cmd_exec_result(wait_ms);
	if (pcm_proc->pcm_proc & pcm_resample_only)
	{
		pcm_proc->resample_hdl->uninit(pcm_proc->resample_hdl);
	}
	return ret;
}

/*
 *wait_ms:阻塞等待时间，单位ms，[0,100]
 */
int play_module_suspend(int wait_ms)
{
	if (play_status(play_state_fetchinit) != play_state_running)
	{
		LOG_ERR( "the play module should in play_state_running ");
		return playmodule_wrong_status;
	}
	send_suspend_cmd_to_play();
	return play_cmd_exec_result(wait_ms);
}

/*
 *wait_ms:阻塞等待时间，单位ms，[0,100]
 */
int play_module_resume(int wait_ms)
{
	if (play_status(play_state_fetchinit) != play_state_suspend)
	{
		LOG_ERR( "the play module should in play_state_suspend ");
		return playmodule_wrong_status;
	}
	send_resume_cmd_to_play();
	return play_cmd_exec_result(wait_ms);
}

static int pcm_mix_process(void *inbuff, void *outbuff, int size)
{
	pcm_mixer_stereo((int16_t *)inbuff, (int16_t *)outbuff, size / (sizeof(short)));
	return playmodule_OK;
}

/*
 *buff为混音，重采样前的pcm音频数据内存地址
 *size为pcm音频数据char型大小
 * *rp_out只是用来传出数据,表示重采样后的音频数据char型个数
 */

static int pcm_resample_process(void *inbuff, int size, void *outbuff, int *rp_out)
{

	// int out = sizoef(local_resample_buff);      //本地存放重采样后buff的大小
	int out = PCM_SEND_MAX_BYTES * 2;

	// LOGD("[pcm in]: %d", size);
	if (pcm_proc->resample_hdl->process2(pcm_proc->resample_hdl, (int16_t *)inbuff, size, (int16_t *)outbuff, &out))
	{
		LOG_ERR( " pcm_resample_process2 failed !");
		return playmodule_resample_failed;
	}
	*rp_out = out;
	return playmodule_OK;
}

/*
 *set_pcm_volume(),该接口外部模块直接调用，不涉及到play moduel线程
 *vol的范围是[0,100]
 */
void play_set_pcm_volume(int vol)
{
	if ((vol < 0) || (vol > 100))
	{
		LOG_ERR( "%s,the vol=%d should in [0--100]", __FUNCTION__, vol);
		return;
	}
	pcm_proc->volume_control_hdl->set_vol(pcm_proc->volume_control_hdl, vol - 80);
	// ap2cp_tts_set_vol(pcm_proc->volume_control_hdl->multiplier);
}

/*
 *buff为调节音量前的pcm音频数据内存地址，音量调节后的音频数据也会放在该内存地址
 *size为pcm音频数据char型个数
 */

static void pcm_volume_process(void *buff, int size)
{
	pcm_proc->volume_control_hdl->process(pcm_proc->volume_control_hdl, (int16_t *)buff, (size >> 1));
}

int send_pcmdata_to_play_noringbuff(void *buff, int32_t size)
{
	void *oframe = Play_Producer_AcquireFrame();
	memcpy(oframe, buff, size);
	Play_Producer_ReleaseFrame(oframe);
	return size;
}

//获取buf剩余大小是否满足
int is_pcmdata_buf_enough(int32_t size)
{
	int enough = 0;
	struct play_ring_buffer *play_ringbuff = NULL;

	play_ringbuff = play_get_ringbuff();
	if(!play_ringbuff){
		LOG_ERR( "%s,ringbuf null", __FUNCTION__);
		return -1;
	}

	int rbuf_space = play_ring_buffer_avail(play_ringbuff);

	switch (pcm_proc->pcm_proc)
	{
	case pcm_process_nothing:
		if (size <= rbuf_space)
		{
			enough = 1;
		}
		break;
	case pcm_mix_only:
		if (size <= rbuf_space << 1)
		{
			enough = 1;
		}
		break;
	case pcm_resample_only:
		if (size <= ((rbuf_space << 1) / 3))
		{
			enough = 1;
		}
		break;
	case pcm_mix_resample:
		if (size <= ((rbuf_space << 2) / 3))
		{
			enough = 1;
		}
		break;
	default:
		LOG_ERR( "NOT support %d type ", pcm_proc->pcm_proc);
		return 0;
		break;
	}
	return enough;
}
/*
 * buff为混音，重采样前的pcm音频数据内存地址
 * size为pcm音频数据char型个数
 * wait_ms，等待时长
 * ret: 负值为错误码；正值此次处理的数据大小
 */
int send_pcmdata_to_play(void *buff, int32_t size, int wait_ms)
{
	int32_t ret;
	int processed_size = 0;
	int resample_out = 0;
	int rbuf_space = 0;
	struct play_ring_buffer *play_ringbuff = NULL;

	play_ringbuff = play_get_ringbuff();
	if(!play_ringbuff){
		LOG_ERR( "%s,ringbuf null", __FUNCTION__);
		return -1;
	}

	if (play_status(play_state_fetchinit) == play_state_idle)
	{
		printk("[play] paly is stoped");
		return 0;
	}
	if (size > PCM_SEND_MAX_BYTES)
	{
		LOG_ERR( "the pcm size %d should less than PCM_SEND_MAX_BYTES", size);
		return playmodule_wrong_para;
	}
	rbuf_space = play_ring_buffer_avail(play_ringbuff);
	memcpy(pcm_proc->local_buff, buff, size); //如果pcm音频来自于flash，可以加速后续混音，重采样的处理

	switch (pcm_proc->pcm_proc)
	{
	case pcm_process_nothing:
		if (size > rbuf_space)
		{
			size = rbuf_space;
		}
		pcm_volume_process(pcm_proc->local_buff, size);
		ret = play_ring_buffer_put(play_ringbuff, pcm_proc->local_buff, size);
		if (ret != size)
		{
			LOG_ERR( "Recv %d bytes,but only %d bytes was writen! ", size, ret);
		}
		break;

	case pcm_mix_only:
		if (size & 0x3)
		{
			LOG_ERR( "the 2chans pcm size %d should be allign 4  line=%d", size, __LINE__);
			return playmodule_wrong_para;
		}
		if (size > rbuf_space << 1)
		{
			size = rbuf_space << 1;
			size &= ~0x3;
		}
		pcm_mix_process(pcm_proc->local_buff, pcm_proc->mix_buff, size);
		processed_size = size >> 1;
		pcm_volume_process(pcm_proc->mix_buff, processed_size);
		ret = play_ring_buffer_put(play_ringbuff, pcm_proc->mix_buff, processed_size);
		if (ret != processed_size)
		{
			LOG_ERR("Recv 2chanl %d bytes,but only %d bytes was writen! ", size, ret);
		}
		break;

	case pcm_resample_only:
		if (size > ((rbuf_space << 1) / 3))
		{
			size = (rbuf_space << 1) / 3;
		}
		if (pcm_resample_process(pcm_proc->local_buff, size, pcm_proc->resample_buff, &resample_out))
		{
			LOG_ERR( "pcm_resample_process failed! %d ", __LINE__);
			return playmodule_resample_failed;
		}
		pcm_volume_process(pcm_proc->resample_buff, resample_out);
		ret = play_ring_buffer_put(play_ringbuff, pcm_proc->resample_buff, resample_out);
		if (ret != resample_out)
		{
			LOG_ERR( "Recv 1chanl %d bytes,resample bytes %d,but only %d bytes was writen! ", size, resample_out, ret);
		}
		break;

	case pcm_mix_resample:
		if (size & 0x3)
		{
			LOG_ERR( "the 2chans pcm size %d should be allign 4, line = %d", size,__LINE__);
			return playmodule_wrong_para;
		}
		if (size > ((rbuf_space << 2) / 3))
		{
			size = (rbuf_space << 2) / 3;
			size &= ~0x3;
		}
		pcm_mix_process(pcm_proc->local_buff, pcm_proc->mix_buff, size);
		processed_size = size >> 1;
		if (pcm_resample_process(pcm_proc->mix_buff, processed_size, pcm_proc->resample_buff, &resample_out))
		{
			LOG_ERR( "pcm_resample_process failed! %d ", __LINE__);
			return playmodule_resample_failed;
		}
		pcm_volume_process(pcm_proc->resample_buff, resample_out);
		ret = play_ring_buffer_put(play_ringbuff, pcm_proc->resample_buff, resample_out);
		if (ret != resample_out)
		{
			LOG_ERR( "Recv 2chanl %d bytes,resample bytes %d,but only %d bytes was writen! ", size, resample_out, ret);
		}
		break;
	default:
		LOG_ERR( "NOT support %d type ", pcm_proc->pcm_proc);
		return playmodule_wrong_para;
		break;
	}
	return size;
}
