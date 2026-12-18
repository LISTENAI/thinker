#include <zephyr/zephyr.h>
#include "task_play.h"
// #include "event.h"
#include <ic_proxy.h>
#include "rpc_client.h"
#include "ic_stream.h"
#include "comm_service.h"
#include "audio_play.h"

#include <logging/log.h>
LOG_MODULE_REGISTER(task_play, LOG_LEVEL_INF);

typedef struct
{
	struct k_sem playcmd_sema; //应用同步等待
	struct k_sem ap2cp_sema;	// AP2CP cmd 同步等待
	int cmd_ret;
} playcmd_sync_t;

#define PLAY_CMD_QUEUE_SIZE (4)
// static QueueHandle_t play_cmdqueue = NULL;
char __aligned(4) play_cmdqueue_buffer[5 * sizeof(play_cmd_msg_t)];
static struct k_msgq play_cmdqueue;

#define PLAY_STREAMBUFF_MAX (8 * 1024)
static struct play_ring_buffer *play_ringbuff = NULL;
static int stream_trigger_lvl = SAMPLECOUNT_16k * BYTESPERSAMPLE; // 10ms音频数据长度
static int play_cache = 1;
static int playing_flag = 0;

// 声明 play_end_callback 函数指针
typedef void(*event_play_end_cb_t) (void);
static event_play_end_cb_t play_end_callback = NULL;

static char pframe_buff[SAMPLECOUNT_48k * BYTESPERSAMPLE];

static short pframe_buff_mix[SAMPLECOUNT_48k * BYTESPERSAMPLE] = {0}; //

static playcmd_sync_t playcmd_sync = {
	.cmd_ret = playmodule_ap2cp_cmd_exec_failed,
};

static PLAY_MODULE_RINGBUFF_STATUS_CALLBACK_F play_ringbuff_cb = NULL;

static ICStream ics_a2c_obj;
static ICStream *ics_a2c_inst = NULL;

void *play_get_ringbuff(void)
{
	if (play_ringbuff)
		return play_ringbuff;

	return NULL;
}

void play_ringbuff_status_cb_register(PLAY_MODULE_RINGBUFF_STATUS_CALLBACK_F cb_func)
{
	play_ringbuff_cb = cb_func;
}

play_status_e play_status(play_status_e new)
{
	static volatile play_status_e status = play_state_idle;
	play_status_e old = status;
	if (play_state_fetchinit < new &&new < play_state_count)
		status = new;
	return old;
}

void send_msg_to_play(play_cmd_msg_e msg_id, void *frame)
{
	// printk("send_msg_to_play msg_id=%d\n", msg_id);
	play_cmd_msg_t msg = {.msg = msg_id};
	// printk("send_msg_to_play cpy\n", msg_id);
	memcpy(msg.frame.data, frame, sizeof(msg.frame.data));
	// printk("send_msg_to_play cpy end\n", msg_id);
	// printk("k_msgq_put msg:%d\n", msg_id);
	k_msgq_put(&play_cmdqueue, (void *)&msg, K_FOREVER);
	// printk("send_msg_to_play end msg_id=%d end\n", msg_id);
}

void play_ap2cp_cmd_respone(void *rlt)
{
	// printk("play_ap2cp_cmd_respone\n");
	cp2ap_cmd_pack_e *cp2ap_pack_t = rlt;
	if (cp2ap_pack_t->audio_cmd_rslt.rslt)
	{
		LOG_ERR("the ap2cp cmd=%d exec failed!!!", cp2ap_pack_t->audio_cmd_rslt.ap2cp_cmd);
		playcmd_sync.cmd_ret = playmodule_ap2cp_cmd_exec_failed;
	}
	else
	{
		playcmd_sync.cmd_ret = playmodule_OK;
	}

	// printk("play_ap2cp_cmd_respone give ap2cp_sema\n");
	k_sem_give(&playcmd_sync.ap2cp_sema);
}

int play_cmd_exec_result(int wait_ms)
{
	// if (xSemaphoreTake(playcmd_sync.playcmd_sema, pdMS_TO_TICKS(100 + wait_ms)) == false)

	// printk("play_cmd_exec_result enter...\n");
	k_sem_reset(&playcmd_sync.playcmd_sema);

	if (k_sem_take(&playcmd_sync.playcmd_sema, K_MSEC(100 + wait_ms)) != 0)
	{
		LOG_ERR("play_cmd timeout failed!");
		return playmodule_play_cmd_timeout;
	}
	// printk("play_cmd_exec_result 1\n");
	if (playcmd_sync.cmd_ret)
	{
		LOG_ERR("play cmd was execed failed! playcmd_sync.cmd_ret:%d", playcmd_sync.cmd_ret);
		return playmodule_ap2cp_cmd_exec_failed;
	}
		// printk("play_cmd_exec_result end\n");
	return playmodule_OK;
}

static int play_module_init_exec(void)
{
	LOG_DBG("%s: enter...", __FUNCTION__);
	k_msgq_init(&play_cmdqueue, play_cmdqueue_buffer, sizeof(play_cmd_msg_t), 1);
	// play_cmdqueue = xQueueCreate(PLAY_CMD_QUEUE_SIZE, sizeof(play_cmd_msg_t));
	playcmd_sync.cmd_ret = -1;	
	int ret = k_sem_init(&playcmd_sync.playcmd_sema, 0, 1);
	// playcmd_sync.playcmd_sema = xSemaphoreCreateBinary();
	__ASSERT(ret == 0, "playcmd_sema create");
	ret = k_sem_init(&playcmd_sync.ap2cp_sema, 0, 1);
	// playcmd_sync.ap2cp_sema = xSemaphoreCreateBinary();
	__ASSERT(ret == 0, "ap2cp_sema create");
	play_ringbuff = play_ring_buffer_init(NULL, NULL, PLAY_STREAMBUFF_MAX);
	// __ASSERT(play_ringbuff, "play_ringbuff create");
	LOG_DBG("%s: exit...", __FUNCTION__);
	return playmodule_OK;
}

int play_module_deinit_exec(void)
{
	play_ring_buffer_free(play_ringbuff);
	play_ringbuff = NULL;
	return playmodule_OK;
}


static int play_module_config_exec(play_config_para_t *para)
{
	// printk("play_module_config_exec\n");
	k_sem_reset(&playcmd_sync.ap2cp_sema);
	ap2cp_play_config_cmd(para->freq, pcm_mono, pcm_16bits);
	// printk("ap2cp_play_config_cmd end\n");
	if (k_sem_take(&playcmd_sync.ap2cp_sema, K_MSEC(AP2CP_CMD_TIMEOUT)) != 0)
	{
		LOG_ERR("ap2cp config cmd timeout failed!");
		return playmodule_ap2cp_cmd_timeout;
	}

	// printk("take playcmd_sync.ap2cp_sema end\n");
	// play_status(play_state_configed); //去除play configed 状态
	stream_trigger_lvl = para->trigger_lvl;
	// printk("give playcmd_sync.ap2cp_sema start\n");
	k_sem_give(&playcmd_sync.playcmd_sema);
	// printk("play_module_config_exec end\n");
	return playmodule_OK;
}

static int play_module_start_exec(void)
{
	play_ring_buffer_reset(play_ringbuff);

	k_sem_reset(&playcmd_sync.ap2cp_sema);
	ap2cp_play_start_cmd();

	if (k_sem_take(&playcmd_sync.ap2cp_sema, K_MSEC(AP2CP_CMD_TIMEOUT)) != 0)
	{
		LOG_ERR("ap2cp start cmd timeout failed!");
		return playmodule_ap2cp_cmd_timeout;
	}

	play_status(play_state_running);

	k_sem_give(&playcmd_sync.playcmd_sema);
	play_cache = 1;
	return playmodule_OK;
}

static int play_module_stop_exec(void)
{
	k_sem_reset(&playcmd_sync.ap2cp_sema);
	ap2cp_play_stop_cmd();

	if (k_sem_take(&playcmd_sync.ap2cp_sema, K_MSEC(AP2CP_CMD_TIMEOUT)) != 0)
	{
		LOG_ERR("ap2cp stop cmd timeout failed!");
		return playmodule_ap2cp_cmd_timeout;
	}

	play_status(play_state_idle);
	k_sem_give(&playcmd_sync.playcmd_sema);
	return playmodule_OK;
}

static int play_module_suspend_exec(void)
{
	k_sem_reset(&playcmd_sync.ap2cp_sema);
	ap2cp_play_suspend_cmd();

	if (k_sem_take(&playcmd_sync.ap2cp_sema, K_MSEC(AP2CP_CMD_TIMEOUT)) != 0)
	{
		LOG_ERR("ap2cp suspend cmd timeout failed!");
		return playmodule_ap2cp_cmd_timeout;
	}

	play_status(play_state_suspend);

	k_sem_give(&playcmd_sync.playcmd_sema);

	return playmodule_OK;
}

static int play_module_resume_exec(void)
{
	k_sem_reset(&playcmd_sync.ap2cp_sema);
	ap2cp_play_resume_cmd();

	if (k_sem_take(&playcmd_sync.ap2cp_sema, K_MSEC(AP2CP_CMD_TIMEOUT)) != 0)
	{
		LOG_ERR("ap2cp resume cmd timeout failed!");
		return playmodule_ap2cp_cmd_timeout;
	}

	play_status(play_state_running);

	k_sem_give(&playcmd_sync.playcmd_sema);

	return playmodule_OK;
}

void play_stream_init(void)
{
	ics_a2c_inst = IC_Proxy_getRemoteICStream(&ics_a2c_obj, ap2cp_play_stream_id); // ep5 audio stream and hanle
	ICStream_Consumer_syncWithProducer(ics_a2c_inst);
}

void *Play_Producer_AcquireFrame(void)
{
	// printk("Play_Producer_AcquireFrame enter...\n");
    // printk("enteracquireFrame ics_a2c_inst: %x, share:%x, fifo:%x head:%x, tail:%x\r\n", ics_a2c_inst, ics_a2c_inst->share, &(ics_a2c_inst->share->fifo), ics_a2c_inst->share->fifo.head,(unsigned long) ics_a2c_inst->share->fifo.tail.l);
	ICStream_Producer_fetchRemote(ics_a2c_inst);		// 获取最新的共享状态
	bool full = ICStream_Producer_isFull(ics_a2c_inst); // 先检查是否有空帧
	ICStream_Producer_waitFrame(ics_a2c_inst);			// 等待空帧出现, 如果已经有, 则立即返回, 否则阻塞等待让出调度
	if (full)
		ICStream_Producer_fetchRemote(ics_a2c_inst); // 再获取最新的共享状态

	void *frame = NULL;
	// printk("Play_Producer_AcquireFrame ics_a2c_inst: %x\r\n", ics_a2c_inst);
    // printk("AcquireFrame ics_a2c_inst: %x, share:%x, fifo:%x head:%x, tail:%x\r\n", ics_a2c_inst, ics_a2c_inst->share, &(ics_a2c_inst->share->fifo), ics_a2c_inst->share->fifo.head,(unsigned long) ics_a2c_inst->share->fifo.tail.l);
	int ret = ICStream_Producer_acquireFrame(ics_a2c_inst, &frame); // 失败则返回出错码, 无关远程
	__ASSERT(IC_OK == ret, "ICStream_Producer_acquireFrame(%d)", ret);
	return frame;
}

void Play_Producer_ReleaseFrame(void *frame)
{
	extern void dcache_clean_range(unsigned long start, unsigned long end);
	dcache_clean_range((ulong_t)frame, (SAMPLECOUNT_48k * BYTESPERSAMPLE) + (ulong_t)frame);

	int ret = ICStream_Producer_releaseFrame(ics_a2c_inst, frame); // 失败则返回出错码, 无关远程
	__ASSERT(IC_OK == ret, "ICStream_Producer_releaseFrame(%d)", ret);
    // printk("ics_a2c_inst commit1: %x, share:%x, fifo:%x head:%x, tail:%x\r\n", ics_a2c_inst, ics_a2c_inst->share, &(ics_a2c_inst->share->fifo), ics_a2c_inst->share->fifo.head,(unsigned long) ics_a2c_inst->share->fifo.tail.l);	
	ret = ICStream_Producer_commitRemote(ics_a2c_inst); // 发布最新状态至共享, 通信机制出错码
    // printk("ics_a2c_inst commit2: %x, share:%x, fifo:%x head:%x, tail:%x\r\n", ics_a2c_inst, ics_a2c_inst->share, &(ics_a2c_inst->share->fifo), ics_a2c_inst->share->fifo.head,(unsigned long) ics_a2c_inst->share->fifo.tail.l);	
	__ASSERT(IC_OK == ret, "ICStream_Producer_commitRemote(%d)", ret);
}

static void play_module_running(int wait_ms)
{
	int audio_lenth = 0;
	int rlenth = 0;
	short *buff = NULL;
	audio_lenth = play_ring_buffer_len(play_ringbuff);
	if (audio_lenth == 0)
	{
		if (playing_flag == 1)
		{
			playing_flag = 0;
			if(play_end_callback != NULL)
			{
				play_end_callback();
			}
		}
	}else{
		playing_flag = 1;
	}
	
	if (play_cache)
	{
		if (audio_lenth > stream_trigger_lvl * 4)
		{
			play_cache = 0;
			play_ring_buffer_get(play_ringbuff, pframe_buff, stream_trigger_lvl);
			// printk("play_module_running ringBufferGet\r\n");
		}
		else
		{
			memset(pframe_buff, 0, sizeof(pframe_buff));
			// printk("play_module_running pframe_buff 0\r\n");
		}
	}
	else
	{
		rlenth = play_ring_buffer_get(play_ringbuff, pframe_buff, stream_trigger_lvl);
		if (rlenth < stream_trigger_lvl)
		{
			play_cache = 1;
			memset(pframe_buff + rlenth, 0, stream_trigger_lvl - rlenth);
		}
	}

	buff = (short *)pframe_buff;
	for (int i = 0; i < (stream_trigger_lvl >> 1); i++)
	{
		pframe_buff_mix[2 * i] = buff[i];
	}

	void *oframe = Play_Producer_AcquireFrame();
	memcpy(oframe, pframe_buff_mix, stream_trigger_lvl << 1);
	// printk("oframe = 0x%x, pframe_buff_mix = 0x%x, stream_trigger_lvl = %d\r\n", oframe, pframe_buff_mix, stream_trigger_lvl);
	Play_Producer_ReleaseFrame(oframe);
	// printk("play_module_running end\r\n");
}

void play_proc_task(void *p1, void *p2, void *p3)
{
	// LOG_INF("play_proc_task enter...");

	play_module_init_exec();

	while (true)
	{
		play_cmd_msg_t msg = {0};
		if (k_msgq_get(&play_cmdqueue, &msg, K_NO_WAIT) == 0)
		{
			switch (msg.msg)
			{
			case play_cmd_config:
				play_module_config_exec(&(msg.frame.para));
				break;
			case play_cmd_start:
				play_module_start_exec();
				break;
			case play_cmd_stop:
				play_module_stop_exec();
				break;
			case play_cmd_suspend:
				play_module_suspend_exec();
				break;
			case play_cmd_resume:
				play_module_resume_exec();
				break;
			default:
				break;
			}
		}

		switch (play_status(play_state_fetchinit))
		{
		case play_state_running:
			// LOG_INF("play_state_running");
			play_module_running(0);
			break;
		case play_state_idle:
		case play_state_suspend:
		default:
			k_msleep(10);
			break;
		}
	}
	LOG_DBG("%s: exit!", __FUNCTION__);
	LOG_DBG("play_proc_task exit...");
}

void set_play_end_callback(void *callback)
{
	// LOG_INF("set_play_end_callback");
	play_end_callback = callback;
}

bool is_play_end(void)
{
	int len = play_ring_buffer_len(play_ringbuff);
	if(len == 0){
		return true;
	}else{
		return false;
	}
}