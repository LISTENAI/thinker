#include "task_algo.h"
#include "spk.h"
#include "algo_lib.h"
#include "ai.h"
#include "crc32.h"
#include "appinc.h"
#include "comm_service.h"
#include "mic.h"
#include "task_stream.h"

#define ALGO_CAE_ENABLE		(1)
#define ALGO_IVW_ENABLE		(1)

#define PSRAM_POOL_SIZE		(2360 * 1024)
#define PSRAM_CAE_MLP_SIZE	(1250 * 1024)
#define PSRAM_ESR_MLP_SIZE	(1870 * 1024)
#define FCC_SHARED_ADDR 	(0x5FE00000)	// dram, total 768kb, shared with arm@0x28000000
#define FCC_SHARED_SIZE 	(640 * 1024)
#define ALGO_CMD_QUEUE_SIZE	(10)
#define ALGO_TIMEOUT_FRMS	(18 * 1000 / 16)// x * 16ms
#define ALGO_EXIT_KEYID		(0xffff)

XOS_MSGQ_ALLOC(algo_cmd_queue, ALGO_CMD_QUEUE_SIZE, sizeof(algo_cmd_msg_t));
static ALIGN(32) char psram_pool[PSRAM_POOL_SIZE];
static ALIGN(32) char psram_cae_mlp[PSRAM_CAE_MLP_SIZE];
static ALIGN(32) char psram_esr_mlp[PSRAM_ESR_MLP_SIZE];
static ALIGN(4) cae_mic_ref_t cae_in[ALGO_CAE_BLK_SAMPS];
static ALIGN(4) out_mic_t mic_buf;
static ALIGN(4) out_ref_t ref_buf;
static ai_inst_t wrap = NULL;
static struct {
	uint32_t 	chnmap;
	uint32_t	resmap;
	uint8_t 	mode;
	struct {
		int		wkcont;
		int		wkchn;
		char	result[400];
	};
} algo = { .chnmap = DEF_OUT_CHANNEL_MAP, .wkchn = -1 };
static volatile algo_chnmap_e chnmap[I2S_OUT_CH_CNT] = {
	[0] = (DEF_OUT_CHANNEL_MAP >> 28) & 0xf,
	[1] = (DEF_OUT_CHANNEL_MAP >> 24) & 0xf,
	[2] = (DEF_OUT_CHANNEL_MAP >> 20) & 0xf,
	[3] = (DEF_OUT_CHANNEL_MAP >> 16) & 0xf,
	[4] = (DEF_OUT_CHANNEL_MAP >> 12) & 0xf,
	[5] = (DEF_OUT_CHANNEL_MAP >>  8) & 0xf,
	[6] = (DEF_OUT_CHANNEL_MAP >>  4) & 0xf,
	[7] = (DEF_OUT_CHANNEL_MAP >>  0) & 0xf
};

static void algo_chnmap_conf(uint32_t map)
{
	CLOGD("chnmap(%08x)", map);
	for (int i = 0; i < ARRSIZE(chnmap); i++)
		chnmap[i] = (map >> ((I2S_OUT_CH_CNT - i - 1) << 2)) & 0xF;
	algo.chnmap = map;
}

algo_chnmap_e algo_chn_map(int chn)
{
	return chnmap[chn];
}

static void algo_set_mode(uint8_t wakeup)
{
	if (algo.mode == wakeup) return;

	static char conf[100] = { 0 };
	int len = snprintf(conf, sizeof(conf),
		"{"
			"\"cae\":["
				"{\"key\":\"mode\",\"val\":%d}"		// [0]CAE_WORK_MODE_WAKE; [1]CAE_WORK_MODE_REC
			"],"
			"\"esr\":["
				"{\"key\":\"mode\",\"val\":%d},"	// [0]ASR_MODE; [1]WAKEUP_MODE
				"{\"key\":\"model\",\"val\":%d}"	// [0]MAIN; [1]ASR
			"]"
		"}",
		0/*wakeup*/, !wakeup, wakeup);
	ai_set_param(wrap, conf);
	algo.mode = wakeup;
	CLOGI("MODE=%d", wakeup);
}

static void algo_result_proc(void)
{
//	{ "rlt": [{ "istart": 2055, "iresid": 0, "iduration": 23, "nfillerscore": 19068, "nkeywordscore": 45625,
//	"ncm": 1964, "ncmThreshold": 1538, "keyword": "xiao3 you1 xiao3 you1", "nDelayFrame": 0,
//	"nThrowFrame": 2077, "decId": 1, "branch": 0, "wakeUpType": 0, "VadGap": 0, "iframe": 2078 }] }
	if (algo.wkchn < 0) {
		if (algo.wkcont > 0) algo.wkcont--;
		else algo_set_mode(false);
	} else {
		cJSON *root = NULL;
		if ((root = cJSON_Parse(algo.result))) {
			cJSON *item = cJSON_GetObjectItem(root, "rlt")->child;
			uint16_t wkkey = cJSON_GetObjectItem(item, "iresid")->valueint;
			uint16_t wkncm = cJSON_GetObjectItem(item, "ncm")->valueint;
			char *wkcmd = cJSON_GetObjectItem(item, "keyword")->valuestring;
			send_algo_result(e_algo_evt_wakeup,algo.wkchn, wkkey, wkncm, algo.result);
			CLOGI("WAKE: CHN=%d, KEY=%d(%s), NCM=%d", algo.wkchn, wkkey, wkcmd, wkncm);
			
			if (ALGO_EXIT_KEYID == wkkey) {
				algo_set_mode(false);
				return;
			}
			cJSON_Delete(root);
		}
		else
		{
			//ai_service_event_notify(e_algo_evt_wakeup, algo.wkchn, 0, 0);
			send_algo_result(e_algo_evt_wakeup,algo.wkchn, 0, 0,NULL);
			CLOGE("JSON:\"%s\"", algo.result);
		}
		algo_set_mode(true);
		algo.wkcont = ALGO_TIMEOUT_FRMS;
	}
}

static long algo_msg_proc(ai_msg_e msg, int larg, void *parg, void *user)
{
	switch (msg) {
	case ai_msg_wakeup:;
		CLOGD("[wrap]wakeup: chn=%d; result=%s", larg, (char *)parg);
		int len = strlen(parg);
		ASSERT(len < sizeof(algo.result), "result size(%d)", len);
		strcpy(algo.result, parg);
		algo.result[len] = '\0';
		algo.wkchn = larg;
		return 0;
	case ai_msg_prewak:
		CLOGV("[wrap]prewak: chn=%d; result=%s", larg, (char *)parg);
		return 0;
	case ai_msg_error:
		CLOGE("[wrap]error: code=%d; msg=%s", larg, (char *)parg);
		return 0;
	case ai_msg_trace:
		CLOGV("[wrap]trace: %s", (char *)parg);
		return 0;
	case ai_msg_info:
		CLOGV("[wrap]info: %s", (char *)parg);
		return 0;
	default:
		return -1;
	}
}

static void algo_create(void *resmap)
{
	static char info[1024] = { 0 };
	int len = sizeof(info);
	ai_get_info(info, &len);
	CLOGD("len=%d, info=%s", len, info);
	void *items[] = {
		[0] = res_item_by_id(e_resid_algo_conf),
		[1] = res_item_by_id(e_resid_cae_mlp),
		[2] = res_item_by_id(e_resid_esr_mlp),
		[3] = res_item_by_id(e_resid_esr_main),
		[4] = res_item_by_id(e_resid_esr_cmds)
	};

	// for algorithm performance and efficiency, MLP(ESR and CAE) should allocate to PSRAM
	ASSERT(sizeof(psram_cae_mlp) > RESSIZE(items[1]), "size(%d)", RESSIZE(items[1]));
	ASSERT(sizeof(psram_esr_mlp) > RESSIZE(items[2]), "size(%d)", RESSIZE(items[2]));
	memcpy(psram_cae_mlp, RESADDR(items[1], char *), RESSIZE(items[1]));
	memcpy(psram_esr_mlp, RESADDR(items[2], char *), RESSIZE(items[2]));

	algo_res_t rsmap = {
		.conf = RESADDR(items[0], char *),
		.cae_mlp  = {.addr = psram_cae_mlp, .size = RESSIZE(items[1]) },
		.esr_mlp  = {.addr = psram_esr_mlp, .size = RESSIZE(items[2]) },
		.esr_main = {.addr = RESADDR(items[3], char *), .size = RESSIZE(items[3]) },
		.esr_cmds = {.addr = RESADDR(items[4], char *), .size = RESSIZE(items[4]) },
	};

	// CLOGD("%s: mode=%d conf=%s", __FUNCTION__, mode, rsmap.conf);
	ai_mem_t memap = {
		.psram  = { psram_pool, sizeof(psram_pool) },
		.share  = { (char *)FCC_SHARED_ADDR, FCC_SHARED_SIZE },
		.resmap = {
			.cae_mlp  = {.addr = rsmap.cae_mlp.addr , .size = rsmap.cae_mlp.size  },
			.esr_mlp  = {.addr = rsmap.esr_mlp.addr , .size = rsmap.esr_mlp.size  },
			.esr_main = {.addr = rsmap.esr_main.addr, .size = rsmap.esr_main.size },
			.esr_cmds = {.addr = rsmap.esr_cmds.addr, .size = rsmap.esr_cmds.size },
		}
	};

	int ret = ai_create(&wrap, &memap, rsmap.conf, algo_msg_proc, NULL);
	ASSERT(ret == ai_ok, "ai_create(%d)", ret);
	CLOGI("ai_create success(used: psram=%#x, share=%#x)", memap.psram.size, memap.share.size);
}

static void algo_audio_outs(mic_adc_t *mic[], out_cae_t *cae)
{
	int cnt = 0;
	for (int blk = 0; blk < ALGO_CAE_BLK_CNT; blk++) {
		c2a_out_t *c2a_frame = NULL;
		if (c2a_producer_frame_get((void **)&c2a_frame) < 0)
			cnt++;
		else {
			for (int samp = 0; samp < ALGO_CAE_BLK_SAMPS; samp++) {
#if 1
				for (int chn = 0; chn < AUS_REC_CHANNELS; chn++) {
					short sval = 0;
					switch (algo_chn_map(chn)) {
					case e_chn_mute:
						sval = 0;
						break;
					case e_chn_mic1h:
						sval = mic[blk][samp].mic1;
						break;
					case e_chn_mic2h:
						sval = mic[blk][samp].mic2;
						break;
					case e_chn_ref1h:
						sval = mic[blk][samp].mic4;
						break;
					case e_chn_ref2h:
						sval = mic[blk][samp].mic3;
						break;
					case e_chn_ivw1:
						sval = cae->ivw[blk][samp].voice[0];
						break;
					case e_chn_ivw2:
						sval = cae->ivw[blk][samp].voice[1];
						break;
					case e_chn_ivw3:
						sval = cae->ivw[blk][samp].voice[2];
						break;
					case e_chn_esr:
						sval = cae->ivw[blk][samp].online[0];
						break;
			
					case e_chn_mic1l:
						sval = 0;
						break;
					case e_chn_mic2l:
						sval = 0;
						break;
					case e_chn_ref1l:
						sval = 0;
						break;
					case e_chn_ref2l:
						sval = 0;
						break;
					case e_chn_pos:
						sval = 0;
						break;
					case e_chn_msg:
						sval = 0;
						break;
					default:
						sval = 0;
						break;
					}
					c2a_frame[samp][chn] = sval;
				}
			}
#else			
				c2a_frame[samp][0] = mic[blk][samp].mic1; 
				c2a_frame[samp][1] = mic[blk][samp].mic2; 
				c2a_frame[samp][2] = mic[blk][samp].mic4; 
				c2a_frame[samp][3] = cae->ivw[blk][samp].voice[0];
				c2a_frame[samp][4] = cae->ivw[blk][samp].voice[1];
				c2a_frame[samp][5] = cae->ivw[blk][samp].voice[2];
				c2a_frame[samp][6] = cae->ivw[blk][samp].online[0];
				c2a_frame[samp][7] = cae->ivw[blk][samp].noise[0];
			}
#endif
			c2a_producer_frame_send((uint32_t)c2a_frame,AUS_REC_FRAME_BYTES);
		}
	}
	if (cnt > 0) CLOGW("out.drop(%d)", cnt);
}

static int algo_run_proc(void)
{
	void *cae_out = NULL;
	mic_adc_t *adc_recv[ALGO_CAE_BLK_CNT] = { NULL };
	int32_t ret = -1;
	for (int blk = 0; blk < ALGO_CAE_BLK_CNT; blk++) { 
		ret = xos_msgq_get(ADC_mgr.queue, (uint32_t *)&adc_recv[blk]);
		for (int samp = 0; samp < ALGO_CAE_BLK_SAMPS; samp++) {
			cae_in[samp].mic1 = adc_recv[blk][samp].mic1;
			cae_in[samp].mic2 = adc_recv[blk][samp].mic2;
			cae_in[samp].ref1 = adc_recv[blk][samp].mic3;
			cae_in[samp].ref2 = adc_recv[blk][samp].mic3;
		}
		algo.wkchn = -1;
		if (ai_wrap_norm == ai_process(wrap, cae_in, &cae_out)){
			algo_audio_outs(adc_recv, cae_out);
		}
		algo_result_proc();
	}
	return 0;
}

static algo_status_e algo_status(algo_status_e new)
{
	static volatile algo_status_e status = e_state_idle;
	algo_status_e old = status;
	if (e_state_fetchinit < new && new < e_state_count) status = new;
	return old;
}

void send_msg_to_algo(algo_cmd_msg_e msg_id, uint8_t *frame)
{
	algo_cmd_msg_t msg = { .msg = msg_id };
	memcpy(msg.frame.data, frame, sizeof(msg.frame.data));
	int32_t ret = xos_msgq_put(algo_cmd_queue, (uint32_t *)&msg);
	ASSERT(XOS_OK == ret, "xos_msgq_put(%d)", ret);
}

static void algo_ctrl_proc(algo_ctrl_handle_t *ctrl)
{
	switch (ctrl->type) {
	case AI_CTRL_TYPE_INIT:
		algo.mode = ctrl->mode;
		algo.chnmap = ctrl->chnmap;
		CLOGI("algo: mode=%d chnmap=%08x", algo.mode, algo.chnmap);
		algo_status(e_state_init);
		break;
	case AI_CTRL_TYPE_DEINIT:
		algo_status(e_state_deinit);
		break;
	default:
		break;
	}
}

static void algo_get_para_proc(algo_get_para_t *get)
{
	switch (get->type) {
	case AI_GET_PARA_TYPE_DATA:
		switch (get->sub_type) {
		case AI_GET_DATA_TYPE_MODE:
			ai_algo_para_mode_rsp(AI_GET_PARA_TYPE_DATA, AI_GET_DATA_TYPE_MODE,algo.mode);
			break;
		case AI_GET_DATA_TYPE_CHL_MAP:
			ai_algo_para_chnmap_rsp(AI_GET_PARA_TYPE_DATA,AI_GET_DATA_TYPE_CHL_MAP,algo.chnmap);
			break;
		default:
			break;
		}
		break;
	default:
		break;
	}
}

static void algo_set_para_proc(algo_set_para_t *set)
{
	switch (set->type) {
	case AI_SET_PARA_TYPE_MODE:
		algo_set_mode(set->data[0]);
		break;
	case AI_SET_PARA_TYPE_CHL_MAP:
		algo_chnmap_conf(set->data[0] | (set->data[1]<<8) | (set->data[2]<<16) | (set->data[3]<<24));
		break;
	default:
		break;
	}
}

int32_t algo_proc_task(void *arg, int32_t wake)
{
	CLOGV("enter...");
#if EN_ALGO_PROC_TASK
	int32_t ret = xos_msgq_create(algo_cmd_queue, ALGO_CMD_QUEUE_SIZE, sizeof(algo_cmd_msg_t), 0);
	ASSERT(XOS_OK == ret, "xos_msgq_create");

	algo_create((void *)algo.resmap);
	algo.mode = 0;
#endif
	xos_event_set_and_wait(arg, EVT_ALGO_RDY, EVT_SYS_RDY);
#if EN_ALGO_PROC_TASK
	while (true) {
		algo_cmd_msg_t msg = { 0 };
		if (!xos_msgq_empty(algo_cmd_queue)) {
			ret = xos_msgq_get(algo_cmd_queue, (uint32_t *)&msg);
			CLOGD("%s: msg=%d", __FUNCTION__, msg.msg);
			switch (msg.msg) {
			case e_algo_cmd_ctrl:
				algo_ctrl_proc(&msg.frame.ctrl);
				break;
			case e_algo_cmd_get:
				algo_get_para_proc(&msg.frame.get);
				break;
			case e_algo_cmd_set:
				algo_set_para_proc(&msg.frame.set);
				break;
			default:
				break;
			}
		}
		switch (algo_status(e_state_fetchinit)) {
		case e_state_init:
			algo_set_mode(algo.mode);
			algo_status(e_state_running);
			MIC_StartStream();
			break;
		case e_state_deinit:
			ai_destory(wrap);
			algo_status(e_state_idle);
			break;
		case e_state_running:
			algo_run_proc();
			break;
		case e_state_idle:
		default:
			xos_thread_sleep_msec(10);
			break;
		}
	}
#endif
	CLOGV("exit...");
	// xos_event_clear(arg, EVT_ALGO_RDY);
	xos_thread_delete(XOS_THREAD_SELF);
	return 0;
}
