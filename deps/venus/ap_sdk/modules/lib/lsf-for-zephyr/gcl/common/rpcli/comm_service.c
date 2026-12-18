#include <zephyr/kernel.h>
#include <zephyr/init.h>
#include "comm_service.h"
#include "ic_algo.h"
#include "ic_message.h"
#include "ic_common.h"

#if CONFIG_GCL_APLAY
#include <task_play.h>
#endif
#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(comm_service, CONFIG_LOG_DEFAULT_LEVEL);

typedef struct {
	bool initialized;
	sys_slist_t comm_callback_list;
} comm_service_obj_t;

extern void dcache_invalidate_range(unsigned long start, unsigned long end);
static comm_service_obj_t m_obj = {
	.initialized = false,
};


int comm_svc_add_callback(comm_svc_evt_cb_t *comm_svc_evt_cb)
{
	/* not supported */
	return -1;
}

__attribute__((weak)) void ai_result_play(int kid)
{
	LOG_DBG("play(kid=%d) skip", kid);
}

void cp2ap_data_procss(uint8_t *frame)
{
	uint8_t cp2ap_cmd = frame[0];
	cp2ap_cmd_pack_e *cp2ap_pack_t = (cp2ap_cmd_pack_e *)(&frame[0]);
	switch (cp2ap_cmd)
	{
	case cp2ap_cmd_status_ap2cp:
		if (cp2ap_pack_t->status.ap2cp_cmd == ap2cp_cmd_heart_beat)
		{
			// send_proc_heart_beat();
		}
		break;
	case cp2ap_cmd_algo_para_rsp:
		if (cp2ap_pack_t->algo_para_rsp.sub_type == AI_GET_DATA_TYPE_MODE)
		{
			LOG_DBG("algo_para_rsp: %d %d  %d ", cp2ap_pack_t->algo_para_rsp.type, cp2ap_pack_t->algo_para_rsp.sub_type, cp2ap_pack_t->algo_para_rsp.mode);
		}
		else if (cp2ap_pack_t->algo_para_rsp.sub_type == AI_GET_DATA_TYPE_CHL_MAP)
		{
			LOG_DBG("algo_para_rsp: %d %d  %d ", cp2ap_pack_t->algo_para_rsp.type, cp2ap_pack_t->algo_para_rsp.sub_type, cp2ap_pack_t->algo_para_rsp.chnmap);
		}
		break;
	case cp2ap_cmd_esr_result:
		LOG_DBG("esr: addr=%d, size=%d(bytes)", cp2ap_pack_t->algo_rslt.rslt_addr, cp2ap_pack_t->algo_rslt.rslt_len);
		dcache_invalidate_range(cp2ap_pack_t->algo_rslt.rslt_addr, cp2ap_pack_t->algo_rslt.rslt_addr + sizeof(esr_rslt_t));
		__DSB(); // 一般的, 系统寄存器的操作, 后接dsb.
		algo_event_t event = read_u32((void *)cp2ap_pack_t->algo_rslt.rslt_addr);
		switch (event)
		{
		case e_algo_evt_wakeup:;
			int kid = read_u32((void *)(cp2ap_pack_t->algo_rslt.rslt_addr + 4));
			int ncm = read_u32((void *)(cp2ap_pack_t->algo_rslt.rslt_addr + 8));
			// int wkchn = read_u32((void *)(cp2ap_pack_t->algo_rslt.rslt_addr + 12));
			LOG_DBG("esr: event = %d kid=%d, ncm=%d algo_rslt.rslt_len = %d  %d ", event, kid, ncm, cp2ap_pack_t->algo_rslt.rslt_len, cp2ap_pack_t->algo_rslt.rslt_len - 16);
			// send_proc_esr_result(kid, ncm, cp2ap_pack_t->algo_rslt.rslt_addr + 16, cp2ap_pack_t->algo_rslt.rslt_len - 16);
			ai_result_play(kid);
			break;
		case e_algo_evt_timeout:
			// send_proc_esr_err_result(e_esr_timeout);
			break;
		case e_algo_evt_refuse:
		default:
			break;
		}
		break;
	case cp2ap_cmd_soft_version:
		LOG_INF("version =%d %d %d %d ", cp2ap_pack_t->version.ver_major, cp2ap_pack_t->version.ver_minor, cp2ap_pack_t->version.ver_resve, cp2ap_pack_t->version.ver_build);
		break;
	case cp2ap_audiocmd_result:
#if CONFIG_GCL_APLAY
		play_ap2cp_cmd_respone(cp2ap_pack_t);
#endif
		break;
	default:
		break;
	}
}

int32_t service_common_callback(ic_message_handle_info_t *header, ic_message_msg_info_t* body)
{
	cp2ap_data_procss((uint8_t *)body->msg);

	return 0;
}

void comm_service_init(void)
{
	if (m_obj.initialized) {
		return;
	}
	sys_slist_init(&(m_obj.comm_callback_list));
	int ret = ic_message_register_by_id(IC_MESSAGE_ID_COMMON, service_common_callback, NULL);
	if(ret != 0){
		LOG_WRN("ic_message_register_by_id failed %d", ret);
		return;
	}

	m_obj.initialized = true;
}

void ap2cp_data_procss(ap2cp_cmd_type_e cmd_type, ap2cp_cmd_pack_e *data_pack, int send_flag)
{
	uint8_t frame[10] = {0};

	switch (cmd_type)
	{
	case ap2cp_cmd_version_query:
		memcpy(frame, data_pack, sizeof(cmd_version_query_ap2cp));
		break;
	case ap2cp_cmd_heart_beat:
		memcpy(frame, data_pack, sizeof(cmd_heart_beat_ap2cp));
		break;
	case ap2cp_cmd_status_query:

		break;
	case ap2cp_cmd_i2s_ch_sel:

		break;
	case ap2cp_cmd_algo_para_get:
		memcpy(frame, data_pack, sizeof(cmd_algo_para_get_ap2cp));
		break;
	case ap2cp_cmd_algo_init:
		memcpy(frame, data_pack, sizeof(cmd_algo_ctrl_ap2cp));
		break;
	case ap2cp_cmd_algo_deinit:
		memcpy(frame, data_pack, sizeof(cmd_algo_ctrl_ap2cp));
		break;
	case ap2cp_cmd_algo_para_set:
		memcpy(frame, data_pack, sizeof(cmd_algo_para_ap2cp));
		break;
	case ap2cp_cmd_preload_algo_mode_set:
		memcpy(frame, data_pack, sizeof(cmd_set_algo_preload_mode_ap2cp));
		break;
	case ap2cp_cmd_play_config_set:
	case ap2cp_cmd_play_start:
	case ap2cp_cmd_play_stop:
	case ap2cp_cmd_play_resume:
	case ap2cp_cmd_play_suspend:
	case ap2cp_cmd_acapture_start:
	case ap2cp_cmd_acapture_stop:
		memcpy(frame, data_pack, sizeof(cmd_play_ap2cp));
		break;
	case ap2cp_cmd_play_set_dac_volumn:
		memcpy(frame, data_pack, sizeof(cmd_play_dac_volumn_t));
		break;

	default:
		if ((cmd_type < ap2cp_cmd_count_none) && (cmd_type >= ap2cp_cmd_algo_init)) {
			memcpy(frame, data_pack, sizeof(ap2cp_cmd_pack_e));
		} else {
			LOG_ERR("ap2cp_data_procss, cmd_type:%d", cmd_type);	
		}
		break;
	}

	int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_COMMON, IC_MESSAGE_MSG_TYPE_CMD, &frame[0], 10);
	if (ret != 0) {
		LOG_ERR("ap2cp_data_procss, send msg failed, ret:%d", ret);	
	}
}

void ap2cp_acapture_start_cmd(void)
{
	ap2cp_cmd_pack_e pack;
	pack.play_cmd.cmd = ap2cp_cmd_acapture_start;
	ap2cp_data_procss(ap2cp_cmd_acapture_start, &pack, URPC_FLAG_ASYNC);
}

void ap2cp_acapture_stop_cmd(void)
{
	ap2cp_cmd_pack_e pack;
	pack.play_cmd.cmd = ap2cp_cmd_acapture_stop;
	ap2cp_data_procss(ap2cp_cmd_acapture_stop, &pack, URPC_FLAG_ASYNC);
}

// for test demo
void get_cp_soft_version(void)
{
	ap2cp_cmd_pack_e cp_version;
	cp_version.version.cmd = ap2cp_cmd_version_query;
	ap2cp_data_procss(ap2cp_cmd_version_query, &cp_version, URPC_FLAG_ASYNC);
}

void ap2cp_play_config_cmd(uint8_t freq, uint8_t channls, uint8_t bits16)
{
	ap2cp_cmd_pack_e play_config;
	play_config.play_cmd.cmd = ap2cp_cmd_play_config_set;
	play_config.play_cmd.cmd_para.config_para.freq = freq;
	play_config.play_cmd.cmd_para.config_para.channels = channls;
	play_config.play_cmd.cmd_para.config_para.bits = bits16;
	ap2cp_data_procss(ap2cp_cmd_play_config_set, &play_config, URPC_FLAG_ASYNC);
}

void ap2cp_play_start_cmd(void)
{
	ap2cp_cmd_pack_e play_start;
	play_start.play_cmd.cmd = ap2cp_cmd_play_start;
	ap2cp_data_procss(ap2cp_cmd_play_start, &play_start, URPC_FLAG_ASYNC);
}

void ap2cp_play_stop_cmd(void)
{
	ap2cp_cmd_pack_e play_stop;
	play_stop.play_cmd.cmd = ap2cp_cmd_play_stop;
	ap2cp_data_procss(ap2cp_cmd_play_stop, &play_stop, URPC_FLAG_ASYNC);
}

void ap2cp_play_set_dac_volumn(uint8_t volumn)
{
	ap2cp_cmd_pack_e play_config;
	play_config.play_dac_volumn.cmd = ap2cp_cmd_play_set_dac_volumn;
	play_config.play_dac_volumn.volumn = volumn;
	ap2cp_data_procss(ap2cp_cmd_play_set_dac_volumn, &play_config, URPC_FLAG_ASYNC);
}

void ap2cp_play_suspend_cmd(void)
{
	ap2cp_cmd_pack_e play_suspend;
	play_suspend.play_cmd.cmd = ap2cp_cmd_play_suspend;
	ap2cp_data_procss(ap2cp_cmd_play_suspend, &play_suspend, URPC_FLAG_ASYNC);
}

void ap2cp_play_resume_cmd(void)
{
	ap2cp_cmd_pack_e play_resume;
	play_resume.play_cmd.cmd = ap2cp_cmd_play_resume;
	ap2cp_data_procss(ap2cp_cmd_play_resume, &play_resume, URPC_FLAG_ASYNC);
}

void get_cp_heart_beat(void)
{
	ap2cp_cmd_pack_e cp_heart;
	cp_heart.cp_heart_beat.cmd = ap2cp_cmd_heart_beat;
	ap2cp_data_procss(ap2cp_cmd_heart_beat, &cp_heart, URPC_FLAG_ASYNC);
}

void algo_service_ctrl_init(algo_ctrl_mode_e init, algo_lib_mode_e mode, uint32_t bitmsk)
{
	LOG_DBG("%s", __FUNCTION__);
	uint32_t chnmap = 0x12345678;
	if (init == e_ctrl_mode_deinit)
		chnmap = bitmsk = 0;
	if (mode == 1)
		bitmsk = 0;

	ap2cp_cmd_pack_e ap2cp_cmd_t;
	if (init)
	{
		ap2cp_cmd_t.algo_ctrl.cmd = ap2cp_cmd_algo_deinit;
	}
	else
	{
		ap2cp_cmd_t.algo_ctrl.cmd = ap2cp_cmd_algo_init;
	}
	ap2cp_cmd_t.algo_ctrl.mode = mode;
	ap2cp_cmd_t.algo_ctrl.bitmsk = bitmsk;
	ap2cp_cmd_t.algo_ctrl.chnmap = chnmap;

	ap2cp_data_procss(ap2cp_cmd_t.algo_ctrl.cmd, (ap2cp_cmd_pack_e *)&ap2cp_cmd_t, URPC_FLAG_ASYNC);
}

void algo_service_mode_set(uint8_t type, uint8_t mode)
{
	ap2cp_cmd_pack_e ap2cp_cmd_t;
	ap2cp_cmd_t.algo_para.cmd = ap2cp_cmd_algo_para_set;
	ap2cp_cmd_t.algo_para.len = sizeof(cmd_algo_para_ap2cp) - 1;
	ap2cp_cmd_t.algo_para.type = type;
	ap2cp_cmd_t.algo_para.mode = mode;

	ap2cp_data_procss(ap2cp_cmd_algo_para_set, (ap2cp_cmd_pack_e *)&ap2cp_cmd_t, URPC_FLAG_ASYNC);
}

void algo_service_chnmap_set(uint8_t type, uint8_t mode, uint32_t chn_map)
{
	ap2cp_cmd_pack_e ap2cp_cmd_t;
	ap2cp_cmd_t.algo_para.cmd = ap2cp_cmd_algo_para_set;
	ap2cp_cmd_t.algo_para.len = sizeof(cmd_algo_para_ap2cp) - 1;
	ap2cp_cmd_t.algo_para.type = type;
	ap2cp_cmd_t.algo_para.chnmap = chn_map;

	ap2cp_data_procss(ap2cp_cmd_algo_para_set, (ap2cp_cmd_pack_e *)&ap2cp_cmd_t, URPC_FLAG_ASYNC);
}

void algo_service_start(void)
{
	LOG_DBG("%s", __FUNCTION__);
	algo_service_ctrl_init(e_ctrl_mode_init, e_algo_ivw_only, 1);
	algo_service_mode_set(AI_SET_PARA_TYPE_MODE, 1);
}

void algo_service_destory(void)
{
	LOG_DBG("%s", __FUNCTION__);
	algo_service_ctrl_init(e_ctrl_mode_deinit, e_algo_ivw_only, 0);
}

void algo_service_para_get(uint8_t type, uint8_t sub_type)
{
	LOG_DBG("%s", __FUNCTION__);

	ap2cp_cmd_pack_e ap2cp_cmd_t;
	ap2cp_cmd_t.algo_para_get.cmd = ap2cp_cmd_algo_para_get;
	ap2cp_cmd_t.algo_para_get.type = type;
	ap2cp_cmd_t.algo_para_get.sub_type = sub_type;

	ap2cp_data_procss(ap2cp_cmd_algo_para_get, (ap2cp_cmd_pack_e *)&ap2cp_cmd_t, URPC_FLAG_ASYNC);
}

void algo_service_preload_mode_set(uint8_t mode)
{
	LOG_DBG("%s", __FUNCTION__);
	ap2cp_cmd_pack_e ap2cp_cmd_t;
	ap2cp_cmd_t.algo_preload_mode_set.cmd = ap2cp_cmd_preload_algo_mode_set;
	ap2cp_cmd_t.algo_preload_mode_set.mode = mode;

	ap2cp_data_procss(ap2cp_cmd_preload_algo_mode_set, (ap2cp_cmd_pack_e *)&ap2cp_cmd_t, URPC_FLAG_ASYNC);
}
