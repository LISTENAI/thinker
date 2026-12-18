#include "comm_service.h"
#include "ic_common.h"
#include "ic_stream.h"
// #include "task_algo.h"
#include "spk.h"
#include "ic_message.h"
#include "mic.h"
#include "venus_log.h"

#define EVT_SYS_RDY 	        BIT(0)
#define EVT_A2C_RDY 	        BIT(1)
#define EVT_C2A_RDY 	        BIT(2)
#define EVT_RPC_RDY 	        BIT(3)
#define EVT_ACCOMM_RDY 	        BIT(4)
#define EVT_ALGO_RDY   	        BIT(5)
#define EVT_SCAN_SERVICE_RDY 	BIT(6)

#define EVT_RDY_MASK (EVT_A2C_RDY | EVT_C2A_RDY | EVT_RPC_RDY  | EVT_ACCOMM_RDY | EVT_ALGO_RDY | EVT_SCAN_SERVICE_RDY)
#define EVT_ALL_MASK			BITS(6, 0)

#define EN_ALGO_PROC_TASK  (0)

#ifndef ASSERT
#include "assert.h"
#define ASSERT(exp, fmt, ...)	do{if(!(exp)){CLOGW("error:"fmt,##__VA_ARGS__);assert(exp);}}while(0)
#endif

typedef struct common_service_msg {
	uint8_t data[16];
} common_service_msg_t;

#define URPC_CMD_QUEUE_SIZE (10)
XOS_MSGQ_ALLOC(urpc_cmd_queue, URPC_CMD_QUEUE_SIZE, sizeof(common_service_msg_t));

cp2ap_cmd_pack_e cp2ap_pack_t = {{0}};

static void comm_error_handler(urpc_frame *frame)
{
	CLOGD("%s:%d %d ", __FUNCTION__, frame->header.magic, frame->rpc.payload[0]);
}

void cp2ap_data_procss(cp2ap_cmd_type_e cmd_type, cp2ap_cmd_pack_e *data_pack, void *data, int send_flag)
{
	int ret = 0;
	urpc_frame frame;
	frame.header.eps = 6,
	frame.rpc.src_id = 1;
	frame.rpc.dst_id = 2;

	switch (cmd_type)
	{
	case cp2ap_cmd_status_ap2cp:
		memcpy(frame.rpc.payload,data_pack,sizeof(cmd_algo_para_cp2ap));
		break;
	case cp2ap_cmd_algo_para_rsp:
		memcpy(frame.rpc.payload,data_pack,sizeof(cmd_algo_para_cp2ap));
		break;
	case cp2ap_cmd_esr_result:
		// memcpy(frame.rpc.payload, data_pack, sizeof(cmd_esr_reslut_cp2ap));
		// xthal_dcache_region_writeback((void *)(data_pack->algo_rslt.rslt_addr), sizeof(esr_rslt_t)); //刷入共享内存
#pragma flush_memory
		CLOGV("%s: algo_addr=%#x, data_size = %d", __FUNCTION__, data_pack->algo_rslt.rslt_addr, data_pack->algo_rslt.rslt_len);
		break;
	case cp2ap_cmd_soft_version:
		cp2ap_pack_t.version.cmd = cp2ap_cmd_soft_version;
		cp2ap_pack_t.version.ver_major = 1;
		cp2ap_pack_t.version.ver_minor = 1;
		cp2ap_pack_t.version.ver_resve = 0;
		cp2ap_pack_t.version.ver_build = 1001;
		memcpy(frame.rpc.payload, &cp2ap_pack_t, sizeof(cmd_soft_version_cp2ap));
		break;
	case cp2ap_audiocmd_result:
		memcpy(frame.rpc.payload, data_pack, sizeof(cmd_audio_reslut_cp2ap));
		break;
	default:
		if((cmd_type < cp2ap_cmd_count_none) && (cmd_type >= cp2ap_cmd_status_ap2cp)){
			memcpy(frame.rpc.payload,data_pack,sizeof(cp2ap_cmd_pack_e));
		}else{
			ret = -1;	
		}
		break;
	}

	ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_COMMON, IC_MESSAGE_MSG_TYPE_EVT, &frame.rpc.payload[0], 10);
	if (ret) {
		CLOGE("cp2ap_data_procss, send message failed, ret=%d", ret);
	}
}

int32_t service_common_callback(ic_message_handle_info_t *header, ic_message_msg_info_t* body)
{
	int32_t ret = 0;
	common_service_msg_t service_msg = {0};

	memcpy(&service_msg.data,body->msg, body->len);

	if (body->msg_type == IC_MESSAGE_MSG_TYPE_CMD) {
		ret = xos_msgq_put(urpc_cmd_queue, (uint32_t *)&service_msg);
		ASSERT(XOS_OK == ret, "xos_msgq_put(%d)", ret);
	}
	return ret;
}

void comm_service_init(void)
{
	ic_message_register_by_id(IC_MESSAGE_ID_COMMON, service_common_callback,NULL);
}

int comm_service_notify_event(comm_svc_evt_t event, void *data, uint32_t size)
{
	/* unused */
	(void *) data;
	(void *) size;

	uint8_t urpc_payload[4] = {0};

	memcpy(urpc_payload, &event, sizeof(uint32_t));
	int ret = ic_message_msg_send_by_id(IC_MESSAGE_ID_COMMON, IC_MESSAGE_MSG_TYPE_EVT, urpc_payload, sizeof(urpc_payload));
	if (ret) {
		CLOGE("comm_service_notify_event, ret:%d", ret);
	}
	return ret;
}

int32_t ac_comm_task(void *arg, int32_t wake)
{
	CLOGV("enter...");
	
	int ret = 0;
	common_service_msg_t msg = {0};
	cp2ap_cmd_pack_e cp2ap_pack;

	ret = xos_msgq_create(urpc_cmd_queue, URPC_CMD_QUEUE_SIZE, sizeof(common_service_msg_t), 0);
	ASSERT(XOS_OK == ret, "xos_msgq_create");

    xos_event_wait_all(arg, EVT_RPC_RDY);
   xos_event_set_and_wait(arg, EVT_ACCOMM_RDY, EVT_SYS_RDY);
	
    while(true){
		ret = xos_msgq_get(urpc_cmd_queue, (uint32_t *)&msg);
		CLOGV("%s: msg=%d", __FUNCTION__, msg.data[0]);

		uint8_t ap2cp_cmd = msg.data[0];

		switch (ap2cp_cmd)
		{
		case ap2cp_cmd_version_query:
			cp2ap_data_procss(cp2ap_cmd_soft_version, NULL, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_status_query:

			break;
		case ap2cp_cmd_i2s_ch_sel:

			break;
		case ap2cp_cmd_algo_init:
			// send_msg_to_algo(e_algo_cmd_ctrl, &(msg.data[0]));
			// cp2ap_pack.status.ap2cp_cmd = ap2cp_cmd_algo_init;
			// cp2ap_pack.status.cmd = cp2ap_cmd_status_ap2cp;
			// cp2ap_pack.status.status = 0;
			// cp2ap_data_procss(cp2ap_cmd_status_ap2cp,&cp2ap_pack,NULL,URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_algo_deinit:
			// send_msg_to_algo(e_algo_cmd_ctrl, &(msg.data[1]));
			// CLOGI("CC = %d %d %d %d ", msg.data[0], msg.data[1], msg.data[2], msg.data[3]);
			// cp2ap_pack.status.ap2cp_cmd = ap2cp_cmd_algo_deinit;
			// cp2ap_pack.status.cmd = cp2ap_cmd_status_ap2cp;
			// cp2ap_pack.status.status = 0;
			// cp2ap_data_procss(cp2ap_cmd_status_ap2cp,&cp2ap_pack,NULL,URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_algo_para_set:
			// CLOGV("algo_para_data = %d %d %d %d ", msg.data[0], msg.data[1], msg.data[2], msg.data[3]);
			// send_msg_to_algo(e_algo_cmd_set, &(msg.data[1]));
			// cp2ap_pack.status.ap2cp_cmd = ap2cp_cmd_algo_para_set;
			// cp2ap_pack.status.cmd = cp2ap_cmd_status_ap2cp;
			// cp2ap_pack.status.status = 0;
			// cp2ap_data_procss(cp2ap_cmd_status_ap2cp, &cp2ap_pack, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_play_set_dac_volumn:
			CLOGI("set dac volumn %d\r\n", msg.data[1]);
			dac_play_set_volumn(msg.data[1]);
			break;
		case ap2cp_cmd_preload_algo_mode_set:
			// CLOGV("cmd preload algo mode set = %d %d %d %d ", msg.data[0], msg.data[1], msg.data[2], msg.data[3]);
			// res_load_flow_manager_set_mode(msg.data[1]);
			// res_load_flow_manager_prefetch_res(RES_LOAD_FLOW_MANAGER_RES_INDEX_0);
			break;
		case ap2cp_cmd_heart_beat:
			// cp2ap_pack.status.ap2cp_cmd = ap2cp_cmd_heart_beat;
			// cp2ap_pack.status.cmd = cp2ap_cmd_status_ap2cp;
			// cp2ap_pack.status.status = 0;
			// cp2ap_data_procss(cp2ap_cmd_status_ap2cp,&cp2ap_pack,NULL,URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_algo_para_get:
			// send_msg_to_algo(e_algo_cmd_get, &(msg.data[1]));
			// ai_algo_para_mode_rsp(AI_GET_PARA_TYPE_DATA,AI_GET_DATA_TYPE_MODE,0);
			break;
		case ap2cp_cmd_play_config_set:
			CLOGI("ap2cp_cmd_play_config_set");
			cp2ap_pack.audio_cmd_rslt.cmd = cp2ap_audiocmd_result;
			cp2ap_pack.audio_cmd_rslt.ap2cp_cmd = ap2cp_cmd_play_config_set;
			cp2ap_pack.audio_cmd_rslt.rslt = dac_play_Controll(msg.data[1], msg.data[2], msg.data[3]);
			cp2ap_data_procss(cp2ap_audiocmd_result, &cp2ap_pack, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_play_start:
			CLOGI("ap2cp_cmd_play_start");
			cp2ap_pack.audio_cmd_rslt.cmd = cp2ap_audiocmd_result;
			cp2ap_pack.audio_cmd_rslt.ap2cp_cmd = ap2cp_cmd_play_start;
			cp2ap_pack.audio_cmd_rslt.rslt = dac_play_start();
			cp2ap_data_procss(cp2ap_audiocmd_result, &cp2ap_pack, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_play_stop:
			CLOGI("ap2cp_cmd_play_stop");
			cp2ap_pack.audio_cmd_rslt.cmd = cp2ap_audiocmd_result;
			cp2ap_pack.audio_cmd_rslt.ap2cp_cmd = ap2cp_cmd_play_stop;
			cp2ap_pack.audio_cmd_rslt.rslt = dac_play_stop();
			cp2ap_data_procss(cp2ap_audiocmd_result, &cp2ap_pack, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_play_resume:
			CLOGI("ap2cp_cmd_play_resume");
			cp2ap_pack.audio_cmd_rslt.cmd = cp2ap_audiocmd_result;
			cp2ap_pack.audio_cmd_rslt.ap2cp_cmd = ap2cp_cmd_play_resume;
			cp2ap_pack.audio_cmd_rslt.rslt = dac_play_resume();
			cp2ap_data_procss(cp2ap_audiocmd_result, &cp2ap_pack, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_play_suspend:
			CLOGI("ap2cp_cmd_play_suspend");
			cp2ap_pack.audio_cmd_rslt.cmd = cp2ap_audiocmd_result;
			cp2ap_pack.audio_cmd_rslt.ap2cp_cmd = ap2cp_cmd_play_suspend;
			cp2ap_pack.audio_cmd_rslt.rslt = dac_play_suspend();
			cp2ap_data_procss(cp2ap_audiocmd_result, &cp2ap_pack, NULL, URPC_FLAG_ASYNC);
			break;
		case ap2cp_cmd_acapture_start:
			CLOGI("ap2cp_cmd_acapture_start");
			MIC_StartStream();
			break;
		case ap2cp_cmd_acapture_stop:
			CLOGI("ap2cp_cmd_acapture_stop");
			MIC_StopStream();
			break;

		default:
			ret = -1;
			break;
		}
	}
}

// esr_rslt_t ATALSECT(".share_sram.bss", 32) esr_result;

// for test demo
// void send_algo_result(algo_event_t evt,uint8_t wkchn, uint16_t wkkey, uint16_t wkncm,char *data)
// {
// 	cp2ap_cmd_pack_e algo_pack;
// 	esr_result.event = evt;
// 	esr_result.kid = wkkey;
// 	esr_result.ncm = wkncm;
// 	esr_result.chn = wkchn;
	
// 	algo_pack.algo_rslt.cmd = cp2ap_cmd_esr_result;
// 	algo_pack.algo_rslt.rslt_addr = (uint32_t)&esr_result;
// 	if(NULL == data){
// 		algo_pack.algo_rslt.rslt_len = sizeof(esr_rslt_t)-sizeof(esr_result.rslt_buf);
// 	}else{
// 		memcpy(esr_result.rslt_buf,data,strlen(data));
// 		algo_pack.algo_rslt.rslt_len = strlen(data)+sizeof(esr_rslt_t)-sizeof(esr_result.rslt_buf); 

// 	}
// 	cp2ap_data_procss(cp2ap_cmd_esr_result,&algo_pack,NULL,URPC_FLAG_ASYNC);
// }

// void ai_algo_para_mode_rsp(uint8_t type, uint8_t sub_type,uint8_t algo_mode)
// {
// 	cp2ap_cmd_pack_e para_pack;
// 	para_pack.algo_para_rsp.cmd = cp2ap_cmd_algo_para_rsp;
// 	para_pack.algo_para_rsp.type = type;
// 	para_pack.algo_para_rsp.sub_type = sub_type;
// 	para_pack.algo_para_rsp.mode = algo_mode;
// 	cp2ap_data_procss(cp2ap_cmd_algo_para_rsp,&para_pack,NULL,URPC_FLAG_ASYNC);
// }

// void ai_algo_para_chnmap_rsp(uint8_t type, uint8_t sub_type,uint32_t chnmap)
// {
// 	cp2ap_cmd_pack_e para_pack;
// 	para_pack.algo_para_rsp.cmd = cp2ap_cmd_algo_para_rsp;
// 	para_pack.algo_para_rsp.type = type;
// 	para_pack.algo_para_rsp.sub_type = sub_type;
// 	para_pack.algo_para_rsp.chnmap = chnmap;
// 	cp2ap_data_procss(cp2ap_cmd_algo_para_rsp,&para_pack,NULL,URPC_FLAG_ASYNC);
// }

// //for test demo
// void send_esr_result_test(void)
// {
	
// 	char test_buf[10] = {10,11,12,13,14};
	
// 	send_algo_result(e_algo_evt_wakeup,1,30,90,test_buf);	
// }
