/*
 * Copyright (c) 2021, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdint.h>
#include <string.h>

#include "ic_message.h"
#include "urpc_api.h"
#include "venus_log.h"
#include "res_app.h"
#include "res_service.h"

#define BUFFER_SAVE_ALGO_RES  (3100 * 1024)

int32_t res_decoder[(BUFFER_SAVE_ALGO_RES) / 4] __attribute__((aligned(32)));

static void res_service_handle_cmd_set_res_info(res_service_cmd_payload_set_res_info_t *cmd_payload)
{
	item_desc_t item_desc = {0};

	item_desc.item_id = cmd_payload->id;
	item_desc.item_chk = 0x00;
	item_desc.item_len = cmd_payload->len;
	item_desc.item_addr = cmd_payload->addr;

	res_save_item_info(cmd_payload->id, &item_desc);
	CLOGI("[res service] received cmd set [item: %d] res addr, addr: %X, len:%d", cmd_payload->id, cmd_payload->addr, cmd_payload->len);
}

static void res_service_handle_cmd_remove_res_info(res_service_cmd_payload_remove_res_info_t *cmd_payload)
{
	bool ret = false;

	ret = res_remove_item_by_id(cmd_payload->id);
	if (ret == false){
		CLOGE("remove re id %d failed!", cmd_payload->id);
	}
	
}

void res_service_cmd_handler(urpc_frame *frame)
{
	res_service_base_cmd_payload_t *base_cmd_payload = (res_service_base_cmd_payload_t *)frame->rpc.payload;
	res_service_cmd_payload_set_res_info_t *res_info_cmd_payload = NULL;
	res_service_cmd_payload_remove_res_info_t *res_info_cmd_remove_payload = NULL;

	CLOGI("[res service] cmd: %X\r\n", base_cmd_payload->cmd);
	switch (base_cmd_payload->cmd) {
		case SERVICE_RES_CMD_SET_RES_INFO:
		res_info_cmd_payload = (res_service_cmd_payload_set_res_info_t *)base_cmd_payload->content;
		res_service_handle_cmd_set_res_info(res_info_cmd_payload);
		break;
		case SERVICE_RES_CMD_REMOVE_RES_INFO:
		res_info_cmd_remove_payload = (res_service_cmd_payload_remove_res_info_t *)base_cmd_payload->content;
		res_service_handle_cmd_remove_res_info(res_info_cmd_remove_payload);
		break;

	}
}

int32_t res_service_callback(ic_message_handle_info_t *header, ic_message_msg_info_t* body)
{
	if (body->msg_type == IC_MESSAGE_MSG_TYPE_CMD) {
		res_service_cmd_handler((urpc_frame *)body->msg);
	} else if (body->msg_type == IC_MESSAGE_MSG_TYPE_EVT) {

	}

	return 0;
}


void res_service_init(void)
{
	ic_message_register_by_id(IC_MESSAGE_ID_RESOURCE, res_service_callback,NULL);
}

int res_service_require_resource_event_notify(res_id_e res_id)
{
	uint8_t payload[10] = { 0 };

	uint32_t addr = (int32_t)&res_decoder[0];
	addr = addr - RES_BASE_PSRAM_ADDR;
	payload[0] = SERVICE_RES_EVT_REQ_RES_INFO;
	payload[1] = res_id;
	memcpy(&payload[2], (void *)&addr, sizeof(uint32_t));

	int32_t r = ic_message_msg_send_by_id(IC_MESSAGE_ID_RESOURCE, IC_MESSAGE_MSG_TYPE_EVT, &payload[0], 10);
	if (r != 0) {
		CLOGE("res_service_require_resource_event_notify error, ret:%d", r);
		return -1;
	}

	return 0;
}


