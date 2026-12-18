/*
 * Copyright (c) 2021, LISTENAI
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __RES_SERVICE_H__
#define __RES_SERVICE_H__

#include "res_app.h"

enum {
	SERVICE_RES_CMD_SET_RES_INFO = 0x01,
	SERVICE_RES_CMD_REMOVE_RES_INFO = 0x02,
};

enum {
	SERVICE_RES_EVT_REQ_RES_INFO = 0x10,
};

#define RES_SERVICE_CMD_CONTENT_LEN 9

typedef struct {
	uint8_t id;
	uint32_t addr;
	uint32_t len;
} __attribute__((packed)) res_service_cmd_payload_set_res_info_t;


typedef struct {
	uint8_t id;
	uint32_t addr;
	uint32_t len;
} __attribute__((packed)) res_service_cmd_payload_remove_res_info_t;

typedef struct {
	uint8_t cmd;
	uint8_t content[9];
} __attribute__((packed)) res_service_base_cmd_payload_t;

void res_service_init(void);

int res_service_require_resource_event_notify(res_id_e res_id);

#endif // __RES_SERVICE_H__
