/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <stdint.h>

#include <gcl_cb_list.h>

#ifdef __cplusplus
extern "C" {
#endif
#define _CACHE_LINE_BYTES (32)

/*components global commands  AP <-> CP*/
#define COMP_CONTEXT_IPC_GLB_REPLY (0x00)

/*components global commands  AP ->  CP*/
#define COMP_CONTEXT_IPC_GLB_NEW     (0x01)
#define COMP_CONTEXT_IPC_GLB_FREE    (0x02)
#define COMP_CONTEXT_IPC_GLB_CONTROL (0x03)

/*components global commands  CP ->  aP*/
#define COMP_CONTEXT_IPC_GLB_NOTIFY (0x01)

/*components ipc flash define*/
#ifndef BIT
#define BIT(x) (1 << x)
#endif
#define IPC_HEADER_REQ_REPALY	BIT(4)
#define IPC_HEADER_GLB_CMD(cmd) (cmd & 0x0f)

typedef union {
	uint8_t glb_cmd;
	struct {
		uint8_t cmd : 4;       /*global cmd*/
		uint8_t req_reply : 1; /*request global reply*/
		uint8_t resp : 1;      /*resp 0:成功，1：失败*/
		uint8_t reserved : 2;
	} hdr;
} __attribute__((packed)) comp_ipc_header_t;

typedef struct {
	union {
		uint8_t glb_cmd;
		struct {
			uint8_t cmd : 4;       /*global cmd*/
			uint8_t req_reply : 1; /*request global reply*/
			uint8_t reserved : 3;  /*reserved*/
		} hdr;
	};

	uint8_t comp_type;
	uint8_t comp_cmd;
	union {
		struct {
			uint8_t flags;
		} req;
		struct {
			uint8_t err;
		} reply;
	};

	uint16_t len;
	uint32_t address;
} __attribute__((packed)) ipc_components_message_t;

#ifdef __cplusplus
}
#endif
