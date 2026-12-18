#pragma once

#include "gcl_cb_list.h"

#include <zephyr/sys/util_macro.h>
#include <zephyr/toolchain.h>
#include <zephyr/types.h>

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
} __packed ipc_components_message_t;

typedef struct {
	uint32_t flags;
	uint32_t len;
	uint8_t data[0];
} __packed ipc_comp_params_t;

typedef struct {
	uint32_t event;
	uint32_t len;
	uint8_t data[0];
} __packed ipc_comp_notify_t;

/*components global commands  AP <-> CP*/
#define COMP_CONTEXT_IPC_GLB_REPLY (0x00)

/*components global commands  AP ->  CP*/
#define COMP_CONTEXT_IPC_GLB_NEW     (0x01)
#define COMP_CONTEXT_IPC_GLB_FREE    (0x02)
#define COMP_CONTEXT_IPC_GLB_CONTROL (0x03)

/*components global commands  CP ->  AP*/
#define COMP_CONTEXT_IPC_GLB_NOTIFY (0x01)

/*components commands  AP ->  CP*/
#define COMP_IPC_CMD_PREPARE		(0x00) /*load resource ,init memory ...*/
#define COMP_IPC_CMD_RESET		(0x01) /*free resource ,free memory ...*/
#define COMP_IPC_CMD_START		(0x02)
#define COMP_IPC_CMD_STOP		(0x03)
#define COMP_IPC_CMD_PARAMS		(0x04)
#define COMP_IPC_CMD_STREAM_WR		(0x05)
#define COMP_IPC_CMD_STREAM_BUF_RELEASE (0x06)
#define COMP_IPC_CMD_CONTROL		(0x07)

/*components commands  CP ->  AP*/
#define COMP_IPC_CMD_NOTIFY_STARTED	 (0x01)
#define COMP_IPC_CMD_NOTIFY_STOPED	 (0x02)
#define COMP_IPC_CMD_NOTIFY_ABORTED	 (0x03)
#define COMP_IPC_CMD_NOTIFY_STREAM_EVENT (0x04)
#define COMP_IPC_CMD_NOTIFY_RESULT	 (0x05)

/*components ipc flash define*/
#define IPC_HEADER_REQ_REPALY	BIT(4)
#define IPC_HEADER_GLB_CMD(cmd) (cmd & 0x0f)

int ipc_comp_init(uint8_t service_id, gcl_cb_list_t callbacks);

int ipc_comp_deinit(void);

int ipc_comp_build_frame_send_sync(uint8_t header, int comp_cmd, uint8_t flags, const void *data,
				   uint16_t len);

int ipc_comp_build_frame_send_async(uint8_t header, int comp_cmd, uint8_t flags, const void *data,
				    uint16_t len);
