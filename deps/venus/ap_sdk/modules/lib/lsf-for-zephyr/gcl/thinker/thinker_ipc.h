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
} __attribute__((packed)) ipc_components_message_t;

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

#define THINKER_CONTROL_FORWARD	     (0)
#define THINKER_CONTROL_MODEL_LOAD   (1)
#define THINKER_CONTROL_MODEL_UNLOAD (2)

#define THINKER_NOTIFY_OUTPUT	      (0)
#define THINKER_NOTIFY_MODEL_LOADED   (1)
#define THINKER_NOTIFY_MODEL_UNLOADED (2)

typedef struct {
	uint32_t control;
	uint32_t len;
	uint8_t data[0];
} __packed thinker_ipc_control_t;

typedef struct {
	uint32_t event;
	uint32_t len;
	uint8_t data[0];
} __packed thinker_ipc_notify_t;

int thinker_ipc_init(gcl_cb_list_t callbacks);
int thinker_ipc_deinit(void);
int thinker_ipc_comp_create(void);
int thinker_ipc_comp_destroy(void);
int thinker_ipc_comp_prepare(void);
int thinker_ipc_comp_reset(void);
int thinker_ipc_comp_start(void);
int thinker_ipc_comp_stop(void);
int thinker_ipc_comp_control(thinker_ipc_control_t *control);
