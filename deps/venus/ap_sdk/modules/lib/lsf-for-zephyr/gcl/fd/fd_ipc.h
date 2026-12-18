#pragma once

#include "gcl_cb_list.h"

#include <zephyr/sys/util_macro.h>
#include <zephyr/toolchain.h>
#include <zephyr/types.h>

#define IS_IN_FLASH_AP(addr)                                                                       \
	(((uint32_t)addr >= 0x18000000) && ((uint32_t)addr < 0x18000000 + 32 * 1024 * 1024))
#define IS_IN_PSRAM_AP(addr)                                                                       \
	(((uint32_t)addr >= 0x30000000) && ((uint32_t)addr < 0x30000000 + 8 * 1024 * 1024))
#define IS_IN_RAM_AP(addr) (((uint32_t)addr >= 0x80000) && ((uint32_t)addr < 0x80000 + 320 * 1024))

#define IS_IN_FLASH_CP(addr)                                                                       \
	(((uint32_t)addr >= 0x68000000) && ((uint32_t)addr < 0x68000000 + 32 * 1024 * 1024))
#define IS_IN_PSRAM_CP(addr)                                                                       \
	(((uint32_t)addr >= 0x60000000) && ((uint32_t)addr < 0x60000000 + 8 * 1024 * 1024))
#define IS_IN_RAM_CP(addr)                                                                         \
	(((uint32_t)addr >= 0x20080000) && ((uint32_t)addr < 0x20080000 + 320 * 1024))

#define AP2CP_ADDRESS(addr)                                                                        \
	(IS_IN_PSRAM_AP(addr)                                                                      \
		 ? ((uint32_t)addr + 0x30000000)                                                   \
		 : (IS_IN_FLASH_AP(addr)                                                           \
			    ? ((uint32_t)addr + 0x50000000)                                        \
			    : (IS_IN_RAM_AP(addr) ? ((uint32_t)addr + 0x20000000) : (addr))))
#define CPAP_ADDRESS(addr)                                                                         \
	(IS_IN_PSRAM_CP(addr)                                                                      \
		 ? ((uint32_t)addr - 0x30000000)                                                   \
		 : (IS_IN_FLASH_CP(addr)                                                           \
			    ? ((uint32_t)addr - 0x50000000)                                        \
			    : (IS_IN_RAM_CP(addr) ? ((uint32_t)addr - 0x20000000) : (addr))))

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

#define FD_CONTROL_COMPARE (0)

#define FD_NOTIFY_RESULT (0)
#define FD_NOTIFY_SCORE	 (1)

typedef struct {
	uint32_t control;
	uint32_t len;
	uint8_t data[0];
} __packed fd_ipc_control_t;

typedef struct {
	uint32_t flags;
	uint32_t len;
	uint8_t data[0];
} __packed fd_ipc_params_t;

typedef struct {
	uint32_t event;
	uint32_t len;
	uint8_t data[0];
} __packed fd_ipc_notify_t;

int fd_ipc_init(gcl_cb_list_t callbacks);
int fd_ipc_deinit(void);
int fd_ipc_comp_create(void);
int fd_ipc_comp_destroy(void);
int fd_ipc_comp_prepare(void);
int fd_ipc_comp_reset(void);
int fd_ipc_comp_start(void);
int fd_ipc_comp_stop(void);
int fd_ipc_comp_control(fd_ipc_control_t *control);
int fd_ipc_comp_params_set(fd_ipc_params_t *params);
int fd_ipc_comp_stream_write(uint8_t *data, size_t len);
