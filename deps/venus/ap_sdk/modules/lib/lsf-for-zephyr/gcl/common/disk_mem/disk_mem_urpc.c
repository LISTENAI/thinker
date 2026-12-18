#include "stdint.h"
#include "disk_mem.h"
#include "ic_message.h"

#include "zephyr/kernel.h"
#include <zephyr/device.h>
#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(disk_mem_urpc, LOG_LEVEL_INF);

#if CONFIG_DISK_MEMORY_DEBUG_CRC
#include "../crc32/crc32.h"
#endif

#define DISK_MEM_MSG_OPCODE_REQUEST  (0)
#define DISK_MEM_MSG_OPCODE_RESPONSE (1)

#define DISK_MEM_PSRAM_BASE		  (0x30000000)
#define DISK_MEM_PSRAM_2_URPC_VALUE(addr) ((addr)-DISK_MEM_PSRAM_BASE)
#define DISK_MEM_URPC_2_PSRAM_VALUE(addr) ((addr) + DISK_MEM_PSRAM_BASE)

enum {
	DISK_MEM_RES_ERR_CODE_NONE = 0,
	DISK_MEM_RES_ERR_CODE_FAILED = 1,
};

enum {
	DISK_MEM_REQ_NORMAL = 0,
	DISK_MEM_REQ_IMMEDIATELY = 1,
};

typedef struct disk_mem_msg {
	uint32_t opcode : 1;	 /* 0: request, 1:responese */
	uint32_t ext : 1;	 /* err code for responese, flag for request */
	uint32_t nand_addr : 30; /* max support 1024M */
	uint32_t buf : 24;	 /* max support 16M */
	uint32_t size : 24;	 /* max support 16M */
} __attribute__((packed)) disk_mem_msg_t;

extern int disk_mem_init(void);
static void disk_mem_urpc_evt_handler(uint8_t *frame);
static void urpc_thread_handler(void *p1, void *p2, void *p3);
static void disk_mem_urpc_notify_done(disk_mem_msg_t *msg);

K_MSGQ_DEFINE(disk_mem_msgq, sizeof(disk_mem_msg_t), 10, 4);
K_THREAD_DEFINE(disk_mem, CONFIG_DISK_MEMORY_URPC_THREAD_STACK_SIZE, urpc_thread_handler, NULL, NULL, NULL, CONFIG_DISK_MEMORY_URPC_THREAD_PRIO, 0, 0);

static void disk_mem_urpc_evt_handler(uint8_t *frame)
{
	disk_mem_msg_t *msg = (disk_mem_msg_t *)frame;

	LOG_DBG("disk mem received, nand:0x%x, buf:0x%x, size:%d\n", msg->nand_addr,
		DISK_MEM_URPC_2_PSRAM_VALUE(msg->buf), msg->size);

	if (msg->ext == DISK_MEM_REQ_IMMEDIATELY) {
		disk_mem_break_current_operate(DISK_MEM_BREAK_ANY_ONE);
		uint32_t n = k_msgq_num_used_get(&disk_mem_msgq);
		LOG_WRN("purge msg queue, used num:%d", n);
		/* clear msgq */
		k_msgq_purge(&disk_mem_msgq);
	} else {
		if (msg->buf == 0x00 && msg->nand_addr == 0x00) {
			/* Means to precisely stop the read operation by size */
			disk_mem_break_current_operate(msg->size);

			uint32_t n = k_msgq_num_used_get(&disk_mem_msgq);
			uint8_t found = false;
			while(n--) {
				disk_mem_msg_t target_msg;
				/* TODO: a better way? */
				int err = k_msgq_get(&disk_mem_msgq, &target_msg, K_NO_WAIT);
				if (err == 0) {
					if (target_msg.size != msg->size) {
						/* not target msg, re-put it into msgq */
						int err =
							k_msgq_put(&disk_mem_msgq, &target_msg, K_NO_WAIT);
						if (err != 0) {
							LOG_ERR("disk mem msgq put failed, err:%d",
								err);
						}
					} else {
						/* target msg has been found */
						LOG_WRN("msg has been removed, nand:%0x, buf:%0x, "
							"size:%x",
							target_msg.nand_addr, target_msg.buf,
							target_msg.size);

						target_msg.opcode = DISK_MEM_MSG_OPCODE_RESPONSE;
						target_msg.ext = 1;
						disk_mem_urpc_notify_done(&target_msg);

						found = true;
					}
				}
			}

			if (!found) {
				LOG_DBG("disk mem, target request not found, nand:0x%x, buf:0x%x, "
					"size:%d\n",
					msg->nand_addr, DISK_MEM_URPC_2_PSRAM_VALUE(msg->buf),
					msg->size);
			}
		} else {
			int err = k_msgq_put(&disk_mem_msgq, msg, K_NO_WAIT);
			if (err != 0) {
				LOG_ERR("disk mem msgq put failed, err:%d", err);
			}
		}
	}
}

static int32_t disk_mem_ic_message_handler(ic_message_handle_info_t *handle_info, ic_message_msg_info_t* msg_info)
{
	(void)handle_info;

	disk_mem_urpc_evt_handler((uint8_t *)(msg_info->msg));

	return 0;
}

void disk_mem_urpc_init(void)
{
	ic_message_register_by_id(IC_MESSAGE_ID_DISK_MEM, disk_mem_ic_message_handler, NULL);

	LOG_INF("disk mem inited");
}

void disk_mem_urpc_notify_done(disk_mem_msg_t *msg)
{
	int err = ic_message_msg_send_by_id(IC_MESSAGE_ID_DISK_MEM, IC_MESSAGE_MSG_TYPE_CMD, (uint8_t *)msg, sizeof(disk_mem_msg_t));
	if (err != IC_MESSAGE_ERR_NONE) {
		LOG_ERR("disk mem send notify failed: %d", err);
	}
}

static void urpc_thread_handler(void *p1, void *p2, void *p3)
{
	int err;
	disk_mem_msg_t msg;
	uint32_t time;
	disk_mem_init();
	while (1) {
		err = k_msgq_get(&disk_mem_msgq, &msg, K_FOREVER);
		if (unlikely(err != 0)) {
			continue;
		}

		time = k_uptime_get_32();
		err = disk_memcpy((void *)DISK_MEM_URPC_2_PSRAM_VALUE(msg.buf),
				  (void *)((uint32_t)msg.nand_addr), msg.size);

		time = k_uptime_get_32() - time;

		msg.opcode = DISK_MEM_MSG_OPCODE_RESPONSE;
		msg.ext = !!err;

		SCB_CleanDCache_by_Addr((void *)DISK_MEM_URPC_2_PSRAM_VALUE(msg.buf), msg.size);
#if CONFIG_DISK_MEMORY_DEBUG_CRC
		uint32_t crc32 = crc32_calc(DISK_MEM_URPC_2_PSRAM_VALUE(msg.buf), msg.size, 0);
#endif

		LOG_DBG("disk memcpy done, err:%d, nand:0x%x, buf:0x%x, size:%d, time:%d ms", err,
			msg.nand_addr, DISK_MEM_URPC_2_PSRAM_VALUE(msg.buf), msg.size, time);
#if CONFIG_DISK_MEMORY_DEBUG_CRC
		LOG_INF("crc32:0x%x", crc32);
#endif
		disk_mem_urpc_notify_done(&msg);
	}
}
