#include <stdint.h>
#include <string.h>
#include "disk_mem.h"
#include "ic_message.h"
#include "venus_log.h"
#include "urpc_api.h"
#include "cache.h"

#include <xtensa/xos.h>
#include <xtensa/hal.h>
#include <xtensa/core-macros.h>
#include <xtensa/config/core.h>
#include <xtensa/tie/xt_debug.h>

#define DISK_MEM_CALLBACK_COUNT 10

#define DISK_MEM_PSRAM_BASE (0x60000000)
#define DISK_MEM_PSRAM_2_URPC_VALUE(addr) ((addr) - DISK_MEM_PSRAM_BASE)
#define DISK_MEM_URPC_2_PSRAM_VALUE(addr) ((addr) + DISK_MEM_PSRAM_BASE)

typedef struct disk_mem_urpc_msg {
	uint32_t opcode : 1; /* 0: request, 1:responese */
	uint32_t ext : 1; /* 0: ok, 1:err for responese, 0: normal 1: immediately of request*/
	uint32_t nand_addr : 30; /* max support 1024M */
	uint32_t buf : 24; /* max support 16M */
	uint32_t size : 24; /* max support 16M */
} __attribute__((packed)) disk_mem_urpc_msg_t;

typedef struct callback_info {
	uint32_t nand;
	uint32_t size;
	disk_mem_callback_t cb;
	void *datas;
} callback_info_t;

#define INVALID_NAND_ADDR (0xFFFFFFFF)

typedef struct disk_mem_msgq_item {
	disk_mem_urpc_msg_t msg;
} __attribute__((aligned(4))) disk_mem_msgq_item_t;

static callback_info_t callbacks[DISK_MEM_CALLBACK_COUNT] = { 0 };
static callback_info_t callbacks_break[DISK_MEM_CALLBACK_COUNT] = { 0 };
XOS_MSGQ_ALLOC(disk_mem_msgq, DISK_MEM_CALLBACK_COUNT, sizeof(disk_mem_msgq_item_t));

static XosThread disk_mem_thread_handle;
static __attribute__((aligned(4))) uint8_t disk_mem_thread_stack[XCHAL_TOTAL_SA_SIZE + 0x600];

int32_t disk_mem_handler(ic_message_handle_info_t *header, ic_message_msg_info_t* body)
{
	uint8_t *frame = (uint8_t *)body->msg;
	disk_mem_msgq_item_t item;
	/* urpc payload size is 10 byte */
	memcpy(&item.msg, &frame[0], 10);
	xos_msgq_put(disk_mem_msgq, (uint32_t *)&item);

	return 0;
}

int32_t disk_mem_thread(void * arg, int32_t wake_value)
{
	disk_mem_msgq_item_t item;
	uint8_t i;
	callback_info_t *cb_info = NULL;
	while (1) {
		xos_msgq_get(disk_mem_msgq, (uint32_t *)&item);
		CLOGD("disk mem request done, err:%d, buf:0x%x, nand:0x%x, size:%d", item.msg.ext,
		      item.msg.buf, item.msg.nand_addr, item.msg.size);

		cb_info = (item.msg.ext == 1) ? callbacks_break : callbacks;

		for (i = 0; i < DISK_MEM_CALLBACK_COUNT; i++) {
			if (cb_info[i].size == item.msg.size) {
				if (cb_info[i].cb != NULL) {
					disk_mem_msg_t msg = { 0 };
					msg.buf = DISK_MEM_URPC_2_PSRAM_VALUE(item.msg.buf);
					msg.err = item.msg.ext;
					msg.nand_addr = item.msg.nand_addr;
					msg.size = item.msg.size;
					msg.opcode = item.msg.opcode;

					dcache_invalidate_range(msg.buf, msg.buf + msg.size);
#if DISK_MEM_TEST_RUNTIME_CRC == 1
					crc32_init(0);
					uint32_t crc = crc32_calc(msg.buf, msg.size, 0);
					CLOGI("buf:%x, size:%d, crc value:%x", msg.buf, msg.size,
					      crc);
#endif
					cb_info[i].cb(&msg, cb_info[i].datas);
				}

				uint32_t ps = xos_disable_interrupts();
				cb_info[i].nand = INVALID_NAND_ADDR;
				cb_info[i].cb = 0;
				cb_info[i].size = 0;
				xos_restore_interrupts(ps);

				break;
			}
		}
	}
}

int32_t disk_mem_init(void)
{
	int err;
	err = ic_message_register_by_id(IC_MESSAGE_ID_DISK_MEM, disk_mem_handler,NULL);
	if (err != 0) {
		tfp_printf("disk mem service register failed, err:%d\r\n", err);
		return err;
	}

	err = xos_msgq_create(disk_mem_msgq, DISK_MEM_CALLBACK_COUNT, sizeof(disk_mem_msgq_item_t),
			      XOS_MSGQ_WAIT_PRIORITY);
	if (err != 0) {
		tfp_printf("disk mem create msgq failed, err:%d, size:%d\r\n", err,
			   sizeof(disk_mem_msgq_item_t));
		return err;
	}

	err = xos_thread_create(&disk_mem_thread_handle, 0, disk_mem_thread, 0, "disk_mem",
				disk_mem_thread_stack, sizeof(disk_mem_thread_stack), 15, NULL, 0);
	if (err != 0) {
		tfp_printf("disk mem create task failed, err:%d\r\n", err);
		return err;
	}

	uint32_t i;
	for (i = 0; i < DISK_MEM_CALLBACK_COUNT; i++) {
		callbacks[i].nand = INVALID_NAND_ADDR;
		callbacks[i].cb = 0;
	}

#if DISK_MEM_TEST == 1
	extern void disk_mem_request_run(void);
	disk_mem_request_run();
#endif

	return 0;
}

int32_t disk_mem_request(disk_mem_msg_t *msg, disk_mem_callback_t cb, void *user_data)
{
	uint8_t i = 0;
	int err;

	if (msg == NULL || msg->nand_addr == INVALID_NAND_ADDR) {
		return -1;
	}

	if (msg->size > (16 * 1024 * 1024)) {
		return -2;
	}

	if (DISK_MEM_PSRAM_2_URPC_VALUE(msg->buf) > (16 * 1024 * 1024)) {
		return -3;
	}

	if (msg->nand_addr > (1024 * 1024 * 1024)) {
		return -4;
	}

	if (msg->reserved & DISK_MEM_RESERVED_FLAG_IMMEDIATELY) {
		/* clear all callbacks */
		for (i = 0; i < DISK_MEM_CALLBACK_COUNT; i++) {
			uint32_t ps = xos_disable_interrupts();
			callbacks[i].nand = INVALID_NAND_ADDR;
			callbacks[i].size = 0;
			callbacks[i].cb = 0;
			callbacks[i].datas;
			xos_restore_interrupts(ps);
		}
	}

	if(msg->buf != 0x60000000){
		for (i = 0; i < DISK_MEM_CALLBACK_COUNT; i++) {
			if (callbacks[i].size == 0 || callbacks[i].size == msg->size) {
				uint32_t ps = xos_disable_interrupts();
				callbacks[i].nand = msg->nand_addr;
				callbacks[i].cb = cb;
				callbacks[i].datas = user_data;
				callbacks[i].size = msg->size;
				xos_restore_interrupts(ps);
				break;
			}
		}

		if (i >= DISK_MEM_CALLBACK_COUNT) {
			/* no more free space */
			return -5;
		}
	} else {
		for (i = 0; i < DISK_MEM_CALLBACK_COUNT; i++) {
			if (callbacks_break[i].size == 0 || callbacks_break[i].size == msg->size) {
				uint32_t ps = xos_disable_interrupts();
				callbacks_break[i].nand = msg->nand_addr;
				callbacks_break[i].cb = cb;
				callbacks_break[i].datas = user_data;
				callbacks_break[i].size = msg->size;
				xos_restore_interrupts(ps);


				break;
			}
		}
	}

	disk_mem_urpc_msg_t urpc_msg = { 0 };

	urpc_msg.buf = DISK_MEM_PSRAM_2_URPC_VALUE(msg->buf);
	urpc_msg.ext = msg->reserved & DISK_MEM_RESERVED_FLAG_IMMEDIATELY;
	urpc_msg.opcode = 0;
	urpc_msg.nand_addr = msg->nand_addr;
	urpc_msg.size = msg->size;

	/* Ensure that the address is cleared from the cache */
	dcache_clean_range((unsigned long)msg->buf, (unsigned long)(msg->buf + msg->size));
	CLOGD("disk mem request, buf:0x%x, nand:0x%x, size:%d", urpc_msg.buf, urpc_msg.nand_addr, urpc_msg.size);

	/* send msg to ap */
	err = ic_message_msg_send_by_id(IC_MESSAGE_ID_DISK_MEM, IC_MESSAGE_MSG_TYPE_EVT,
				       (uint8_t *)&urpc_msg, sizeof(disk_mem_urpc_msg_t));
	if (err != 0) {
		tfp_printf("disk mem request failed: %d\r\n", err);
		return err;
	}

	return 0;
}

int32_t disk_mem_read_request(void *dst, void *src, uint32_t size, disk_mem_callback_t cb,
			      void *user_data)
{
	disk_mem_msg_t msg = {
		.buf = (uint32_t)dst,
		.size = size,
		.opcode = 0,
		.nand_addr = (uint32_t)src,
	};

	return disk_mem_request(&msg, cb, user_data);
}

int32_t disk_mem_clear_request(disk_mem_callback_t cb, void *user_data)
{
	disk_mem_msg_t msg = {
		.buf = (uint32_t)0x60000000, /*  */
		.size = 0,
		.opcode = 0,
		.reserved = DISK_MEM_RESERVED_FLAG_IMMEDIATELY,
		.nand_addr = 0,
	};

	return disk_mem_request(&msg, cb, user_data);
}

int32_t disk_mem_read_request_stop_by_size(disk_mem_callback_t cb, void *user_data, uint32_t size)
{
	disk_mem_msg_t msg = {
		.buf = (uint32_t)0x60000000, /*  */
		.size = size,
		.opcode = 0,
		.reserved = 0,
		.nand_addr = 0,
	};

	return disk_mem_request(&msg, cb, user_data);
}
