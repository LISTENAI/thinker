#include "stdint.h"
#include "disk_mem.h"
#include "venus_log.h"

#if DISK_MEM_TEST == 1

#include "crc32.h"
static uint8_t test_buf[1024 * 1024 * DISK_MEM_TEST_PSRAM_MAX_SIZE_MB]
	__attribute__((aligned(32))) = { 0 };
static XosSem sem;

static void disk_mem_callback(disk_mem_msg_t *msg, void *datas)
{
	uint32_t time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles()) - ((uint32_t)datas);

	CLOGI("disk mem request done, err:%d, nand:0x%x, buf:0x%x, size:%d, cost time:%d ms\r\n",
	      msg->err, msg->nand_addr, msg->buf, msg->size, time);
}

static void disk_mem_test_single_callback(disk_mem_msg_t *msg, void *datas)
{
	uint32_t time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles()) - ((uint32_t)datas);
	CLOGI("disk mem single request done, err:%d, nand:0x%x, buf:0x%x, size:%d, cost time:%d ms\r\n",
	      msg->err, msg->nand_addr, msg->buf, msg->size, time);
	xos_sem_put(&sem);
}

static void disk_mem_request_test_single(void)
{
	xos_sem_create(&sem, XOS_SEM_WAIT_PRIORITY, 0);

	uint8_t i;

	for (i = 1; i <= sizeof(test_buf) / (1024 * 1024); i++) {
		disk_mem_msg_t msg = {
			.buf = test_buf,
			.size = i * 1024 * 1024,
			.opcode = 0,
			.err = 0,
			.nand_addr = 0,
		};

		uint32_t time;
		time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
		int err = disk_mem_request(&msg, disk_mem_test_single_callback, (void *)time);
		if (err != 0) {
			tfp_printf("disk mem request failed\r\n");
		}
		xos_sem_get(&sem);
	}
}

static void disk_mem_request_test_multi(void)
{
	uint8_t i;

	for (i = 0; i < sizeof(test_buf) / (1024 * 1024); i++) {
		disk_mem_msg_t msg = {
			.buf = &test_buf[i * 1024 * 1024],
			.size = 1 * 1024 * 1024,
			.opcode = 0,
			.err = 0,
			.nand_addr = i * 1024 * 1024,
		};

		uint32_t time;
		time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
		int err = disk_mem_request(&msg, disk_mem_callback, (void *)time);
		if (err != 0) {
			tfp_printf("disk mem request failed\r\n");
		}
	}
}

static void disk_mem_request_test_sector_none_aligned(void)
{
	disk_mem_msg_t msg = {
		.buf = test_buf,
		.size = 16,
		.opcode = 0,
		.err = 0,
		.nand_addr = 0x11,
	};

	uint32_t time;
	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	int err = disk_mem_request(&msg, disk_mem_callback, (void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}
}

static void disk_mem_request_test_size_none_4_bytes_aligned(void)
{
	disk_mem_msg_t msg = {
		.buf = test_buf,
		.size = 19,
		.opcode = 0,
		.err = 0,
		.nand_addr = 0x11,
	};

	uint32_t time;
	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	int err = disk_mem_request(&msg, disk_mem_callback, (void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}
}

static void disk_mem_request_immediately(void)
{
	disk_mem_msg_t msg = {
		.buf = test_buf,
		.size = 6 * 1024 *1024,
		.opcode = 0,
		.err = 0,
		.nand_addr = 0,
		.reserved = 0,
	};

	uint32_t time;
	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	int err = disk_mem_request(&msg, disk_mem_callback, (void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}
	msg.size = 5 * 1024 *1024;
	msg.reserved = DISK_MEM_RESERVED_FLAG_IMMEDIATELY;

	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	err = disk_mem_request(&msg, disk_mem_callback, (void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}

	msg.size = 6 * 1024 *1024;
	msg.reserved = 0;

	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	err = disk_mem_request(&msg, disk_mem_callback, (void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}
}

static void disk_mem_request_read_stop_read(void)
{
	uint32_t time;
	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	int err = disk_mem_read_request(test_buf, 0, 6 * 1024 * 1024, disk_mem_callback,
					(void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}

	disk_mem_clear_request(NULL, 0);

	time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
	err = disk_mem_read_request(test_buf, 0, 6 * 1024 * 1024, disk_mem_callback, (void *)time);
	if (err != 0) {
		tfp_printf("disk mem request failed\r\n");
	}
}

static void disk_mem_request_stop_by_size(void)
{
	uint8_t i;
	for (i = 1; i <= sizeof(test_buf) / (1024 * 1024); i++) {
		uint32_t time;
		time = (uint32_t)xos_cycles_to_msecs(xos_get_system_cycles());
		int err = disk_mem_read_request(test_buf, 0, i * 1024 * 1024, disk_mem_callback, (void *)time);
		if (err != 0) {
			tfp_printf("disk mem request failed\r\n");
		}
	}

	/* send msg to stop target msg */
	disk_mem_read_request_stop_by_size(NULL, NULL, 3 * 1024 * 1024);
}

void disk_mem_request_run(void)
{
	disk_mem_request_test_single();
	disk_mem_request_test_multi();
	disk_mem_request_test_sector_none_aligned();
	disk_mem_request_test_size_none_4_bytes_aligned();
	disk_mem_request_immediately();
	disk_mem_request_read_stop_read();
	disk_mem_request_stop_by_size();
}

#endif
