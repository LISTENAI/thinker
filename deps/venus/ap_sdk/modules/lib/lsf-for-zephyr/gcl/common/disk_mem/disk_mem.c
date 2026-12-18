#include "stdint.h"
#include "disk_mem.h"
#include <zephyr/device.h>
#include <zephyr/drivers/dma.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/storage/disk_access.h>

LOG_MODULE_REGISTER(disk_mem);

#define DISK_MEM_CACHE_MEM_BLOCK_SIZE CONFIG_DISK_MEMORY_SRAM_CACHE_SIZE
#define DISK_MEM_CACHE_MEM_BLOCK_CNT  CONFIG_DISK_MEMORY_SRAM_CACHE_COUNT
#define DISK_MEM_DMA_CHANNEL	      CONFIG_DISK_MEMORY_DMA_CHANNEL
#define DISK_MEM_DMA_LABEL	      CONFIG_DISK_MEMORY_DMA_NAME

typedef struct disk_mem_context {
	const struct device *dma;
	const void *disk_drv;
	uint32_t sec_cnt;
	uint32_t sec_size;
	struct k_mutex *lock;
	struct k_queue *queue_disk2sram;
} disk_mem_context_t;

typedef struct fifo_item {
	void *reserved;
	uint8_t *buffer;
	uint32_t size;
	uint8_t *dst;
} fifo_item_t;

static uint8_t disk_mem_cache[DISK_MEM_CACHE_MEM_BLOCK_SIZE * DISK_MEM_CACHE_MEM_BLOCK_CNT]
	__attribute__((aligned(32))) = {0};
static fifo_item_t fifo_items[DISK_MEM_CACHE_MEM_BLOCK_CNT] = {0};

static disk_mem_context_t disk_mem_ctx = {0};
static uint32_t curr_operation_size = 0;
K_MUTEX_DEFINE(disk_mem_lock);
K_FIFO_DEFINE(disk_queue_disk2sram);
K_SEM_DEFINE(disk_break_sem, 0, 1);

static void dma_callback(const struct device *dev, void *user_data, uint32_t channel, int status)
{
	if (status == 0 && channel == DISK_MEM_DMA_CHANNEL) {
		fifo_item_t *item = user_data;
		k_fifo_put(&disk_queue_disk2sram, item);
	} else {
		LOG_ERR("dma callback failed: %d, ch: %d", status, channel);
	}
}

int32_t disk_mem_dma_copy(fifo_item_t *item)
{
	/* start dma to copy datas */
	struct dma_block_config block_config = {
		.source_address = (uint32_t)item->buffer,
		.dest_address = (uint32_t)item->dst,
		.block_size = item->size,
		.dest_addr_adj = DMA_ADDR_ADJ_INCREMENT,
		.source_addr_adj = DMA_ADDR_ADJ_INCREMENT,
	};

	struct dma_config dma_cfg = {
		.channel_direction = MEMORY_TO_MEMORY,
		.dma_callback = dma_callback,
		.user_data = item,
		.block_count = 1,
		.head_block = &block_config,
		.source_data_size = 4,
		.dest_data_size = 4,
		.channel_priority = 1,
		.source_burst_length = 4,
		.dest_burst_length = 4,
	};

	int err = dma_config(disk_mem_ctx.dma, DISK_MEM_DMA_CHANNEL, &dma_cfg);
	if (err != 0) {
		LOG_ERR("dma config failed: %d", err);
		return err;
	}

	err = dma_start(disk_mem_ctx.dma, DISK_MEM_DMA_CHANNEL);
	if (err != 0) {
		LOG_ERR("dma start failed: %d", err);
		return err;
	}

	return 0;
}

int disk_mem_init(void)
{
	int err;
	uint32_t i;

	disk_mem_ctx.disk_drv = CONFIG_SDMMC_VOLUME_NAME;

	/* TODO: device label */
	disk_mem_ctx.dma = DEVICE_DT_GET(DT_NODELABEL(dma0));
	disk_mem_ctx.lock = &disk_mem_lock;

	for (i = 0; i < DISK_MEM_CACHE_MEM_BLOCK_CNT; i++) {
		fifo_items[i].buffer = &disk_mem_cache[i * DISK_MEM_CACHE_MEM_BLOCK_SIZE];
		fifo_items[i].size = DISK_MEM_CACHE_MEM_BLOCK_SIZE;
		k_fifo_put(&disk_queue_disk2sram, &fifo_items[i]);
	}

	if (!device_is_ready(disk_mem_ctx.dma)) {
		LOG_ERR("dma device not ready");
		return -ENODEV;
	}

	err = disk_access_init(disk_mem_ctx.disk_drv);
	if (err != 0) {
		LOG_ERR("disk access init failed: %d", err);
		return err;
	}

	err = disk_access_status(disk_mem_ctx.disk_drv);
	if (err != 0) {
		LOG_ERR("disk access status failed: %d", err);
		return err;
	}

	err = disk_access_ioctl(disk_mem_ctx.disk_drv, DISK_IOCTL_GET_SECTOR_COUNT,
				&disk_mem_ctx.sec_cnt);
	if (err != 0) {
		LOG_ERR("disk access ioctl failed: %d", err);
		return err;
	}

	err = disk_access_ioctl(disk_mem_ctx.disk_drv, DISK_IOCTL_GET_SECTOR_SIZE,
				&disk_mem_ctx.sec_size);
	if (err != 0) {
		LOG_ERR("disk access ioctl failed: %d", err);
		return err;
	}

	LOG_INF("disk init succeeded, sector count:%d, sector size:%d", disk_mem_ctx.sec_cnt,
		disk_mem_ctx.sec_size);

	return 0;
}

#define DISK_MEM2SEC(addr, sec_size) ((addr) / (sec_size))

void disk_mem_break_current_operate(uint32_t target)
{
	if (curr_operation_size == target || target == DISK_MEM_BREAK_ANY_ONE) {
		k_sem_give(&disk_break_sem);
	}
}

static bool disk_mem_need_to_break(void)
{
	return k_sem_take(&disk_break_sem, K_NO_WAIT) == 0;
}

int disk_memcpy(void *dst, void *src, uint32_t size)
{
	int err;
	uint32_t sec_num = 0;
	uint32_t sec = 0;
	void *p_dst = dst;
	void *p_src = dst;
	
	uint32_t s_size = size;
	uint8_t breaked = 0;
	k_mutex_lock(disk_mem_ctx.lock, K_FOREVER);
	curr_operation_size = size;
	k_sem_reset(&disk_break_sem);
	fifo_item_t *item = NULL;

	if ((((uint32_t)src) & (disk_mem_ctx.sec_size - 1)) > 0) {
		item = k_fifo_get(&disk_queue_disk2sram, K_FOREVER);

		/* nand address is not aligned with sector size */
		sec = DISK_MEM2SEC((uint32_t)src, disk_mem_ctx.sec_size);
		sec_num = 1;

		err = disk_access_read(disk_mem_ctx.disk_drv, item->buffer, sec, sec_num);
		if (err != 0) {
			LOG_ERR("disk read failed: %d", err);
			k_fifo_put(&disk_queue_disk2sram, item);
			k_mutex_unlock(disk_mem_ctx.lock);
			return DISK_MEM_ERR_ACCESS_FAILED;
		}

		uint32_t copy_size =
			disk_mem_ctx.sec_size - (((uint32_t)src) & (disk_mem_ctx.sec_size - 1));
		/* no need to use DMA for data copying */
		memcpy(dst, item->buffer + (((uint32_t)src) & (disk_mem_ctx.sec_size - 1)),
		       copy_size <= size ? copy_size : size);
		k_fifo_put(&disk_queue_disk2sram, item);

		if (size <= copy_size) {
			/* datas read done */
			goto dis_mem_done;
		}

		src = (char*)src + copy_size;
		dst = (char*)dst + copy_size;
		size -= copy_size;
	}

	uint32_t loop = size / DISK_MEM_CACHE_MEM_BLOCK_SIZE;
	uint32_t remain = size % DISK_MEM_CACHE_MEM_BLOCK_SIZE;

	item = k_fifo_get(&disk_queue_disk2sram, K_FOREVER);

	/* nand address aligned with sector size now */
	while (loop--) {
		/* is high prio msg received or not */
		if (disk_mem_need_to_break()) {
			breaked = 1;
			k_fifo_put(&disk_queue_disk2sram, item);
			goto disk_mem_break;
		}

		sec = DISK_MEM2SEC((uint32_t)src, disk_mem_ctx.sec_size);
		sec_num = DISK_MEM_CACHE_MEM_BLOCK_SIZE / disk_mem_ctx.sec_size;

		LOG_DBG("sec:%d, sec_num:%d", sec, sec_num);
	
		/* read datas from disk */
		err = disk_access_read(disk_mem_ctx.disk_drv, item->buffer, sec, sec_num);
		if (err != 0) {
			LOG_ERR("disk read failed: %d", err);
			k_fifo_put(&disk_queue_disk2sram, item);
			k_mutex_unlock(disk_mem_ctx.lock);
			return DISK_MEM_ERR_ACCESS_FAILED;
		}

		/* put mem to queut to start next dma cpy */
		SCB_CleanDCache_by_Addr(item->buffer, item->size);
		item->size = sec_num * disk_mem_ctx.sec_size;
		item->dst = dst;

		/* wait dma cpy done */
		fifo_item_t *item_next = k_fifo_get(&disk_queue_disk2sram, K_FOREVER);

		err = disk_mem_dma_copy(item);
		if (err != 0) {
			k_fifo_put(&disk_queue_disk2sram, item);
			k_mutex_unlock(disk_mem_ctx.lock);
			return DISK_MEM_ERR_DMA_FAILED;
		}

		item = item_next;

		/* update for next loop */
		size -= sec_num * disk_mem_ctx.sec_size;
		dst = (char*)dst + sec_num * disk_mem_ctx.sec_size;
		src = (char*)src + sec_num * disk_mem_ctx.sec_size;
	}

	/**
	 * item is always valid here
	`* continue to read remain datas
	 */
	if (remain > 0) {
		if (disk_mem_need_to_break()) {
			breaked = 1;
			k_fifo_put(&disk_queue_disk2sram, item);
			goto disk_mem_break;
		}

		sec = DISK_MEM2SEC((uint32_t)src, disk_mem_ctx.sec_size);
		sec_num = remain / disk_mem_ctx.sec_size;

		/* maybe need to read more sector */
		sec_num += (remain % disk_mem_ctx.sec_size != 0) ? 1 : 0;
		LOG_DBG("remain:%d, sec:%d, sec_num:%d, src:%p", remain, sec, sec_num, src);
		err = disk_access_read(disk_mem_ctx.disk_drv, item->buffer, sec, sec_num);
		if (err != 0) {
			LOG_ERR("disk read failed: %d", err);
			k_fifo_put(&disk_queue_disk2sram, item);
			k_mutex_unlock(disk_mem_ctx.lock);
			return DISK_MEM_ERR_ACCESS_FAILED;
		}

		SCB_CleanDCache_by_Addr(item->buffer, remain);
		/* make sure size is aligned with 4 byte */
		uint32_t s = ROUND_DOWN(remain, 4);
		item->size = s;
		item->dst = dst;

		if (item->size > 0) {
			/* wait dma cpy done */
			fifo_item_t *item_next = k_fifo_get(&disk_queue_disk2sram, K_FOREVER);
			err = disk_mem_dma_copy(item);
			if (err != 0) {
				k_fifo_put(&disk_queue_disk2sram, item);
				k_fifo_put(&disk_queue_disk2sram, item_next);
				k_mutex_unlock(disk_mem_ctx.lock);
				return DISK_MEM_ERR_DMA_FAILED;
			}
			k_fifo_put(&disk_queue_disk2sram, item_next);
		} else {
			k_fifo_put(&disk_queue_disk2sram, item);
		}

		uint8_t c = remain & 0x03;
		if (c > 0) {
			memcpy((char*)dst + s, item->buffer + s, c);
		}
	} else {
		k_fifo_put(&disk_queue_disk2sram, item);
	}

disk_mem_break:
	if (breaked) {
		LOG_WRN("Disk memory read stopped abnormally, dst:%p, src:%p, size:%d", p_dst, p_src, s_size);
	}
	/* have to wait for dma copy complete here */
	fifo_item_t *items[DISK_MEM_CACHE_MEM_BLOCK_CNT];
	uint8_t i;
	for (i = 0; i < DISK_MEM_CACHE_MEM_BLOCK_CNT; i++) {
		items[i] = k_fifo_get(&disk_queue_disk2sram, K_FOREVER);
	}

	for (i = 0; i < DISK_MEM_CACHE_MEM_BLOCK_CNT; i++) {
		k_fifo_put(&disk_queue_disk2sram, items[i]);
	}

dis_mem_done:
	/* flush cache now */
	SCB_InvalidateDCache_by_Addr(p_dst, s_size);
	k_mutex_unlock(disk_mem_ctx.lock);

	return breaked ? DISK_MEM_ERR_BREAKED : DISK_MEM_ERR_NONE;
}
