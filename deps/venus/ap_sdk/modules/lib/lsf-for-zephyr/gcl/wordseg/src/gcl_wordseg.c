/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include "errno_gcp.h"
#include "gcl_heap.h"
#include "wordseg_gcl.h"
#include "rsa_encrypt.h"
#include "wordseg.h"
#include "wordseg_err.h"
#include "wordseg_type.h"

#include <zephyr/logging/log.h>
#include <zephyr/storage/disk_access.h>
#include <zephyr/zephyr.h>
LOG_MODULE_REGISTER(wordseg_service, CONFIG_LOG_DEFAULT_LEVEL);

#define SECTOR_SIZE   512
#define WORDSEG_DEBUG 0

#if WORDSEG_DEBUG
#define DATA_BIN_START_ADDR (0)
#define HASH_BIN_START_ADDR (4000 * SECTOR_SIZE)
#endif

#define DT_RES_ADDR(name) DT_REG_ADDR(DT_CHOSEN(name))


#if CONFIG_GCL_WORDSEG_RESOURCE
#define WORDSEG_ID	     (2)
#define WORDSEG_DATA_ADDRESS CONFIG_GCL_WORDSEG_DATA_RESOURCE_ADDRESS
#define WORDSEG_HASH_ADDRESS CONFIG_GCL_WORDSEG_HASH_RESOURCE_ADDRESS
#else
#ifdef CONFIG_GCL_WORDSEG
#if DT_NODE_EXISTS(DT_NODELABEL(res_wordseg_data_partition))
#define WORDSEG_DATA_OFFSET (DT_REG_ADDR(DT_NODELABEL(res_wordseg_data_partition)))
#define WORDSEG_HASH_OFFSET (DT_REG_ADDR(DT_NODELABEL(res_wordseg_hash_partition)))

#define F_NODE	DT_PARENT(DT_PARENT(DT_NODELABEL(res_wordseg_data_partition)))
#define F_START (DT_REG_ADDR(F_NODE))

#define NOR_FLASH_START	 (DT_REG_ADDR(DT_NODELABEL(flash0)))
#define NAND_FLASH_START (DT_REG_ADDR(DT_NODELABEL(flash1)))

#if DT_NODE_HAS_STATUS(DT_NODELABEL(flash0), okay) && (F_START == NOR_FLASH_START)
#define WORDSEG_ID	     (1)
#define WORDSEG_DATA_ADDRESS (NOR_FLASH_START + WORDSEG_DATA_OFFSET)
#define WORDSEG_HASH_ADDRESS (NOR_FLASH_START + WORDSEG_HASH_OFFSET)
#elif DT_NODE_HAS_STATUS(DT_NODELABEL(flash1), okay) && (F_START == NAND_FLASH_START)
#define WORDSEG_ID	     (2)
#define WORDSEG_DATA_ADDRESS (WORDSEG_DATA_OFFSET)
#define WORDSEG_HASH_ADDRESS (WORDSEG_HASH_OFFSET)
#elif WORDSEG_DEBUG
#define WORDSEG_ID	     (2)
#define WORDSEG_DATA_ADDRESS (DATA_BIN_START_ADDR)
#define WORDSEG_HASH_ADDRESS (HASH_BIN_START_ADDR)
#else
#define WORDSEG_ID	     (0)
#define WORDSEG_DATA_ADDRESS (0)
#define WORDSEG_HASH_ADDRESS (0)
#error "not on nor flash or nand flash"
#endif

#else /* DT_NODE_EXISTS(DT_NODELABEL(res_wordseg_data_partition)) */
#define WORDSEG_ID	     (0)
#define WORDSEG_DATA_ADDRESS (0)
#define WORDSEG_HASH_ADDRESS (0)
#error "do not exist res_wordseg_data_partition on flash or nand flash"
#endif /* DT_NODE_EXISTS(DT_NODELABEL(res_wordseg_data_partition)) */

#else /* CONFIG_GCL_ALGORITHM_WORDSEG */
#define WORDSEG_ID	     (0)
#define WORDSEG_DATA_ADDRESS (0)
#define WORDSEG_HASH_ADDRESS (0)
#endif /* CONFIG_GCL_ALGORITHM_WORDSEG */

#endif
#if WORDSEG_ID == 2
static const char *disk_pdrv = CONFIG_SDMMC_VOLUME_NAME;
#endif
static char engine_handle = '-';
static void *pEngine = NULL, *pTmpBuf = NULL;

#if WORDSEG_ID == 2
static int copy_to_psram_from_sdnand(uint32_t offset, size_t size, uint32_t res_start_sector,
				     uint8_t *dst)
{
	int start_sec = offset / SECTOR_SIZE + res_start_sector;
	int end_sec = (offset + size) / SECTOR_SIZE + res_start_sector;
	int start_off = offset % SECTOR_SIZE;
	int read_blkcnt = end_sec - start_sec + 1;

	uint8_t *read_buf = k_malloc(read_blkcnt * SECTOR_SIZE);
	__ASSERT(read_buf, "no mem: %p", read_buf);

	// printk("offset: %d, size: %d, start_sec: %d, read_blkcnt: %d, start_off: %d\n",
	//         offset, size, start_sec, read_blkcnt, start_off);

	int ret = disk_access_read(disk_pdrv, read_buf, start_sec, read_blkcnt);
	__ASSERT(ret == 0, "read sdnand failed");
	memcpy(dst, &read_buf[start_off], size);
	// printk("[%d:%s]read_buf: %p\n", __LINE__, __FUNCTION__, read_buf);
	// LOG_HEXDUMP_DBG(read_buf, sizeof(read_buf), __FUNCTION__);

	k_free(read_buf);
	return ret;
}

int copy_sdnand_to_psram(void *dst, void *src, size_t size)
{
	int offset = (int)src % SECTOR_SIZE;
	int start_sec = (int)src / SECTOR_SIZE;

	return copy_to_psram_from_sdnand(offset, size, start_sec, dst);
}
#endif

int copy_res_to_psram(void *dst, void *src, size_t size)
{

#if WORDSEG_ID == 1
	memcpy(dst, src, size);
#elif WORDSEG_ID == 2
	copy_sdnand_to_psram(dst, src, size);
#elif WORDSEG_ID == 0

#else

#endif
	return 0;
}

static int read_data_res_in_ram(void *p, int offset, int size, void *dst, int dst_size)
{
	// printk("[%d:%s] *p: %p, offset: 0x%08X, size: %5d, *dst: %08p, dst_size:%5d\n",
	//        __LINE__, __FUNCTION__, p, offset, size, dst, dst_size);
	if (NULL == p || NULL == dst || dst_size < size) {
		return TC_WSErrID_InvCal;
	}

	if (size == 0) {
		return TC_WSErr_SUCCESS;
	}
	copy_res_to_psram(dst, (void *)(WORDSEG_DATA_ADDRESS + offset), size);
	return TC_WSErr_SUCCESS;
}
static uint32_t hash_bin_offset = 0;
static int read_hash_res_call_back(void *p, int offset, int size, void *dst, int dst_size)
{
	// printk("[%d:%s] *p: %p, offset: 0x%08X, size: %5d, *dst: %08p, dst_size:%5d\n",
	//        __LINE__, __FUNCTION__, p, offset, size, dst, dst_size);

	if (NULL == p || NULL == dst || dst_size < size) {
		return TC_WSErrID_InvCal;
	}
	if (size == 0) {
		return TC_WSErr_SUCCESS;
	}

	if (offset == 0) {
		// 读取 hash.bin 文件头，记录相对偏移量
		hash_bin_offset = dst_size;
	} else {
		// 分词过程中，需要指定 hash.bin 偏移量
		offset += hash_bin_offset;
	}
	copy_res_to_psram(dst, (void *)(WORDSEG_HASH_ADDRESS + offset), size);
	return TC_WSErr_SUCCESS;
}

static int wordseg_engine_init(void **ppResidentBuf, void **ppTmpBuf, char *pHashRes,
			       const PWSCallBack pReadHashFunc, void *pDataRes,
			       const PWSCallBack pReadDataFunc)
{
	int ret = 0;
	int nResidentBufSize = 0, nTmpBufSize = 0;
	ret = wordseg_auth_init((unsigned char *)CONFIG_GCL_WORDSEG_AUTH_ADDRESS, 0, pHashRes, pReadHashFunc, pDataRes, pReadDataFunc, 
			NULL, &nResidentBufSize, NULL, &nTmpBufSize, NULL);
	// printk("[%d:%s]wordseg_auth_init ret=%d\n", __LINE__, __FUNCTION__, ret);
	if (TC_WSErrID_TellSize != ret) {
		__ASSERT(ret, "Error: wordseg_auth_init");
		return ret;
	}
	LOG_DBG("Wordseg Engine work memory: nResidentBufSize=%d, nTmpBufSize=%2.1lfKbyte(%d)\n",
		nResidentBufSize, nTmpBufSize / 1024.0, nTmpBufSize);

#if (CONFIG_GCL_HEAP_PSRAM_SIZE > 0)
	void *pResidentBuf = (void *)gcl_heap_caps_malloc(nResidentBufSize, GCL_HEAP_MALLOC_PSRAM);
	void *pTmpBuf1 = (void *)gcl_heap_caps_malloc(nTmpBufSize, GCL_HEAP_MALLOC_PSRAM);
#else
	void *pResidentBuf = (void *)k_malloc(nResidentBufSize);
	void *pTmpBuf1 = (void *)k_malloc(nTmpBufSize);
#endif
	__ASSERT(pResidentBuf,
		 "malloc failed: no memory(size: %0.3lfKByte), Maybe be a resource file bad",
		 nResidentBufSize / 1024.0);
	__ASSERT(pTmpBuf1,
		 "malloc failed: no memory(size: %0.3lfKByte), Maybe be a resource file bad",
		 nTmpBufSize / 1024.0);

// auth_process
#ifndef __REMOVE_AUTH__
	UserInfo_t user_info;
	void *auth_code = NULL;
	int len = 0;
	memset(&user_info, 0x0, sizeof(UserInfo_t));
	ret = wordseg_get_authcode(&auth_code, &len);
	// printk("[%d:%s]wordseg_get_authcode[%d]: (%s)\n" , __LINE__, __FUNCTION__, len,
	// auth_code, ret);
	process_authcode(auth_code, len, (void *)&user_info.pEncryptCode, &user_info.nSizebyte);
	ret = wordseg_auth_init((unsigned char *)CONFIG_GCL_WORDSEG_AUTH_ADDRESS, 0, pHashRes, pReadHashFunc, pDataRes, pReadDataFunc, 
		pResidentBuf, &nResidentBufSize, pTmpBuf1, &nTmpBufSize, (void *)&user_info);
#else
	ret = wordseg_auth_init((unsigned char *)CONFIG_GCL_WORDSEG_AUTH_ADDRESS, 0, pHashRes, pReadHashFunc, pDataRes, pReadDataFunc, 
		pResidentBuf, &nResidentBufSize, pTmpBuf1, &nTmpBufSize, NULL);
#endif
	if (TC_WSErr_SUCCESS != ret) {
		LOG_ERR("[%d:%s]Error: wordseg_auth_init ret=%d\n", __LINE__, __FUNCTION__, ret);
		return ret;
	}
	*ppResidentBuf = pResidentBuf;
	*ppTmpBuf = pTmpBuf1;
	return ret;
}

int wordseg_gcl_init(void)
{
	int ret = GCL_OK;

#if WORDSEG_DEBUG
	printk("[%d:%s]wordseg_hash_addr: 0x%X\n", __LINE__, __FUNCTION__, WORDSEG_HASH_ADDRESS);
	printk("[%d:%s]wordseg_data_addr: 0x%X\n", __LINE__, __FUNCTION__, WORDSEG_DATA_ADDRESS);
	printk("[%d:%s]disk_pdrv: %s\n", __LINE__, __FUNCTION__, disk_pdrv);
#endif
	ret = wordseg_engine_init(&pEngine, &pTmpBuf, &engine_handle, read_hash_res_call_back,
				  &engine_handle, read_data_res_in_ram);

	if (0 != ret) {
		LOG_ERR("[%d:%s]Error:wordseg_auth_init ret = %d\n", __LINE__, __FUNCTION__, ret);
		ret = GCL_ERR_INVALID_STATE;
	}
	return ret;
}

void wordseg_gcl_deinit(void)
{
	
#if (CONFIG_GCL_HEAP_PSRAM_SIZE > 0)
	gcl_heap_free(pEngine);
	gcl_heap_free(pTmpBuf);
#else
	k_free(pEngine);
	k_free(pTmpBuf);
#endif

	wordseg_uninit(pEngine);

}

int wordseg_gcl_process(const char *srcU8Text, int *pnResult, wordseg_token_t *ppResult)
{
	int ret = GCL_OK;
	text_attr pTextAttr[1] = {0};
	ret = wordseg_do(pEngine, srcU8Text, pnResult, ppResult, pTextAttr);

	if (0 != ret) {
		LOG_WRN("[%d:%s]WRN:wordseg_do ret = %d\n", __LINE__, __FUNCTION__, ret);
		ret = -GCL_ERR_INVALID_STATE;
	}
	return ret;
}