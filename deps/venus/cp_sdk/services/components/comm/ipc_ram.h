#pragma once

#include <stdint.h>

#define _IPC_KB(x) (x * 1024)
#define _IPC_MB(x) (x * 1024 * 1024)

#define _IPC_DRAM_ADDR_AP (0x20080000)
#define _IPC_DRAM_ADDR_CP (0x20080000)
#define _IPC_DRAM_SIZE	  _IPC_KB(320)

#define _IPC_SHMEM_ADDR_AP (0x28000000)
#define _IPC_SHMEM_ADDR_CP (0x5FE00000)
#define _IPC_SHMEM_SIZE	   _IPC_KB(768)

#define _IPC_FLASH_ADDR_AP (0x18000000)
#define _IPC_FLASH_ADDR_CP (0x68000000)
#define _IPC_FLASH_SIZE	   _IPC_MB(128)

#define _IPC_PSRAM_ADDR_AP (0x30000000)
#define _IPC_PSRAM_ADDR_CP (0x60000000)
#define _IPC_PSRAM_SIZE	   _IPC_MB(8)

#define _IPC_ADDR_OF(dev, core) _IPC_##dev##_ADDR_##core
#define _IPC_SIZE_OF(dev)	_IPC_##dev##_SIZE

#define _IPC_TO_ADDR(ptr) ((uint32_t)(ptr))

/**
 * @brief 检查内存块是否在指定设备内
 *
 * @param dev 设备
 * @param core 核心
 * @param ptr 指针
 * @param size 大小
 */
#define IPC_IS_MEM_IN(dev, core, ptr, size)                                                        \
	(_IPC_TO_ADDR(ptr) >= _IPC_ADDR_OF(dev, core) &&                                           \
	 _IPC_TO_ADDR(ptr) + size <= _IPC_ADDR_OF(dev, core) + _IPC_SIZE_OF(dev))

/**
 * @brief 检查指针是否在指定设备内
 *
 * @param dev 设备
 * @param core 核心
 * @param ptr 指针
 */
#define IPC_IS_PTR_IN(dev, core, ptr)                                                              \
	(_IPC_TO_ADDR(ptr) >= _IPC_ADDR_OF(dev, core) &&                                           \
	 _IPC_TO_ADDR(ptr) <= _IPC_ADDR_OF(dev, core) + _IPC_SIZE_OF(dev))

/**
 * @brief 将指针转换为另一个核心的指针
 *
 * @param ptr 指针
 * @param dev 设备
 * @param from_core 来源核心
 * @param to_core 目标核心
 */
#define _IPC_CONV(ptr, dev, from_core, to_core)                                                    \
	(_IPC_TO_ADDR(ptr) - _IPC_ADDR_OF(dev, from_core) + _IPC_ADDR_OF(dev, to_core))

/**
 * @brief 将指针地址从 AP 转换为 CP
 *
 * @param ptr 指针
 */
#define IPC_AP2CP(ptr)                                                                             \
	(IPC_IS_PTR_IN(SHMEM, AP, ptr)	 ? _IPC_CONV(ptr, SHMEM, AP, CP)                           \
	 : IPC_IS_PTR_IN(FLASH, AP, ptr) ? _IPC_CONV(ptr, FLASH, AP, CP)                           \
	 : IPC_IS_PTR_IN(PSRAM, AP, ptr) ? _IPC_CONV(ptr, PSRAM, AP, CP)                           \
					 : _IPC_TO_ADDR(ptr))

/**
 * @brief 将指针地址从 CP 转换为 AP
 *
 * @param ptr 指针
 */
#define IPC_CP2AP(ptr)                                                                             \
	(IPC_IS_PTR_IN(SHMEM, CP, ptr)	 ? _IPC_CONV(ptr, SHMEM, CP, AP)                           \
	 : IPC_IS_PTR_IN(FLASH, CP, ptr) ? _IPC_CONV(ptr, FLASH, CP, AP)                           \
	 : IPC_IS_PTR_IN(PSRAM, CP, ptr) ? _IPC_CONV(ptr, PSRAM, CP, AP)                           \
					 : _IPC_TO_ADDR(ptr))
