#pragma once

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

#define CP2AP_ADDRESS(addr)                                                                        \
	(IS_IN_PSRAM_CP(addr)                                                                      \
		 ? ((uint32_t)addr - 0x30000000)                                                   \
		 : (IS_IN_FLASH_CP(addr)                                                           \
			    ? ((uint32_t)addr - 0x50000000)                                        \
			    : (IS_IN_RAM_CP(addr) ? ((uint32_t)addr - 0x20000000) : (addr))))
