/*
 * SPDX-License-Identifier: Apache-2.0
 */

SECTION_PROLOGUE(gcl_sram_heap,(NOLOAD),)
{
    /*
     * For performance, gcl_sram_heap section is assumed to be 32 byte aligned and
     * a multiple of 32 bytes
     */
    . = ALIGN(32);
    __gcl_sram_start = .;
    __gcl_sram_cache_start = .;
    *(.gcl_sram_heap)
    *(".gcl_sram_heap.*")
    __gcl_sram_cache_end = .;
    . = ALIGN(32);
    __gcl_sram_nocache_start = .;
    *(.gcl_sram_heap_nocache)
    *(".gcl_sram_heap_nocache.*")
    __gcl_sram_nocache_end = .;
    . = ALIGN(32);
    __gcl_sram_end = .;
} GROUP_LINK_IN(RAMABLE_REGION)
__gcl_sram_size = __gcl_sram_end - __gcl_sram_start;
__gcl_sram_cache_size = __gcl_sram_cache_end - __gcl_sram_cache_start;
__gcl_sram_nocache_size = __gcl_sram_nocache_end - __gcl_sram_nocache_start;
