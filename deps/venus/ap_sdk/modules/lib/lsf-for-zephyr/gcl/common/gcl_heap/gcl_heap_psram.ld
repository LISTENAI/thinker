/*
 * SPDX-License-Identifier: Apache-2.0
 */

SECTION_PROLOGUE(gcl_psram_heap,(NOLOAD),)
{
    /*
     * For performance, gcl_psram_heap section is assumed to be 32 byte aligned and
     * a multiple of 32 bytes
     */
    . = ALIGN(32);
    __gcl_psram_start = .;
    __gcl_psram_cache_start = .;
    *(.gcl_psram_heap)
    *(".gcl_psram_heap.*")
    __gcl_psram_cache_end = .;
    . = ALIGN(32);
    __gcl_psram_nocache_start = .;
    *(.gcl_psram_heap_nocache)
    *(".gcl_psram_heap_nocache.*")
    __gcl_psram_nocache_end = .;
    . = ALIGN(32);
    __gcl_psram_end = .;
} GROUP_LINK_IN(PSRAMAP)
__gcl_psram_size = __gcl_psram_end - __gcl_psram_start;
__gcl_psram_cache_size = __gcl_psram_cache_end - __gcl_psram_cache_start;
__gcl_psram_nocache_size = __gcl_psram_nocache_end - __gcl_psram_nocache_start;
