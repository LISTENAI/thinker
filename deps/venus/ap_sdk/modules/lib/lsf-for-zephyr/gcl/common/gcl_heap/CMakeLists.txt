# SPDX-License-Identifier: Apache-2.0

zephyr_library_sources(gcl_heap.c)
zephyr_library_include_directories(. ${ZEPHYR_BASE}/lib/os)
zephyr_linker_sources(RAM_SECTIONS gcl_heap_sram.ld)
zephyr_linker_sources(SECTIONS gcl_heap_psram.ld)
