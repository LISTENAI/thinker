# SPDX-License-Identifier: Apache-2.0

zephyr_library_sources_ifdef(CONFIG_DISK_MEMORY disk_mem.c disk_mem_urpc.c)
zephyr_include_directories(./)
