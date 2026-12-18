# SPDX-License-Identifier: Apache-2.0

zephyr_library_sources(xtts_gcl.c xtts_stream.c)
zephyr_include_directories(include)
zephyr_library_include_directories(private_include)
zephyr_library_link_libraries(urpc lsf_client)
