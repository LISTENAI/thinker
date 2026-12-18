# SPDX-License-Identifier: Apache-2.0

zephyr_library_named(components)

zephyr_library_sources(
    boot_cp/boot_cp.c
)

zephyr_include_directories(
    boot_cp
)

add_subdirectory(./version)
add_subdirectory(app_res)
