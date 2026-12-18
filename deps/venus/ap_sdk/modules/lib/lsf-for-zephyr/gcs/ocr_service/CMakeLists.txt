# SPDX-License-Identifier: Apache-2.0

zephyr_library_sources(ocr_service_gcs.c camera_param_info.c ocr_debug_mode.c gcs_crc32.c)
zephyr_include_directories(include)
zephyr_library_include_directories(private_include)
