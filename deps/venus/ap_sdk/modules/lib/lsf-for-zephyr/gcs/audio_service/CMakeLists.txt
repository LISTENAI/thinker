# SPDX-License-Identifier: Apache-2.0

zephyr_library_sources(audio_service_gcs.c)
zephyr_include_directories(include)

add_subdirectory(libmad)
zephyr_library_link_libraries(mad)
