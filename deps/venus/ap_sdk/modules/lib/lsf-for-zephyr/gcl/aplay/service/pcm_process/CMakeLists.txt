# SPDX-License-Identifier: Apache-2.0

add_library(pcm_process STATIC)

target_sources(pcm_process PRIVATE
                amplifier.c
                pcm_mixer.c
                pcm_resample.c
                play_ring_buffer.c
                volume.c
        )

zephyr_include_directories(./)
target_include_directories(pcm_process PUBLIC .)

target_link_libraries(pcm_process PRIVATE kernel SpeexDSP)
