# SPDX-License-Identifier: Apache-2.0

zephyr_library_sources(audio_play.c)
zephyr_library_sources(task_play.c)
zephyr_library_include_directories(../private_include)
zephyr_library_include_directories(../private_include/speex)
add_subdirectory(third-party/speexdsp)
add_subdirectory(./pcm_process)
zephyr_library_include_directories(../private_include/third-party/speexdsp/speex)
zephyr_library_include_directories(../private_include/third-party/libmad)

zephyr_library_link_libraries(pcm_process SpeexDSP)
