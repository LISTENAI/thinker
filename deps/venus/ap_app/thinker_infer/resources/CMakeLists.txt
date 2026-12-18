# Copyright (c) 2023 Anhui Listenai Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

if(CONFIG_GCL_COMP_RES)
  target_sources(app PRIVATE resource_load.c)
  target_include_directories(app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif() # CONFIG_GCL_COMP_RES

if(CONFIG_APPLICATION_PACK_IMAGES)
  set(gen_dir ${ZEPHYR_BINARY_DIR}/include/generated)

  generate_inc_file_for_target(
    app
    ${CMAKE_CURRENT_SOURCE_DIR}/venus_cp.bin
    ${gen_dir}/venus_cp.inc
  )

  generate_inc_file_for_target(
    app
    ${CMAKE_CURRENT_SOURCE_DIR}/images/model.bin
    ${gen_dir}/thinker_model.inc
  )

  zephyr_linker_sources(SECTIONS images.ld)
  target_sources(app PRIVATE images.c)
endif() # CONFIG_APPLICATION_PACK_IMAGES
