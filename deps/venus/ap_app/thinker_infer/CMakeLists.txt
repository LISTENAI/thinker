# Copyright (c) 2023 Anhui Listenai Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20.0)

# VENUS_AP_DEPS points at the Venus AP dependency root (thinker/deps/venus):
# it supplies ap_sdk (Zephyr/CSK SDK), ap_components (boot_cp/app_res/version)
# and ap_boards (board snippet root).
set(VENUS_AP_DEPS "" CACHE PATH "Venus AP dependency root (deps/venus)")
if(NOT VENUS_AP_DEPS)
  message(FATAL_ERROR "VENUS_AP_DEPS is not set; pass -DVENUS_AP_DEPS=<thinker>/deps/venus")
endif()

set(SDK_ROOT_PATH   ${VENUS_AP_DEPS}/ap_sdk)
set(BOARD_ROOT      ${VENUS_AP_DEPS}/ap_boards)
set(SNIPPET_ROOT    ${VENUS_AP_DEPS}/ap_boards)

list(APPEND ZEPHYR_EXTRA_MODULES ${VENUS_AP_DEPS}/ap_components)

set(THINKER_MODEL_PATH ${CMAKE_CURRENT_SOURCE_DIR}/resources/images/model.bin)
set(THINKER_MODEL_OFFSET 0x00300000)
set(THINKER_MODEL_LIMIT 0x00F00000)

if(NOT EXISTS ${THINKER_MODEL_PATH})
  message(FATAL_ERROR "Thinker model not found: ${THINKER_MODEL_PATH}")
endif()

file(SIZE ${THINKER_MODEL_PATH} THINKER_MODEL_SIZE)
math(EXPR THINKER_MODEL_MAX_SIZE "${THINKER_MODEL_LIMIT} - ${THINKER_MODEL_OFFSET}")

if(THINKER_MODEL_SIZE EQUAL 0)
  message(FATAL_ERROR "Thinker model is empty: ${THINKER_MODEL_PATH}")
endif()

if(THINKER_MODEL_SIZE GREATER THINKER_MODEL_MAX_SIZE)
  message(FATAL_ERROR
    "Thinker model size ${THINKER_MODEL_SIZE} exceeds partition capacity ${THINKER_MODEL_MAX_SIZE}")
endif()

set(THINKER_MODEL_OVERLAY ${CMAKE_BINARY_DIR}/thinker_model_size.overlay)
file(WRITE ${THINKER_MODEL_OVERLAY}
  "&res_thinker_model_partition {\n  reg = <${THINKER_MODEL_OFFSET} ${THINKER_MODEL_SIZE}>;\n};\n")
list(APPEND EXTRA_DTC_OVERLAY_FILE ${THINKER_MODEL_OVERLAY})
message(STATUS "Thinker model size: ${THINKER_MODEL_SIZE} bytes")

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(thinker_infer)

target_sources(app PRIVATE
  src/main.c
  src/thinker_infer.c
)

set(THINKER_INPUT_SIZE 3072 CACHE STRING "Total Thinker input data size in bytes")
set(THINKER_INPUT_COUNT 1 CACHE STRING "Thinker input tensor count")
set(THINKER_INPUT_SIZES "${THINKER_INPUT_SIZE}" CACHE STRING "Comma-separated Thinker input sizes")
set(THINKER_DYNAMIC_SHAPE 0 CACHE STRING "Enable Thinker dynamic shape update")
set(THINKER_INPUT_DTYPES "0" CACHE STRING "Comma-separated dynamic input dtypes")
set(THINKER_INPUT_NDIMS "0" CACHE STRING "Comma-separated dynamic input ranks")
set(THINKER_INPUT_SHAPES "0" CACHE STRING "Flattened dynamic input shapes, seven dimensions per input")

string(REPLACE "," ";" THINKER_INPUT_SIZE_LIST "${THINKER_INPUT_SIZES}")
string(JOIN "," THINKER_INPUT_SIZE_INITIALIZER ${THINKER_INPUT_SIZE_LIST})
string(REPLACE "," ";" THINKER_INPUT_DTYPE_LIST "${THINKER_INPUT_DTYPES}")
string(JOIN "," THINKER_INPUT_DTYPE_INITIALIZER ${THINKER_INPUT_DTYPE_LIST})
string(REPLACE "," ";" THINKER_INPUT_NDIM_LIST "${THINKER_INPUT_NDIMS}")
string(JOIN "," THINKER_INPUT_NDIM_INITIALIZER ${THINKER_INPUT_NDIM_LIST})
string(REPLACE "," ";" THINKER_INPUT_SHAPE_LIST "${THINKER_INPUT_SHAPES}")
string(JOIN "," THINKER_INPUT_SHAPE_INITIALIZER ${THINKER_INPUT_SHAPE_LIST})

target_compile_definitions(app PRIVATE
  THINKER_INPUT_SIZE=${THINKER_INPUT_SIZE}
  THINKER_INPUT_COUNT=${THINKER_INPUT_COUNT}
  THINKER_INPUT_SIZES=${THINKER_INPUT_SIZE_INITIALIZER}
  THINKER_DYNAMIC_SHAPE=${THINKER_DYNAMIC_SHAPE}
  THINKER_INPUT_DTYPES=${THINKER_INPUT_DTYPE_INITIALIZER}
  THINKER_INPUT_NDIMS=${THINKER_INPUT_NDIM_INITIALIZER}
  THINKER_INPUT_SHAPES=${THINKER_INPUT_SHAPE_INITIALIZER}
)

target_include_directories(app PRIVATE
  ${CMAKE_BINARY_DIR}/zephyr/include/generated
)

target_link_libraries(app PRIVATE lsf_client)

add_subdirectory(resources)
