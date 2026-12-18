if (NOT DEFINED CP_SDK_TARGET_NAME)
    set(CP_SDK_TARGET_NAME venus_cp)
endif()

if (NOT DEFINED SDK_PATH)
    set(SDK_PATH $ENV{SDK_PATH})
endif()

if (NOT DEFINED SDK_OUTPUT_DIR_NAME)
    set(SDK_OUTPUT_DIR_NAME cpsdk)
endif()

include(${SDK_PATH}/cmake/extension/additioncmd.cmake)
include(${SDK_PATH}/cmake/extensions.cmake)
include(${SDK_PATH}/cmake/extension/top.cmake)

project(${CP_SDK_TARGET_NAME})

add_executable(${CP_SDK_TARGET_NAME} ${SDK_PATH}/cmake/empty.c)

add_subdirectory(${SDK_PATH} cpsdk)
add_library(app STATIC)
target_link_libraries(${CP_SDK_TARGET_NAME} PRIVATE app)


generate_bin(${CP_SDK_TARGET_NAME})
generate_map(${CP_SDK_TARGET_NAME})

add_custom_target(
    build_hex ALL
    DEPENDS ${CMAKE_BINARY_DIR}/${CP_SDK_TARGET_NAME}
    COMMAND ${CMAKE_OBJCOPY} -S -O ihex
        ${CP_SDK_TARGET_NAME}
        ${CP_SDK_TARGET_NAME}.hex
)

add_custom_target(
    build_symbol ALL
    DEPENDS ${CMAKE_BINARY_DIR}/${CP_SDK_TARGET_NAME}
    COMMAND ${CMAKE_NM} -n -l -C -f sysv
        ${CP_SDK_TARGET_NAME} > ${CP_SDK_TARGET_NAME}.symbol
)

add_custom_target(
    build_lst ALL
    DEPENDS ${CMAKE_BINARY_DIR}/${CP_SDK_TARGET_NAME}
    COMMAND ${CMAKE_OBJDUMP} -d -S
        ${CP_SDK_TARGET_NAME} > ${CP_SDK_TARGET_NAME}.lst
)

add_custom_command(
  TARGET  ${CP_SDK_TARGET_NAME} PRE_LINK
  COMMAND ${CMAKE_C_COMPILER}
  ARGS    -x assembler-with-cpp
          -DCONFIG_FLASH_LOAD_SIZE=${CONFIG_FLASH_LOAD_SIZE}
          -DCONFIG_FLASH_LOAD_OFFSET=${CONFIG_FLASH_LOAD_OFFSET}
          -DCONFIG_PSRAM_SEG_SIZE=${CONFIG_PSRAM_SEG_SIZE}
          -E ${CMAKE_CURRENT_SOURCE_DIR}/board/${BOARD}/ld/ldscripts/elf32xtensa.x
          -P
          -o ${CMAKE_BINARY_DIR}/ld/ldscripts/elf32xtensa.x
)

target_compile_options(${CP_SDK_TARGET_NAME} PUBLIC -imacros${AUTOCONF_H})
