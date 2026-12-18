
if (NOT DEFINED SDK_PATH)
    set(SDK_PATH $ENV{SDK_PATH})
endif()

# west is not used in this standalone build; hard-code the module paths.
set(CP_SDK_MODULE_URPC ${SDK_PATH}/modules/urpc)
set(CP_SDK_MODULE_LSF  ${SDK_PATH}/modules/lsf)
set(CP_SDK_MODULE_MANIFEST ${SDK_PATH})
set(ENV{CP_SDK_MODULE_URPC} ${SDK_PATH}/modules/urpc)
set(ENV{CP_SDK_MODULE_LSF} ${SDK_PATH}/modules/lsf)

include(${SDK_PATH}/cmake/board.cmake)
message(STATUS "select board:${BOARD}")
file(COPY ${BORAD_ROOT}/ld DESTINATION ${CMAKE_BINARY_DIR})

if (NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    SET(CMAKE_TOOLCHAIN_FILE ${SDK_PATH}/cmake/extension/toolchain.cmake)
endif()
message(STATUS "Use toolchain file: ${CMAKE_TOOLCHAIN_FILE}")

set(CMAKE_EXPORT_COMPILE_COMMANDS 1)

include(${SDK_PATH}/cmake/extensions.cmake)
include(${SDK_PATH}/cmake/cpsdkbuildConfig.cmake)
