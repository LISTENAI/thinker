set(CMAKE_EXPORT_COMPILE_COMMANDS 1)

set(CMAKE_SYSTEM_NAME Generic)

set(CMAKE_C_COMPILER_FORCED 1)
set(CMAKE_CXX_COMPILER_FORCED 1)

set(SDK_CMAKE_PATH ${SDK_PATH}/cmake)

include(${SDK_PATH}/sdk_vars.cmake)

include(${SDK_CMAKE_PATH}/extensions.cmake)
include(${SDK_CMAKE_PATH}/toolchain.cmake)

add_subdirectory(${SDK_PATH} sdk)
