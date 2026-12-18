
if (CONFIG_PREFETCH_MANAGER)
    FILE(GLOB SRCS
        *.c
        )
    add_library(res_manager ${SRCS})
    target_include_directories(res_manager PUBLIC ./)
    target_include_directories(res_manager PRIVATE ${CMAKE_BINARY_DIR}/kconfig/include/generated)
    target_link_libraries(res_manager PRIVATE disk_mem dbg crc32)
    target_compile_options(res_manager PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
endif()
