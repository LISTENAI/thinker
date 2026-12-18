if (CONFIG_DISK_MEM)
    FILE(GLOB SRCS
        *.c
        )
    add_library(disk_mem ${SRCS})
    target_compile_options(disk_mem PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
    target_include_directories(disk_mem PUBLIC ./)
    target_link_libraries(disk_mem PRIVATE lsf_server)
endif()
