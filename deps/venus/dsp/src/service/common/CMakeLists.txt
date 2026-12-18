FILE(GLOB SRCS
    *.c
    )
add_library(common_service ${SRCS})
target_include_directories(common_service PUBLIC ./)
target_link_libraries(common_service PUBLIC dbg lsf_server codec)
target_compile_options(common_service PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)