FILE(GLOB SRCS
    *.c
)

add_library(resapp ${SRCS})
target_include_directories(resapp PUBLIC ./)
target_link_libraries(resapp PRIVATE crc32 dbg components)
target_include_directories(resapp PRIVATE ${CMAKE_BINARY_DIR}/kconfig/include/generated)
target_compile_options(resapp PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
