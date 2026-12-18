FILE(GLOB SRCS
    *.c
)

add_library(codec ${SRCS})
target_include_directories(codec PUBLIC ./)
target_include_directories(codec PRIVATE ${CMAKE_BINARY_DIR}/kconfig/include/generated)
target_include_directories(codec PRIVATE ${PROJECT_SOURCE_DIR}/board)
target_include_directories(codec PRIVATE ${PROJECT_SOURCE_DIR}/board/${BOARD})

target_compile_options(codec PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
target_link_libraries(codec PRIVATE xos dbg drv af)
