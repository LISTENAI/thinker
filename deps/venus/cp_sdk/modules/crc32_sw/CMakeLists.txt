project(crc32_sw)

FILE(GLOB SRCS ./*.c)
add_library(crc32_sw ${SRCS})

target_include_directories(crc32_sw PUBLIC ./)
