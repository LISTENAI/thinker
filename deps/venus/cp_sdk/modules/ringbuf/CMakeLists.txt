
FILE(GLOB SRCS ./*.c)
add_library(ringbuf ${SRCS})

target_include_directories(ringbuf PUBLIC ./)
