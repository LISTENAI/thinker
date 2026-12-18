FILE(GLOB SRCS ./*.c)
add_library(cjson ${SRCS})

target_include_directories(cjson PUBLIC ./)
