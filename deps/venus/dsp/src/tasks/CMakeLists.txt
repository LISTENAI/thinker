FILE(GLOB SRCS
    task_stream.c)

target_sources(app PRIVATE ${SRCS})
target_link_libraries(app PRIVATE codec lsf_server)
target_include_directories(app PRIVATE ./)
