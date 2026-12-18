FILE(GLOB SRCS
    *.c)

target_sources(app PRIVATE ${SRCS})
target_link_libraries(app PRIVATE luna resapp opi_cpy)
target_include_directories(app PRIVATE ./)
