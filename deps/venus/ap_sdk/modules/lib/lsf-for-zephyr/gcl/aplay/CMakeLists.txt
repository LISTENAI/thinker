zephyr_library_sources(gcl_aplay.c)

add_subdirectory(./service)
zephyr_include_directories(include)
zephyr_library_link_libraries(urpc)