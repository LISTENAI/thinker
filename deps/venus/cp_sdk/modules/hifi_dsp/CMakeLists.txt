interface_library()

interface_library_link_libraries(
    ${CMAKE_CURRENT_SOURCE_DIR}/libhifi_dsp.a
)

interface_library_include_directories(
    include
    include/hifi
)
