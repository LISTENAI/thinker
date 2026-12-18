interface_library()

interface_library_link_libraries(
    bsp
    opi_cpy
    ${CMAKE_CURRENT_SOURCE_DIR}/libluna.a
)

interface_library_include_directories(
    include
    include/luna
)
