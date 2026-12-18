static_library_named(services_common)

file(GLOB SRCS *.c)
static_library_sources(${SRCS})

static_library_include_directories(.)

static_library_link_libraries(
    xos
)
