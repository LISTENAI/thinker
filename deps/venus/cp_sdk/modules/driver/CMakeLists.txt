static_library_named(drv)

file(GLOB SRCS src/**/*.c)
static_library_sources(${SRCS})

static_library_include_directories(include)
static_library_include_directories(src/private_include)

static_library_link_libraries(
    bsp
    dbg
    xos
)
