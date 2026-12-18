static_library()

file(GLOB SRCS src/*.c)
static_library_sources(${SRCS})

static_library_include_directories(include)

static_library_link_libraries(drv)
