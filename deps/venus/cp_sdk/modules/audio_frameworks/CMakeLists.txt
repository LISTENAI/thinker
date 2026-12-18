static_library_named(af)

file(GLOB_RECURSE SRCS src/*.c)
static_library_sources(${SRCS})

static_library_include_directories(include)

static_library_private_include_directories(
    src/fifo
    src/resample
)

static_library_link_libraries(dbg)
