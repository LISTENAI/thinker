static_library_named(dbg)

file(GLOB SRCS src/*.c)
static_library_sources(${SRCS})

static_library_include_directories(include)

static_library_link_libraries(
    drv
    bsp
)

if (DEFINED AUTOCONF_H)
    target_compile_options(dbg PUBLIC -imacros${AUTOCONF_H})
endif()
