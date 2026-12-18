add_subdirectory(algos)
add_subdirectory(mods)
add_subdirectory(service)
add_subdirectory(tasks)
add_subdirectory(codec)

FILE(GLOB SRCS
    main.c
    xos_exception_custom_handle.c
)

target_sources(app PRIVATE ${SRCS})
target_link_libraries(app PRIVATE drv dbg)

target_include_directories(app
    PUBLIC
    ${CMAKE_BINARY_DIR}/kconfig/include/generated
)

# NOTE THAT all symbols log_uart_backend.c will be droped by linker at linker step
# Use -Wl,--whole-archive to ensure that the symbols in log_uart_backend.c can be linked correctly
add_library(log_uart_backend  log_uart_backend.c)
target_link_libraries(log_uart_backend PUBLIC dbg drv)
