set(TARGET_NAME components)
add_library(${TARGET_NAME} STATIC "")
set(SDK_BASE ../../)

add_subdirectory_ifdef(CONFIG_COMPONENT_IPC ipc)
add_subdirectory_ifdef(CONFIG_COMPONENT_CSP csp)
add_subdirectory_ifdef(CONFIG_COMPONENT_WSP wsp)

add_subdirectory_ifdef(CONFIG_COMPONENT_SPD spd)
add_subdirectory_ifdef(CONFIG_COMPONENT_CSPS csps)
add_subdirectory_ifdef(CONFIG_COMPONENT_WAKEUP wakeup)
add_subdirectory_ifdef(CONFIG_COMPONENT_FD fd)
add_subdirectory_ifdef(CONFIG_COMPONENT_THINKER thinker)
add_subdirectory_ifdef(CONFIG_COMPONENT_HSD hsd)
add_subdirectory_ifdef(CONFIG_COMPONENT_QRCODE qrcode)

FILE(GLOB SRCS
    comp_context.c
    comp_mem.c
    comm/*.c
)

target_sources(${TARGET_NAME} PRIVATE ${SRCS})

target_include_directories(
    ${TARGET_NAME}
    PRIVATE
    ${CMAKE_BINARY_DIR}/generated
    ${CMAKE_BINARY_DIR}/kconfig/include/generated
)

target_include_directories(
    ${TARGET_NAME}
    PUBLIC
    ./
    comm/
)

target_link_libraries(
    ${TARGET_NAME}
    PRIVATE
    lsf_server
    csk_heap
)

target_link_libraries(${TARGET_NAME} PUBLIC auth)

if (DEFINED AUTOCONF_H)
    target_compile_options(${TARGET_NAME} PUBLIC -imacros${AUTOCONF_H})
endif()
