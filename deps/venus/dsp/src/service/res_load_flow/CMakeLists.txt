if (CONFIG_RES_LOAD_FLOW)
FILE(GLOB SRCS
    *.c
    )

add_library(res_load_flow ${SRCS})

target_include_directories(res_load_flow PUBLIC ./)
target_link_libraries(res_load_flow PRIVATE res_manager dbg)
target_include_directories(res_load_flow PRIVATE ${CMAKE_BINARY_DIR}/kconfig/include/generated)
target_compile_options(res_load_flow PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)

endif()
