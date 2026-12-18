if (CONFIG_RES_SERVICE)

    add_library(res res_service.c)
    target_include_directories(res PUBLIC ./)
    target_link_libraries(res PUBLIC lsf_server resapp)
    target_compile_options(res PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
endif()
