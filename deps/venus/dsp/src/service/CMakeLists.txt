add_subdirectory(common)
add_subdirectory(disk_mem)
add_subdirectory(prefetch)
add_subdirectory(res)

if (CONFIG_RES_LOAD_FLOW)
    add_subdirectory(res_load_flow)
endif()

add_subdirectory(service_manager)
