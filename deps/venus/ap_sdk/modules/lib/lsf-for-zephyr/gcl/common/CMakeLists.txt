# SPDX-License-Identifier: Apache-2.0

add_subdirectory(rpcli)
add_subdirectory(disk_mem)
add_subdirectory(gcl_heap)
add_subdirectory(gcl_cb_list)
add_subdirectory(algo)
add_subdirectory(ipc_ram)

add_subdirectory_ifdef(CONFIG_GCL_COMP_RES ./comp_res)
zephyr_library_link_libraries(urpc)