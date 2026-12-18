if (CONFIG_SERVICE_MANAGER)

add_library(service_manager ./service_manager.c)
target_include_directories(service_manager PUBLIC ./)
target_include_directories(service_manager PRIVATE ${CMAKE_BINARY_DIR}/kconfig/include/generated)
target_include_directories(
        service_manager
        PRIVATE 
        ${CP_BASE}/services/xtts_service
        ${CP_BASE}/services/xtts_service/xtts_algo
)

target_link_libraries(service_manager PRIVATE dbg lsf_server common_service resapp components)

if (CONFIG_SCANSERVICE)
        target_link_libraries(service_manager PRIVATE ocr_service)
endif()

if (CONFIG_XTTS)
        target_link_libraries(service_manager PRIVATE xtts_service)
endif()

if (CONFIG_PREFETCH_MANAGER)
        target_link_libraries(service_manager PRIVATE res_manager res_load_flow)
endif()

if (CONFIG_RES_SERVICE)
        target_link_libraries(service_manager PRIVATE res)
endif()

target_compile_options(service_manager PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
endif()
