cmake_minimum_required(VERSION 3.13)

if (DEFINED SDK_PATH)
    set(ENV{SDK_PATH} ${SDK_PATH})
endif()

SET(CP_SDK_TARGET_NAME venus_cp)
find_package(cpsdk REQUIRED HINTS $ENV{SDK_PATH})

include(cmake/version.cmake)
project(venus_cp VERSION ${PROJECT_VER})
target_sources(app PRIVATE empty.c)

message(STATUS "project version:${PROJECT_VER}")
message(STATUS "select board:${BOARD}")
message(STATUS "commit:${CMAKE_PROJECT_GIT_COMMIT}")

configure_file(src/version.h.in ${CMAKE_BINARY_DIR}/generated/version.h)

if(CONFIG_SCANSERVICE)
    add_subdirectory( ${SDK_PATH}/services/ocr_service cpsdk/services/ocr_service)
endif()

if(CONFIG_COMPONENT_TRANSLATION)
    add_subdirectory(${SDK_PATH}/services/translation_service cpsdk/services/translation_service)
endif()

if(CONFIG_XTTS)
    add_subdirectory(${SDK_PATH}/services/xtts_service cpsdk/services/xtts_service)
endif()

add_subdirectory(src)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_TRANSLATION
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    translation_service
    -Wl,--no-whole-archive
    service_manager
)
target_link_libraries_ifdef(
    CONFIG_COMPONENT_CSP
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    csp_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_WSP
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    wsp_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_CSPS
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    csps_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_SPD
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    spd_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_FD
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    fd_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_THINKER
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    thinker_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_HSD
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    hsd_comp
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_QRCODE
    ${CP_SDK_TARGET_NAME}
    PRIVATE
    -Wl,--whole-archive
    thinker
    luna
    qrcode_comp
    -Wl,--no-whole-archive
)

target_link_libraries( ${CP_SDK_TARGET_NAME} PRIVATE -Wl,--whole-archive log_uart_backend -Wl,--no-whole-archive)

target_link_libraries_ifdef(
    CONFIG_COMPONENTS
    app
    PRIVATE
    -Wl,--whole-archive
    components
    -Wl,--no-whole-archive
)

target_link_libraries_ifdef(
    CONFIG_XTTS
    app
    PRIVATE
    xtts_service
    service_manager
    af
)

target_link_libraries_ifdef(
    CONFIG_COMPONENT_TRANSLATION
    app
    PRIVATE
    -Wl,--whole-archive
    translation_service
    -Wl,--no-whole-archive
    service_manager
)

target_link_libraries_ifdef(
    CONFIG_SCANSERVICE
    app
    PRIVATE
    ocr_service
    camera
    service_manager
)

target_link_libraries_ifdef(
    CONFIG_PREFETCH_MANAGER
    app
    PRIVATE
    res_manager
)

target_link_libraries_ifdef(
    CONFIG_RES_LOAD_FLOW
    app
    PRIVATE
    res_load_flow
)

target_link_libraries_ifdef(
    CONFIG_DISK_MEM
    app
    PRIVATE
    disk_mem
)

target_link_libraries_ifdef(
    CONFIG_RES_SERVICE
    app
    PRIVATE
    res
)

target_link_libraries_ifdef(
    CONFIG_CSK_HEAP
    app
    PRIVATE
    csk_heap
)

target_link_libraries_ifdef(
    CONFIG_AUDIO_SERVICE
    app
    PRIVATE
    audio_service
)

target_link_libraries(app PRIVATE common_service dbg)

if (CONFIG_COMPONENT_WAKEUP)
    target_link_libraries(${PROJECT_NAME}
        PRIVATE
        -Wl,--whole-archive
        wakeup_comp
        -Wl,--no-whole-archive
    )
endif()

target_include_directories(
    app
    PRIVATE
    include
    include/aiwrap
    src
    src/algos
    src/rpcsrv
    src/tasks
    src/service
    src/service/common
    src/service/res
    board/
    board/${BOARD}/
    ${CMAKE_BINARY_DIR}/generated
)

if(WITHOUT_BUILD_TIME STREQUAL 1)
    target_compile_definitions(app PUBLIC -DWITHOUT_BUILD_TIME)
endif()
