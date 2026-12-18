set(PROJECT_ROOT ${CMAKE_SOURCE_DIR})

# SDK Kconfig defaults are used if no Kconfig file is defined in the project
if (NOT EXISTS ${CMAKE_SOURCE_DIR}/Kconfig)
    set(KCONFIG_ROOT ${SDK_PATH}/Kconfig)
else()
    # The Kconfig of the project must include sdk-kconfig, such as "include $(SDK_PATH)/Kconfig"
    set(KCONFIG_ROOT ${CMAKE_SOURCE_DIR}/Kconfig)
endif()

if (EXISTS ${CMAKE_SOURCE_DIR}/prj.conf)
    file(COPY ${CMAKE_SOURCE_DIR}/prj.conf DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
endif()

set(BOARD_DIR ${BORAD_ROOT})
set(AUTOCONF_H ${CMAKE_CURRENT_BINARY_DIR}/kconfig/include/generated/autoconf.h)

# Since part of zephyr's cmake script is used,
# we redefine the path of zephyr_base here so that the script can run normally
set(ZEPHYR_BASE ${SDK_PATH})

if(NOT DEFINED APPLICATION_SOURCE_DIR)
set(APPLICATION_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE PATH
    "Application Source Directory"
)
endif()

if(NOT DEFINED APPLICATION_BINARY_DIR)
set(APPLICATION_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR} CACHE PATH
    "Application Binary Directory"
)
endif()

if(NOT DEFINED PROJECT_BINARY_DIR)
set(PROJECT_BINARY_DIR ${APPLICATION_BINARY_DIR} CACHE PATH
    "Project Binary Directory"
)
endif()

# Re-configure (Re-execute all CMakeLists.txt code) when autoconf.h changes
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${AUTOCONF_H})

include(${ZEPHYR_BASE}/cmake/extension/extensions.cmake)
# include(${ZEPHYR_BASE}/extension/python.cmake)
include(${ZEPHYR_BASE}/cmake/extension/kconfig.cmake)

if (EXISTS ${CMAKE_CURRENT_BINARY_DIR}/prj.conf)
    file(REMOVE ${CMAKE_CURRENT_BINARY_DIR}/prj.conf)
endif()
