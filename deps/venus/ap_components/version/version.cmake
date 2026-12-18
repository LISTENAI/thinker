find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND git describe --always --abbrev=16 --dirty --tag
    OUTPUT_VARIABLE                  CMAKE_DT_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE                   stderr
    RESULT_VARIABLE                  return_code
    WORKING_DIRECTORY                ${CMAKE_CURRENT_SOURCE_DIR}
  )
  if(return_code)
    message(STATUS "git describe failed: ${stderr}")
  elseif(NOT "${stderr}" STREQUAL "")
    message(STATUS "git describe warned: ${stderr}")
  endif()
endif()

set(VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../../version")

set(CMAKE_DT_VERSION "unknown")

if (EXISTS "${VERSION_FILE}")
    file(READ "${VERSION_FILE}" VERSION_CONTENTS)
    string(STRIP "${VERSION_CONTENTS}" CMAKE_DT_VERSION)
else()
    message(WARNING "version file not found: ${VERSION_FILE}")
endif()

message(STATUS "duomotai sdk build: ${CMAKE_DT_GIT_COMMIT}")
message(STATUS "duomotai sdk version: ${CMAKE_DT_VERSION}")

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../../version.h.in ${ZEPHYR_BINARY_DIR}/include/generated/dt_sdk_version.h)