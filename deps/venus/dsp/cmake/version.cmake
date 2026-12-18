if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/version")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/version" VERSION_FROM_FILE)
else()
    message(FATAL_ERROR "file ${CMAKE_CURRENT_SOURCE_DIR}/version not found")
endif()
string(STRIP ${VERSION_FROM_FILE} PROJECT_VER)

find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND git rev-parse --short HEAD
    OUTPUT_VARIABLE                  CMAKE_PROJECT_GIT_COMMIT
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

if (NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_BUILD_TYPE "Debug")
endif()
