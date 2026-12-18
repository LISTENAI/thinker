# Get boards from project dir first
FILE(GLOB FILES ${CMAKE_SOURCE_DIR}/board/*)

set(GLOB BOARDS_LIST_PROJECT "")

foreach(board ${FILES})
  if(IS_DIRECTORY ${board})
  get_filename_component(board_name ${board} NAME)
    list(APPEND BOARDS_LIST_PROJECT ${board_name})
  endif()
endforeach()

# Then get boards from current dir
FILE(GLOB FILES ${SDK_PATH}/cmake/board/*)
set(GLOB BOARDS_LIST "")

foreach(board ${FILES})
  if(IS_DIRECTORY ${board})
    get_filename_component(board_name ${board} NAME)
    list(APPEND BOARDS_LIST ${board_name})
  endif()
endforeach()

set(BORAD_FOUND False)
foreach(board_name ${BOARDS_LIST})
    if (BOARD STREQUAL ${board_name})
        set(BORAD_FOUND True)
        set(BORAD_ROOT ${SDK_PATH}/cmake/board/${BOARD})
        break()
    endif()
endforeach()

if (NOT BORAD_FOUND)
foreach(board_name ${BOARDS_LIST_PROJECT})
    if (BOARD STREQUAL ${board_name})
        set(BORAD_FOUND True)
        set(BORAD_ROOT ${CMAKE_SOURCE_DIR}/board/${BOARD})
        break()
    endif()
endforeach()
endif()

if (NOT BORAD_FOUND)
    message(STATUS "Just support the following board type:")
    foreach(board_name ${BOARDS_LIST})
        message(STATUS "${board_name}")
    endforeach()
        message(FATAL_ERROR "Board type:${BOARD} not found")
endif()

string(TOUPPER ${BOARD} TARGET_BOARD_UPPER)

add_definitions(-D CONFIG_SCANPEN_BOARD_${TARGET_BOARD_UPPER})
set(CMAKE_SCANPEN_BOARD_${TARGET_BOARD_UPPER} ON)

