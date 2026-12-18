if (POLICY CMP0023)
	cmake_policy(SET CMP0023 NEW)
endif()

set(TOTAL_SRC_LIST "")
set(TOTAL_LINK_LIBS "")
set(TOTAL_LINK_DIRS "")

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
	set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
	if (CMAKE_SIZEOF_VOID_P EQUAL 8)
			set (in_lib_dir "win64")
    elseif (CMAKE_SIZEOF_VOID_P EQUAL 4)
			set (in_lib_dir "win32")
    endif ()
else()
	if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
		set(DYN_SYMBOL "${CMAKE_CURRENT_SOURCE_DIR}/include/thinker/libthinker.dynsym")

		if (CMAKE_SIZEOF_VOID_P EQUAL 8)
			set (in_lib_dir "linux64")
		elseif (CMAKE_SIZEOF_VOID_P EQUAL 4)
			set (in_lib_dir "linux32")
		endif ()

	endif()

endif(CMAKE_SYSTEM_NAME MATCHES "Windows")

set(TOTAL_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/thinker
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/core/comm
    ${CMAKE_CURRENT_SOURCE_DIR}/c_api)

if(THINKER_USE_VENUS)
	list(APPEND TOTAL_INCLUDE_DIRS
	    ${CMAKE_CURRENT_SOURCE_DIR}/core/ops/venus/luna
	    ${CMAKE_CURRENT_SOURCE_DIR}/core/ops/venus/hifi)
elseif(THINKER_USE_ARCS)
	list(APPEND TOTAL_INCLUDE_DIRS
	    ${CMAKE_CURRENT_SOURCE_DIR}/core/ops/arcs/luna)
	if(NOT EXISTS "${ARCS_LUNA_VALIDATE_ROOT}/include")
		message(FATAL_ERROR
			"ARCS_LUNA_VALIDATE_ROOT must point to an arcs_luna_validate configuration directory: ${ARCS_LUNA_VALIDATE_ROOT}")
	endif()
	list(APPEND TOTAL_INCLUDE_DIRS
	    "${ARCS_LUNA_VALIDATE_ROOT}/include"
	    "${ARCS_LUNA_VALIDATE_ROOT}/include/NMSIS/Core/Include"
	    "${ARCS_LUNA_VALIDATE_ROOT}/arch")
elseif(THINKER_USE_VENUSA)
	list(APPEND TOTAL_INCLUDE_DIRS
	    ${CMAKE_CURRENT_SOURCE_DIR}/core/ops/venusA/luna)
endif()

aux_source_directory(c_api SRC_LIST)
set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
file(GLOB SRC_LIST "core/*.c*")
set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
file(GLOB SRC_LIST "core/ops/*.c*")
set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
file(GLOB SRC_LIST "core/comm/*.c*")
set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
file(GLOB SRC_LIST "core/shape_infer/*.c*")
set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})

if(THINKER_USE_VENUS)
	file(GLOB SRC_LIST "core/ops/venus/*.c")
	set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
  set(TOTAL_LINK_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/libs/venus/linux64")
	if(THINKER_USE_NNBLAS)
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "nnblas")
	else()
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "luna")
	endif()
	set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "hifi")
elseif(THINKER_USE_ARCS)
	file(GLOB SRC_LIST "core/ops/arcs/*.c")
	set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
	set(TOTAL_LINK_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/libs/arcs/linux64")
	if(THINKER_USE_NNBLAS)
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "nnblas")
	else()
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "luna")
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "opi_cpy")
	endif()
elseif(THINKER_USE_VENUSA)
	file(GLOB SRC_LIST "core/ops/venusA/*.c")
	set(TOTAL_SRC_LIST ${TOTAL_SRC_LIST} ${SRC_LIST})
	set(TOTAL_LINK_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/libs/venusa/linux64")
	if(THINKER_USE_NNBLAS)
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "nnblas")
	else()
		set(TOTAL_LINK_LIBS ${TOTAL_LINK_LIBS} "luna")
	endif()
endif()

set(THINKER_PLATFORM_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs/venus/linux64")
if(THINKER_USE_ARCS)
  set(THINKER_PLATFORM_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs/arcs/linux64")
elseif(THINKER_USE_VENUSA)
  set(THINKER_PLATFORM_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs/venusa/linux64")
endif()

link_directories(${TOTAL_LINK_DIRS})

if(THINKER_SHARED_LIB)
    add_library (thinker SHARED ${TOTAL_SRC_LIST})
else()
    add_library (thinker STATIC ${TOTAL_SRC_LIST})
endif()


target_include_directories(thinker PRIVATE ${TOTAL_INCLUDE_DIRS})

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_link_options(thinker PRIVATE "-Wl,--version-script=${DYN_SYMBOL}")
endif()


set_target_properties(thinker PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${THINKER_PLATFORM_LIB_DIR}
  ARCHIVE_OUTPUT_DIRECTORY ${THINKER_PLATFORM_LIB_DIR})
set(THINKER_LIBRARY_OUTPUT_DIR "" CACHE PATH
    "Optional isolated output directory for this Thinker library build")
if(THINKER_LIBRARY_OUTPUT_DIR)
  set_target_properties(thinker PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${THINKER_LIBRARY_OUTPUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${THINKER_LIBRARY_OUTPUT_DIR}")
endif()

message(cmake source dir:${CMAKE_CURRENT_SOURCE_DIR})
message(cmake source dir:${PROJECT_SOURCE_DIR}/)
find_package(Threads)
if (Threads_FOUND)
	target_link_libraries (thinker PRIVATE ${TOTAL_LINK_LIBS} ${CMAKE_THREAD_LIBS_INIT} -Wno-dev )
else()
	target_link_libraries(thinker PRIVATE ${TOTAL_LINK_LIBS} -Wno-dev)
	message(WARNING "Threads is not found in compile")
endif()
