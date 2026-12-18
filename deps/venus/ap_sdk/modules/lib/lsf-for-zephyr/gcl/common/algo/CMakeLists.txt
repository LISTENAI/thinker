# This is still WIP - Not fully validated on any platform.

# When west is installed, Zephyr's CMake invokes west to list and try to
# compile every Zephyr module that can be found.

zephyr_include_directories(include/rsa)
zephyr_include_directories(include/wordseg)
set(AI_LIB_PATH  ${CMAKE_CURRENT_SOURCE_DIR}/lib)

if(CONFIG_GCL_ALGORITHM_RSA)
	set(RSA_LIB_PATH  ${AI_LIB_PATH}/librsa.a)
	add_library(rsa STATIC IMPORTED GLOBAL)
	set_target_properties(rsa PROPERTIES IMPORTED_LOCATION ${RSA_LIB_PATH})
	target_link_libraries(app PUBLIC rsa)
endif()

if(CONFIG_GCL_WORDSEG_USE_STATIC_LIBRARY)
	set(WORDSEG_LIB_PATH  ${AI_LIB_PATH}/libwordseg.a)
	add_library(wordseg STATIC IMPORTED GLOBAL)
	set_target_properties(wordseg PROPERTIES IMPORTED_LOCATION ${WORDSEG_LIB_PATH})
	target_link_libraries(app PUBLIC wordseg)
endif()

