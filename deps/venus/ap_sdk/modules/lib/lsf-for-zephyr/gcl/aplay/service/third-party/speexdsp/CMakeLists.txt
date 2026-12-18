ADD_DEFINITIONS(-DFIXED_POINT -DEXPORT=)

#ADD_DEFINITIONS(-DARM5E_ASM)
#ADD_DEFINITIONS(-DUSE_NEON)
ADD_COMPILE_OPTIONS(-g -Os -w -fcommon -fpic)
option(BUILD_SHARED_LIBS "Build dynamic library" ON)

file(GLOB_RECURSE LIB_SRC "./speex/*.c")

#
# Build
#

add_library(SpeexDSP ${LIB_SRC})
target_include_directories(SpeexDSP PUBLIC . speex)

set_target_properties(SpeexDSP PROPERTIES
  VERSION ${CMAKE_PROJECT_VERSION}
  SOVERSION ${CMAKE_PROJECT_VERSION}
)

target_link_libraries(SpeexDSP PRIVATE zephyr_interface)
