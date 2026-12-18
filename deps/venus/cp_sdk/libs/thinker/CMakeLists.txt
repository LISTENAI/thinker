interface_library()

interface_library_include_directories(
    include
)

# libthinker_log.a is built from the thinker checkout's executor sources and
# staged here by the venus chipcheck build (or supplied via -DVENUS_THINKER_LIB).
set(VENUS_THINKER_LIB "${VENUS_THINKER_LIB}" CACHE FILEPATH
    "Path to the prebuilt libthinker_log.a")
if(NOT VENUS_THINKER_LIB OR NOT EXISTS "${VENUS_THINKER_LIB}")
    set(VENUS_THINKER_LIB "${CMAKE_CURRENT_SOURCE_DIR}/libthinker_log.a")
endif()

interface_library_link_libraries(
    -Wl,--start-group
    -lm
    hifi_dsp
    luna
    ${VENUS_THINKER_LIB}
    -Wl,--end-group
)
