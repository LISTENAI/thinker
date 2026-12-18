add_library(thinker_comp)

target_sources(thinker_comp PRIVATE tk.c)
target_link_libraries(thinker_comp PRIVATE dbg csk_heap components)

# libthinker_log.a is built from the thinker checkout's executor sources and
# staged here by the venus chipcheck build (or supplied via -DVENUS_THINKER_LIB).
set(VENUS_THINKER_LIB "${VENUS_THINKER_LIB}" CACHE FILEPATH
    "Path to the prebuilt libthinker_log.a")
if(NOT VENUS_THINKER_LIB OR NOT EXISTS "${VENUS_THINKER_LIB}")
    set(VENUS_THINKER_LIB "${SDK_PATH}/libs/thinker/libthinker_log.a")
endif()

target_link_libraries(thinker_comp PRIVATE
    -Wl,--start-group
    -lm
    ${SDK_PATH}/modules/luna/libluna.a
    ${SDK_PATH}/modules/hifi_dsp/libhifi_dsp.a
    ${VENUS_THINKER_LIB}
    -Wl,--end-group
)

target_include_directories(thinker_comp PRIVATE
    ${SDK_PATH}/modules/luna/include
    ${SDK_PATH}/modules/hifi_dsp/include
    ${SDK_PATH}/libs/thinker/include
)

if (DEFINED THINKER_C_API_INCLUDE)
    target_include_directories(thinker_comp PRIVATE ${THINKER_C_API_INCLUDE})
endif()

if (DEFINED AUTOCONF_H)
    target_compile_options(thinker_comp PUBLIC -imacros${AUTOCONF_H})
endif()

target_include_directories(thinker_comp PRIVATE ../comm)
