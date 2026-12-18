cpsdk_add_subdirectory_ifdef(CONFIG_AUDIO_FRAMEWORK audio_frameworks)
cpsdk_add_subdirectory_ifdef(CONFIG_BSP bsp)
cpsdk_add_subdirectory_ifdef(CONFIG_DEBUG debug)
cpsdk_add_subdirectory_ifdef(CONFIG_DRIVER driver)
cpsdk_add_subdirectory_ifdef(CONFIG_HIFI_DSP hifi_dsp)
cpsdk_add_subdirectory_ifdef(CONFIG_LUNA luna)
cpsdk_add_subdirectory_ifdef(CONFIG_OPI_CPY opi_cpy)
cpsdk_add_subdirectory_ifdef(CONFIG_VAD_FRAMEWORK vad_framework)
cpsdk_add_subdirectory_ifdef(CONFIG_XOS xos)

add_subdirectory(auth)

cpsdk_add_subdirectory_ifdef(CONFIG_CJSON cjson)
cpsdk_add_subdirectory_ifdef(CONFIG_CRC32 crc32)
cpsdk_add_subdirectory_ifdef(CONFIG_CRC32_SW crc32_sw)
cpsdk_add_subdirectory_ifdef(CONFIG_RINGBUF ringbuf)
cpsdk_add_subdirectory_ifdef(CONFIG_CSK_HEAP csk_heap)

cpsdk_add_subdirectory_ifdef(CONFIG_WAMR_HIFI4 wamr_hifi4)

# CP_SDK_MODULE_XXX will not be set if the project is not built by west
if (NOT DEFINED CP_SDK_MODULE_URPC)
    add_subdirectory(urpc/targets/cp_xos)
else()
    add_subdirectory(${CP_SDK_MODULE_URPC}/targets/cp_xos urpc)
endif()

if (NOT DEFINED CP_SDK_MODULE_LSF)
    add_subdirectory(lsf/targets/cp_xos)
else()
    add_subdirectory(${CP_SDK_MODULE_LSF}/targets/cp_xos lsf)
endif()
