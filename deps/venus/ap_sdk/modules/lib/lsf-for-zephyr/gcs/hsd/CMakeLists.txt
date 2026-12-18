zephyr_library_sources(
    src/gcs_hsd_service.c
)

zephyr_library_sources_ifdef(CONFIG_WEBUSB_DEBUG src/gcs_hsd_webusb.c)

zephyr_include_directories(include)
