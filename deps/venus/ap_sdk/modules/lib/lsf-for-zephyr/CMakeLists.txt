
if(CONFIG_GCP)
  zephyr_library_named(gcp)
  
  add_subdirectory(gcl)
  add_subdirectory(gcs)
  add_subdirectory(common)

  zephyr_library_link_libraries(lsf_client)
endif()
