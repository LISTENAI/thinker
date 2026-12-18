if(CONFIG_AUTH)
  set(CC ${CMAKE_C_COMPILER})

  set(AUTH_LIB auth)
  add_library(${AUTH_LIB} STATIC "")

  file(GLOB
    mbedtls_sources 
    ./mbedtls/library/*.c
    ./efuse/*.c
    ./*.c
  )

  target_sources(${AUTH_LIB} PRIVATE ${mbedtls_sources})

  target_compile_options(${AUTH_LIB} PUBLIC -imacros${CMAKE_BINARY_DIR}/kconfig/include/generated/autoconf.h)
  target_include_directories(${AUTH_LIB} PUBLIC ./)


  target_compile_definitions(${AUTH_LIB} PRIVATE MBEDTLS_CONFIG_FILE="config_cp.h")
  target_include_directories(${AUTH_LIB} PRIVATE ./efuse)
  target_include_directories(${AUTH_LIB} PRIVATE ./config)
  target_include_directories(${AUTH_LIB} PRIVATE ./mbedtls/include)

  target_link_libraries(${AUTH_LIB} PRIVATE gcc dbg bsp drv)
else()
  set(AUTH_LIB auth)
  add_library(${AUTH_LIB} INTERFACE "")
  target_include_directories(${AUTH_LIB} INTERFACE ./)
endif()