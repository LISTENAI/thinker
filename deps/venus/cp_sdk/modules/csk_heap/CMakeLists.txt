if(CONFIG_CSK_HEAP)

FILE(GLOB SRCS ./*.c
               ./**/*.c)

add_library(csk_heap ${SRCS})

target_include_directories(csk_heap PUBLIC include)

target_include_directories(
    csk_heap
    PRIVATE
    ${CMAKE_BINARY_DIR}/kconfig/include/generated
)

target_link_libraries(csk_heap PUBLIC xos drv dbg)
endif()
