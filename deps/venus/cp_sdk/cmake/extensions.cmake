function(set_ifndef variable value)
  if(NOT ${variable})
    set(${variable} ${value} ${ARGN} PARENT_SCOPE)
  endif()
endfunction()

function(add_binary_target name)
    add_executable(${name})
    set(CMAKE_EXECUTABLE_SUFFIX .elf PARENT_SCOPE)
    add_objcopy_target(${name}_bin ${name}.elf binary ${name}.bin)
endfunction()

function(add_objcopy_target name input format output)
    add_custom_command(OUTPUT ${output}
        COMMAND ${CROSS_COMPILE}size
                ${input}
        COMMAND ${CMAKE_OBJCOPY}
                -S
                -O ${format}
                ${input}
                ${output}
        DEPENDS ${input}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )

    add_custom_target(${name} ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${output})
endfunction()

macro(_library type)
    get_filename_component(name ${CMAKE_CURRENT_SOURCE_DIR} NAME)
    _library_named(${name} ${type})
endmacro()

macro(_library_named name type)
    add_library(${name} ${type})
    set(CMAKE_CURRENT_LIBRARY ${name})
endmacro()

function(_library_link_libraries scope)
    target_link_libraries(${CMAKE_CURRENT_LIBRARY} ${scope} ${ARGN})
endfunction()

function(_library_include_directories scope)
    foreach(arg ${ARGN})
        if(IS_ABSOLUTE ${arg})
            set(path ${arg})
        else()
            set(path ${CMAKE_CURRENT_SOURCE_DIR}/${arg})
        endif()
        target_include_directories(${CMAKE_CURRENT_LIBRARY} ${scope} ${path})
    endforeach()
endfunction()

macro(interface_library)
    _library(INTERFACE)
endmacro()

macro(interface_library_named name)
    _library_named(${name} INTERFACE)
endmacro()

function(interface_library_link_libraries)
    _library_link_libraries(INTERFACE ${ARGV})
endfunction()

function(interface_library_include_directories)
    _library_include_directories(INTERFACE ${ARGV})
endfunction()

macro(static_library)
    _library(STATIC)
endmacro()

macro(static_library_named name)
    _library_named(${name} STATIC)
endmacro()

function(static_library_link_libraries)
    _library_link_libraries(PUBLIC ${ARGV})
endfunction()

function(static_library_private_link_libraries)
    _library_link_libraries(PRIVATE ${ARGV})
endfunction()

function(static_library_include_directories)
    _library_include_directories(PUBLIC ${ARGV})
endfunction()

function(static_library_private_include_directories)
    _library_include_directories(PRIVATE ${ARGV})
endfunction()

function(static_library_sources)
    target_sources(${CMAKE_CURRENT_LIBRARY} PRIVATE ${ARGV})
endfunction()

function(static_library_compile_options)
    target_compile_options(${CMAKE_CURRENT_LIBRARY} PUBLIC ${ARGV})
endfunction()

function(static_library_private_compile_options)
    target_compile_options(${CMAKE_CURRENT_LIBRARY} PRIVATE ${ARGV})
endfunction()

function(cpsdk_add_subdirectory_ifdef feature_toggle dir)
    # In order to be compatible with the build when not using west
    # CP_SDK_MODULE_MANIFEST will be defined when west build is running
    # Compatibility is only a temporary solution until build tools are unified
    if (NOT DEFINED CP_SDK_MODULE_MANIFEST)
        add_subdirectory(${dir})
    else()
        if(${${feature_toggle}})
            add_subdirectory(${dir})
        endif()
    endif()
endfunction()
