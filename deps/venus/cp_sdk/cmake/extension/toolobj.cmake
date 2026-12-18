set(_OBJ_SYMBOL_PREFIX "_binary_")
set(_OBJ_SYMBOL_PREFIX_ADDITION_STR "bmp_")
set(_OBJ_SYMBOL_END_APPENDIX "_end")
set(_OBJ_SYMBOL_START_APPENDIX "_start")
set(_OBJ_SYMBOL_SIZE_APPENDIX "_size")

set(_BMP_FILE_PATH "src/bmp")
set(_OBJ_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/bmp_objs/")

set(_LIST_OBJ_FILES_OF_BMP)

function(_convert_to_symbol_style_from_file_path file_path ret_symbol_style_string)
    string(REGEX REPLACE "[./]" "_" local_symbol_style_string ${file_path})
    set(${ret_symbol_style_string} ${local_symbol_style_string} PARENT_SCOPE)
endfunction()

function(_get_full_symbol absolute_file_path symbol_appendix ret_full_symbol)
    _convert_to_symbol_style_from_file_path(${absolute_file_path} symbol_style_string)
    set(complete_symbol_style_string "${_OBJ_SYMBOL_PREFIX}${symbol_style_string}${symbol_appendix}")
    set(${ret_full_symbol} ${complete_symbol_style_string} PARENT_SCOPE)
endfunction()

function(_gen_symbol_by_relative_file relative_file_name symbol_appendix ret_symbol)
    _convert_to_symbol_style_from_file_path(${relative_file_name} symbol_style_string)
    set(complete_symbol_style_string "${_OBJ_SYMBOL_PREFIX}${_OBJ_SYMBOL_PREFIX_ADDITION_STR}${symbol_style_string}_bmp${symbol_appendix}")
    set(${ret_symbol} ${complete_symbol_style_string} PARENT_SCOPE)
endfunction()

function(_get_file_name item ret_item)
    get_filename_component(get_file_name_item_name ${item} NAME_WLE)
    set(${ret_item} ${get_file_name_item_name} PARENT_SCOPE)
endfunction()

function(_replace_symbol old_symbol new_symbol target_obj_name)
execute_process(
        COMMAND ${CMAKE_OBJCOPY} --redefine-sym ${old_symbol}=${new_symbol} "${_OBJ_OUTPUT_DIR}${target_obj_name}.o"
    )
endfunction()

function(_gen_obj_by_item item gen_obj_name)
execute_process(
        COMMAND ${CMAKE_OBJCOPY} -I binary -O elf32-xtensa-le ${item} "${_OBJ_OUTPUT_DIR}${gen_obj_name}.o"
    )
endfunction()

function(_replace_target_symbol item appendix file_name)
    _get_full_symbol(${item} ${appendix} old_symbol)
    _gen_symbol_by_relative_file(${file_name} ${appendix} new_symbol)
    _replace_symbol(${old_symbol} ${new_symbol} ${file_name})
endfunction()

function(_replace_symbols_in_item item)
    _get_file_name(${item} file_name)

    _replace_target_symbol(${item} ${_OBJ_SYMBOL_START_APPENDIX} ${file_name})
    _replace_target_symbol(${item} ${_OBJ_SYMBOL_SIZE_APPENDIX} ${file_name})
    _replace_target_symbol(${item} ${_OBJ_SYMBOL_END_APPENDIX} ${file_name})
endfunction()

function(_add_file_to_list item_add_to_list out_list)
    set(cur_list ${_LIST_OBJ_FILES_OF_BMP})

    list(APPEND cur_list ${_OBJ_OUTPUT_DIR}${item_add_to_list}.o)

    set(${out_list} ${cur_list} PARENT_SCOPE)
endfunction()

function(_gen_output_dir obj_output_dir)
    file(MAKE_DIRECTORY ${obj_output_dir})
endfunction()

function(_gen_obj_with_target item)
    _get_file_name(${item} file_name)
    _gen_obj_by_item(${item} ${file_name})
    _replace_symbols_in_item(${item})
endfunction()

function(_gen_obj_by_bmps out_obj_list)
    _gen_output_dir(${_OBJ_OUTPUT_DIR})
    FILE(GLOB BMP_SRCS ${_BMP_FILE_PATH}/*.bmp)

    foreach(item ${BMP_SRCS})
        _gen_obj_with_target(${item})
        _get_file_name(${item} file_name)
        _add_file_to_list(${file_name} _LIST_OBJ_FILES_OF_BMP)
    endforeach()

    set(${out_obj_list} ${_LIST_OBJ_FILES_OF_BMP} PARENT_SCOPE)
endfunction()

function(gen_objs_of_bmp out_list_objs)
    _gen_obj_by_bmps(_LIST_OBJ_FILES_OF_BMP)
    set(${out_list_objs} ${_LIST_OBJ_FILES_OF_BMP} PARENT_SCOPE)
endfunction()
