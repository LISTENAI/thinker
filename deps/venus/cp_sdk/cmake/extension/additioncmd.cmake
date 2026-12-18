function(generate_bin target_name)
	add_custom_command(
		TARGET ${target_name} POST_BUILD
		COMMAND ${CMAKE_OBJCOPY} -S -O binary
		${target_name}
		${target_name}.bin
		WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
	)
endfunction()

function(generate_map target_name)
	target_link_options(${target_name} PRIVATE "-Wl,-Map=${target_name}.map")
endfunction()
