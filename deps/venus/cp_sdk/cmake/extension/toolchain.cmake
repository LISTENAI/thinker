set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(CMAKE_C_COMPILER_FORCED 1)
set(CMAKE_CXX_COMPILER_FORCED 1)

set(XTENSA_CORE venus_hifi4)
set(XTENSA_RI RI-2021.7)

set(XTENSA_DEVTLS $ENV{XT_DEVTOOLS})

set(XTENSA_TOOLS ${XTENSA_DEVTLS}/${XTENSA_RI}-linux/XtensaTools/bin)
set(XTENSA_SYSTEM ${XTENSA_DEVTLS}/${XTENSA_RI}-linux/${XTENSA_CORE}/config)

set(CROSS_COMPILE ${XTENSA_TOOLS}/xt-)

set(CMAKE_C_COMPILER ${CROSS_COMPILE}clang)
set(CMAKE_CXX_COMPILER ${CROSS_COMPILE}clang++)
set(CMAKE_OBJCOPY ${CROSS_COMPILE}objcopy)
set(CMAKE_OBJDUMP ${CROSS_COMPILE}objdump)
set(CMAKE_NM ${CROSS_COMPILE}nm)

set(OPTIM -Os)

set(COREFLAGS  --xtensa-system=${XTENSA_SYSTEM}  --xtensa-core=${XTENSA_CORE})

set(AFLAGS -Wa,--schedule)

add_compile_options(
    -DXOS_USED
    -DIC_BOARD=1
    -DCSK6001
    ${OPTIM} -g
    -Wall -Wformat -Wno-unused -Wcomment -MMD
    -ffunction-sections -fdata-sections -mno-coproc -mlongcalls -mno-l32r-flix
    -DPLATFORM_CP -DHAVE_XOS -DHIFI_ONLY_XAF -D__TOOLS_RI6_PLUS__
    -Wno-unused-command-line-argument
    -fdiagnostics-color
)

add_link_options(
    ${OPTIM}
    # ${COREFLAGS}
    -static
    -Wl,-gc-sections
    -mlsp=${CMAKE_BINARY_DIR}/ld
    -Wl,--print-memory-usage
)

set(CMAKE_C_FLAGS -std=c11)
set(CMAKE_CXX_FLAGS -std=c++11)
set(CMAKE_ASM_FLAGS ${AFLAGS})