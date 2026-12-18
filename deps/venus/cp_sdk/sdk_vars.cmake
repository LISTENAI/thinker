set(XTENSA_CORE venus_hifi4)
set(XTENSA_RI RI-2021.7)

set(XTENSA_DEVTLS $ENV{XT_DEVTOOLS})
set(XTENSA_TOOLCHAIN_PATH ${XTENSA_DEVTLS}/${XTENSA_RI}-linux)

set(XTENSA_SYSTEM ${XTENSA_DEVTLS}/${XTENSA_RI}-linux/${XTENSA_CORE}/config)

set(OPTIM -Os)

set(COREFLAGS --xtensa-system=${XTENSA_SYSTEM} --xtensa-core=${XTENSA_CORE})

set(AFLAGS -Wa,--schedule)

add_compile_options(
    -DXOS_USED
    -DIC_BOARD=1
    -DCSK6001
    ${COREFLAGS}
    ${OPTIM} -g
    -Wall -Wno-format -Wno-unused -Wno-comment -MMD
    -ffunction-sections -fdata-sections -mno-coproc -mlongcalls -mno-l32r-flix
    -DPLATFORM_CP -DHAVE_XOS -DHIFI_ONLY_XAF -D__TOOLS_RI6_PLUS__
    -Wno-unused-command-line-argument
)

add_link_options(
    ${OPTIM}
    ${COREFLAGS}
    -static
    -Wl,-gc-sections
)

set(CMAKE_C_FLAGS -std=c11)
set(CMAKE_CXX_FLAGS -std=c++11)
set(CMAKE_ASM_FLAGS ${AFLAGS})
