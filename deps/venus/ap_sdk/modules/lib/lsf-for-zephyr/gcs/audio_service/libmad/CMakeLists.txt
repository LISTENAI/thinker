add_library(mad STATIC)

ADD_DEFINITIONS(-Dasm=__asm__)
ADD_DEFINITIONS(-DFPM_ARM)
ADD_DEFINITIONS(-DHAVE_ASSERT_H)
ADD_DEFINITIONS(-DHAVE_FCNTL_H)
ADD_DEFINITIONS(-DHAVE_FORK)
ADD_DEFINITIONS(-DHAVE_FTRUNCATE)
ADD_DEFINITIONS(-DHAVE_LIMITS_H)
ADD_DEFINITIONS(-DHAVE_PIPE)
ADD_DEFINITIONS(-DHAVE_SYS_MMAN_H)
ADD_DEFINITIONS(-DHAVE_SYS_STAT_H)
ADD_DEFINITIONS(-DHAVE_SYS_TYPES_H)
ADD_DEFINITIONS(-DHAVE_SYS_WAIT_H)
ADD_DEFINITIONS(-DHAVE_UNISTD_H)
ADD_DEFINITIONS(-DHAVE_WAITPID)
ADD_DEFINITIONS(-DOPT_SPEED)
ADD_DEFINITIONS(-DOPT_SSO)

add_definitions(-Dmalloc=port_mem_malloc)
add_definitions(-Dcalloc=port_mem_calloc)
add_definitions(-Dfree=port_mem_free)

target_sources(mad PRIVATE
                port_mem.c
                libmad/bit.c
                libmad/decoder.c
                libmad/fixed.c
                libmad/frame.c
                libmad/huffman.c
                libmad/layer12.c
                libmad/layer3.c
                libmad/stream.c
                libmad/synth.c
                libmad/timer.c
                libmad/version.c)
target_include_directories(mad PUBLIC libmad)
target_include_directories(mad PRIVATE ${ZEPHYR_GCP_MODULE_DIR}/gcl/common/gcl_heap)
target_link_libraries(mad PRIVATE gcp)

if(WIN32 AND BUILD_SHARED_LIBS)
    set_target_properties(mad PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

set_target_properties(mad PROPERTIES
  VERSION ${CMAKE_PROJECT_VERSION}
  SOVERSION ${CMAKE_PROJECT_VERSION}
)

message(STATUS "Optimizing for speed over accuracy.")
target_compile_definitions(mad PRIVATE OPT_SPEED)

option(ASO "Enable CPU Architecture Specific Optimizations (x86, ARM, and MIPS only)" OFF)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86")
  message(STATUS "Using x86 fixed point math")
  target_compile_definitions(mad PRIVATE FPM_INTEL)
  if(ASO)
    target_compile_definitions(mad PRIVATE ASO_ZEROCHECK)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES ".*(arm|ARM).*")
  message(STATUS "Using ARM fixed point math")
  target_compile_definitions(mad PRIVATE FPM_ARM)
  if(ASO)
    target_compile_definitions(mad PRIVATE ASO_INTERLEAVE1 ASO_IMDCT)
    #target_sources(mad PRIVATE imdct_l_arm.S)
    target_sources(mad PRIVATE imdct_l_arm.S)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES ".*(mips|MIPS).*")
  message(STATUS "Using MIPS fixed point math")
  target_compile_definitions(mad PRIVATE FPM_MIPS)
  if(ASO)
    target_compile_definitions(mad PRIVATE ASO_INTERLEAVE2 ASO_ZEROCHECK)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES ".*(sparc|SPARC).*")
  message(STATUS "Using SPARC fixed point math")
  target_compile_definitions(mad PRIVATE FPM_SPARC)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES ".(ppc|PPC).*")
  message(STATUS "Using PowerPC fixed point math")
  target_compile_definitions(mad PRIVATE FPM_PPC)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES ".*(x86_64|x86-64|x64|AMD64|amd64).*")
  message(STATUS "Using 64 bit fixed point math")
  target_compile_definitions(mad PRIVATE FPM_64BIT)
else()
  message(WARNING "Target CPU architecture not detected. Fixed-point math will yield limited accuracy.")
  target_compile_definitions(mad PRIVATE FPM_DEFAULT)
endif()

include(CheckIncludeFile)
check_include_file(sys/types.h HAVE_SYS_TYPES_H)
if(HAVE_SYS_TYPES_H)
  target_compile_definitions(mad PRIVATE HAVE_SYS_TYPES_H)
endif()

check_include_file(sys/wait.h HAVE_SYS_WAIT_H)
if(HAVE_SYS_WAIT_H)
  target_compile_definitions(mad PRIVATE HAVE_SYS_WAIT_H)
endif()

check_include_file(sys/mman.h HAVE_SYS_MMAN_H)
if(HAVE_SYS_MMAN_H)
  target_compile_definitions(mad PRIVATE HAVE_SYS_MMAN_H)
endif()

check_include_file(sys/stat.h HAVE_SYS_STAT_H)
if(HAVE_SYS_STAT_H)
  target_compile_definitions(mad PRIVATE HAVE_SYS_STAT_H)
endif()

check_include_file(unistd.h HAVE_UNISTD_H)
if(HAVE_UNISTD_H)
  target_compile_definitions(mad PRIVATE HAVE_UNISTD_H)
endif()

check_include_file(assert.h HAVE_ASSERT_H)
if(HAVE_ASSERT_H)
  target_compile_definitions(mad PRIVATE HAVE_ASSERT_H)
endif()

check_include_file(fcntl.h HAVE_FCNTL_H)
if(HAVE_FCNTL_H)
  target_compile_definitions(mad PRIVATE HAVE_FCNTL_H)
endif()

check_include_file(limits.h HAVE_LIMITS_H)
if(HAVE_LIMITS_H)
  target_compile_definitions(mad PRIVATE HAVE_LIMITS_H)
endif()

include(CheckFunctionExists)
check_function_exists(ftruncate HAVE_FTRUNCATE)
if(HAVE_FTRUNCATE)
  target_compile_definitions(mad PRIVATE HAVE_FTRUNCATE)
endif()

check_function_exists(pipe HAVE_PIPE)
if(HAVE_PIPE)
  target_compile_definitions(mad PRIVATE HAVE_PIPE)
endif()

check_function_exists(fork HAVE_FORK)
if(HAVE_FORK)
  target_compile_definitions(mad PRIVATE HAVE_FORK)
endif()

check_function_exists(waitpid HAVE_WAITPID)
if(HAVE_WAITPID)
  target_compile_definitions(mad PRIVATE HAVE_WAITPID)
endif()

option(MADD_ASM "Enable if your MIPS CPU supports a 2-operand MADD instruction." OFF)
if(MADD_ASM)
  target_compile_definitions(mad PRIVATE HAVE_MADD_ASM)
endif()

option(MADD16_ASM "Enable if your MIPS CPU supports a 2-operand MADD16 instruction." OFF)
if(MADD16_ASM)
  target_compile_definitions(mad PRIVATE HAVE_MADD_ASM)
endif()
