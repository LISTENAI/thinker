# include by rules.mk
# define platfrom specification


CROSS_COMPILE := $(subst \,/,$(NUCLEI_TOOLCHAIN_PATH))/bin/riscv64-unknown-elf-

ifeq ($(CONFIG_HARTID),0)
COREFLAGS := -march=rv32imafc_zba_zbb_zbc_zbs_xxldspn3x -mabi=ilp32f -mcmodel=medlow -mtune=nuclei-300-series --specs=nosys.specs
else
COREFLAGS := -march=rv32imac_zba_zbb_zbc_zbs -mabi=ilp32 -mcmodel=medlow -mtune=nuclei-300-series --specs=nosys.specs
endif


AFLAGS    += -x assembler-with-cpp

CFLAGS    += -I $(TOPDIR)/bsp \
			 -I $(TOPDIR)/include \
			 -I $(TOPDIR)/include/register \
			 -I $(TOPDIR)/include/NMSIS/Core/Include \
             -I $(TOPDIR)/include/bsp

# rtos module customization
ifeq (${CFG_RTOS},1)

ifeq (${CONFIG_RTOS_AL},1)

$(info "using rtos_al")

# rtos module customization -TARGET.
# Difference: TARGET has MODULES, LIB does not.
ifneq ($(strip $(MODULES)),)
# check if rtos module is included
ifneq ($(findstring rtos,$(MODULES)),)

ifneq ($(findstring -lrtos,$(LIBS)),-lrtos)
$(error "rtos module is included, but -lrtos is not found in LIBS")
endif

# filter out the rtos module
MODULES := $(filter-out rtos, $(MODULES))

# define rtos target
.PHONY: rtos_custom
mk_libs : rtos_custom

rtos_custom :
	if [ -f "${TOPDIR}/chip/${CHIP}/rtos/Makefile" ]; then $(MAKE) -C ${TOPDIR}/chip/${CHIP}/rtos $(MKDEFS) libs ||exit 1; fi;

endif # ifneq ($(findstring rtos,$(MODULES)),)
endif # ifneq ($(strip $(MODULES)),)

# rtos module customization - TARGET & modules
# rtos include path & FreeRTOSConfig.h path
include ${TOPDIR}/chip/${CHIP}/rtos/module_interface.mk

else # ifeq (${CONFIG_RTOS_AL},1)


# rtos module customization -TARGET.
# Difference: TARGET has MODULES, LIB does not.
ifneq ($(strip $(MODULES)),)
# check if rtos module is included
ifneq ($(findstring rtos,$(MODULES)),)

ifneq ($(findstring -lrtos,$(LIBS)),-lrtos)
$(error "rtos module is included, but -lrtos is not found in LIBS")
endif

# filter out the rtos module
MODULES := $(filter-out rtos, $(MODULES))

# define rtos target
.PHONY: rtos_custom
mk_libs : rtos_custom

rtos_custom :
	if [ -f "${TOPDIR}/modules/rtos/Makefile" ]; then $(MAKE) -C ${TOPDIR}/modules/rtos $(MKDEFS) libs ||exit 1; fi;

endif # ifneq ($(findstring rtos,$(MODULES)),)
endif # ifneq ($(strip $(MODULES)),)

# rtos module customization - TARGET & modules
# rtos include path & FreeRTOSConfig.h path
include ${TOPDIR}/modules/rtos/module_interface.mk

endif # ifeq (${CONFIG_RTOS_AL},1)

endif # ifeq (${CFG_RTOS},1)

ifeq ($(CONFIG_TRACE), rtt)
COREFLAGS += -DCONFIG_TRACE

CFLAGS    += -I $(TOPDIR)/chip/${CHIP}/TraceRecorder/include \
			 -I $(TOPDIR)/chip/${CHIP}/TraceRecorder/config \
			 -I $(TOPDIR)/chip/${CHIP}/TraceRecorder/streamports/Jlink_RTT/include \
			 -I $(TOPDIR)/chip/${CHIP}/TraceRecorder/streamports/Jlink_RTT/config

# Nessessary only when compiling TARGET. Difference: TARGET has MODULES, LIB does not.
ifneq ($(strip $(MODULES)),)
MODULES   += TraceRecorder
LIBS    += -ltrace
endif

endif

CFLAGS    += \
	-Wall -ffunction-sections -fdata-sections -static -ffast-math -fno-common -fno-builtin-printf \
	-Wno-error=int-conversion -Wno-error=incompatible-pointer-types \
	-Wno-error=implicit-function-declaration -Wno-error=pointer-to-int-cast

ifeq ($(CONFIG_HARTID),0)
	LDFLAGS   += \
		-march=rv32imafc_zba_zbb_zbc_zbs_xxldspn3x -mabi=ilp32f -mtune=nuclei-300-series -static -Wl,-gc-sections -nostartfiles -Wl,--start-group -Wl,--end-group #--specs=nosys.specs -lstdc++
else
	LDFLAGS   += \
		-march=rv32imac_zba_zbb_zbc_zbs -mabi=ilp32 -mtune=nuclei-300-series -static -Wl,-gc-sections -nostartfiles -Wl,--start-group -Wl,--end-group #--specs=nosys.specs -lstdc++
endif
#remove --specs=nosys.specs for warning when link libc.a

ifeq ($(BUILD_NANO),1)
EXTLIBS   += -lc_nano -lg_nano
else
EXTLIBS   += -lc -lgcc #-lc_nano -lg_nano #-lstdc++_nano -lsupc++_nano #-lm
endif


ifneq ($(strip $(CONFIG_QEMU_N300)),)
CFLAGS += -DCONFIG_QEMU_N300
endif


ifneq ($(strip $(CONFIG_QEMU_N300)),)
LDSCRIPT   ?= $(TOPDIR)/arch/rom_qemu.ld
else
LDSCRIPT   ?= $(TOPDIR)/arch/ram.ld
ifeq ($(CONFIG_HARTID),1)

COREFLAGS  += -DBOOT_HARTID=1
COREFLAGS  += -DMBX_CP_WORK=1
LDFLAGS    += -DBOOT_HARTID=1
else

COREFLAGS  += -DBOOT_HARTID=0
COREFLAGS  += -DMBX_AP_WORK=1
LDFLAGS    += -DBOOT_HARTID=0
endif
endif

ifneq ($(strip $(CONFIG_EXT_RAM)),)
CFLAGS += -DCONFIG_EXT_RAM
endif

ifneq ($(strip $(CFG_PING)),)
CFLAGS += -DCFG_PING
endif
ifneq ($(strip $(CFG_IPERF)),)
CFLAGS += -DCFG_IPERF
endif

ifneq ($(strip $(CFG_WIFI_MFG)),)
CFLAGS += -DCFG_WIFI_MFG
endif

ifneq ($(strip $(CFG_MEMDUMP)),)
CFLAGS += -DCFG_MEMDUMP
endif

ifneq ($(strip $(CFG_NVS)),)
CFLAGS += -DCFG_NVS=$(CFG_NVS)
endif

ifneq ($(strip $(CFG_EVENT_TASK_STACK_SIZE)),)
CFLAGS += -DCFG_EVENT_TASK_STACK_SIZE=$(CFG_EVENT_TASK_STACK_SIZE)
endif

ifneq ($(strip $(CFG_EVENT_TASK_PRIORITY)),)
CFLAGS += -DCFG_EVENT_TASK_PRIORITY=$(CFG_EVENT_TASK_PRIORITY)
endif

ifneq ($(strip $(CFG_TOTAL_HEAP_SIZE)),)
CFLAGS += -DCFG_TOTAL_HEAP_SIZE=$(CFG_TOTAL_HEAP_SIZE)
endif

ifneq ("$(WIFI_HOST_STANDALONE)", "")
CFLAGS    += -DWIFI_HOST_STANDALONE
endif


ifneq ($(strip $(CONFIG_USE_RTT)),)
CFLAGS  += -DCONFIG_USE_RTT
CFLAGS  += -I $(TOPDIR)/modules/segger_rtt/include
MODULES += segger_rtt
LIBS    += -lsegger_rtt
endif

ifeq ("$(strip $(CONFIG_SKIP_BOOTCLOCK))","1")
CFLAGS  += -DCONFIG_SKIP_BOOTCLOCK
endif

