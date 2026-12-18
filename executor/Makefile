TOPDIR=../..

THINKER_TARGET_PLATFORM ?= VENUSA

#lib or target you want to build: eg. LIB=libmisc.a  or TARGET=wlan
LIB		= libthinker.a
TARGET	=

#libraries depend: eg. LIBS = -lbsp -ldrv -lrtos
LIBS	=
ifeq ($(IC_BOARD), 0)
LIBS	+=
else
LIBS	+=
endif

#exclude subdirs
exclude_dirs=

#files want to build: eg. CSRCS=a.c  CPPSRCS=b.cpp  SSRCS=c.S
CSRCS	= $(wildcard ./core/*.c \
			./core/comm/*.c \
			./core/ops/*.c \
			./core/shape_infer/*.c)
#CSRCS	= $(shell find . -name "*.c")
CPPSRCS	=
SSRCS	=

CSRCS	+= ./c_api/thinker_api.c

ifneq ($(filter venus VENUS,$(THINKER_TARGET_PLATFORM)),)
CSRCS	+= $(wildcard ./core/ops/venus/*.c)
endif

ifneq ($(filter venusa VENUSA VENUSA_CPU,$(THINKER_TARGET_PLATFORM)),)
CSRCS	+= $(wildcard ./core/ops/venusA/*.c)
endif

ifneq ($(filter arcs ARCS,$(THINKER_TARGET_PLATFORM)),)
CSRCS	+= $(wildcard ./core/ops/arcs/*.c)
endif

CFLAGS  = -I ./include \
		  -I ./include/thinker \
		  -I ./include/luna \
		  -I ./include/nnblas \
		  -I ./include/opi_cpy \
          -I ./c_api \
          -I ./core \
          -I ./core/comm \
          -I ./core/ops \
          -I . \

ifneq ($(filter venus VENUS,$(THINKER_TARGET_PLATFORM)),)
CFLAGS	+= -DTHINKER_USE_VENUS \
		   -I ./core/ops/venus \
		   -I ./core/ops/venus/luna \
		   -I ./core/ops/venus/nnblas \
		   -I ./core/ops/venus/hifi
endif

ifneq ($(filter venusa VENUSA VENUSA_CPU,$(THINKER_TARGET_PLATFORM)),)
CFLAGS	+= -DTHINKER_USE_VENUSA \
		   -I ./core/ops/venusA \
		   -I ./core/ops/venusA/luna
endif

ifneq ($(filter arcs ARCS,$(THINKER_TARGET_PLATFORM)),)
CFLAGS	+= -DTHINKER_USE_ARCS \
		   -I ./core/ops/arcs \
		   -I ./core/ops/arcs/luna \
		   -I ./core/ops/arcs/nnblas \
		   -I ./core/ops/arcs/opi_cpy
endif


#-mcoproc
ifeq ($(NNBLAS_ON), 1)
CFLAGS  += -I ./core/ops/arcs/nnblas
else
CFLAGS  += -I ./core/ops/arcs/luna
endif
CFLAGS  += -I ./core/ops/arcs/opi_cpy

FORCE:

include $(TOPDIR)/rules.mk
