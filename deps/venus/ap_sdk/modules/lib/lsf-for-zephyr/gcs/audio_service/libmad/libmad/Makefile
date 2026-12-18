TOPDIR	= ../../..

#lib or target you want to build: eg. LIB=libmisc.a  or TARGET=wlan
LIB		= libmad.a
TARGET	= 
LDS		= 

#libraries depend: eg. LIBS = -lbsp -ldrv -lrtos
LIBS	=

#exclude subdirs
EXDIRS	=

#files want to build: eg. CSRCS=x.c  SSRCS=x.S
CSRCS	= ./bit.c ./decoder.c ./fixed.c ./frame.c ./huffman.c ./layer12.c ./layer3.c
CSRCS	+= ./stream.c ./synth.c ./timer.c ./version.c
SSRCS	= 
# OPTIM	= -Os

#includings and flags
CFLAGS += -Dmalloc=lisa_mem_alloc
CFLAGS += -Dcalloc=lisa_mem_calloc
CFLAGS += -Drealloc=lisa_mem_realloc
CFLAGS += -Dfree=lisa_mem_free
CFLAGS += -DFPM_ARM -DHAVE_ASSERT_H -DHAVE_FCNTL_H -DHAVE_FORK -DHAVE_FTRUNCATE -DHAVE_LIMITS_H -DHAVE_PIPE -DHAVE_SYS_MMAN_H -DHAVE_SYS_STAT_H -DHAVE_SYS_TYPES_H -DHAVE_SYS_WAIT_H -DHAVE_UNISTD_H -DHAVE_WAITPID -DOPT_SPEED -DOPT_SSO 

CFLAGS += -I./
CFLAGS += -I$(TOPDIR)/include/audioplayer/lisa_porting/include/lisa_os

include $(TOPDIR)/rules.mk
