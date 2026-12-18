
// xos_internal.h - XOS internal declarations/definitions.

// Copyright (c) 2015-2020 Cadence Design Systems, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to
// the following conditions:
//
// The above copyright notice and this permission notice shall be included
// in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


#ifndef XOS_INTERNAL_H
#define XOS_INTERNAL_H

#if !defined(XOS_H) || !defined(XOS_INCLUDE_INTERNAL)
  #error "xos_internal.h must be included by defining XOS_INCLUDE_INTERNAL before including xos.h"
#endif

#include <xtensa/config/core.h>
#include "xos_common.h"

#ifdef __cplusplus
extern "C" {
#endif


// Use this macro to suppress compiler warnings for unused variables.
#ifndef UNUSED
#define UNUSED(x)       ((void)(x))
#endif


#if XOS_DEBUG

#include <stdio.h>
#include <xtensa/xtutil.h>

extern bool xos_debug_print;

#define DPRINTF(...)    if (xos_debug_print) { printf(__VA_ARGS__); }
#define DPUTCHAR(ch)    if (xos_debug_print) { putchar((int8_t)ch); }

#else

#define DPRINTF(...)    do {} while(0)
#define DPUTCHAR(ch)    do {} while(0)

#endif


//-----------------------------------------------------------------------------
// Internal flags for thread creation.
//-----------------------------------------------------------------------------
#define XOS_THREAD_FAKE   0x8000U // Don't allocate stack (init and idle threads).


//-----------------------------------------------------------------------------
// Interrupt handler table entry. This structure defines one entry in the XOS
// interrupt handler table.
//-----------------------------------------------------------------------------
typedef struct XosIntEntry {
  XosIntFunc *    handler;      // Pointer to handler function.
  void *          arg;          // Argument passed to handler function.
#if XCHAL_HAVE_XEA2
#if XOS_OPT_INTERRUPT_SWPRI
  uint8_t         level;        // Interrupt level.
  uint8_t         priority;     // Interrupt priority.
  uint16_t        reserved;     // Reserved.
  uint32_t        primask;      // Mask of interrupts at higher priority.
#else
  uint32_t        ps;           // Value of PS when running the handler.
#endif
#endif
} XosIntEntry;


//-----------------------------------------------------------------------------
// Extern variables.
//-----------------------------------------------------------------------------
#if XCHAL_HAVE_INTERRUPTS
extern unsigned         xos_intlevel_mask;
extern unsigned         xos_intenable_mask;
#if XOS_USE_INT_WRAPPER
extern XosIntEntry      xos_interrupt_table[XCHAL_NUM_INTERRUPTS + 1];
#else
extern XosIntEntry      xos_interrupt_table[XCHAL_NUM_INTERRUPTS];
#endif
#endif

extern uint32_t         xos_clock_freq;
extern uint32_t         xos_tick_period;
extern uint64_t         xos_system_ticks;
extern uint64_t         xos_system_cycles;
extern uint32_t         xos_num_ctx_switches;


//-----------------------------------------------------------------------------
// Extern functions and functions declared to avoid compiler warnings.
//-----------------------------------------------------------------------------


//-----------------------------------------------------------------------------
// Spinlocks for multicore support.
//-----------------------------------------------------------------------------
enum {
    XOS_SPINLOCK_MUTEX     = 0,
    XOS_SPINLOCK_SEMAPHORE = 1,
};


__attribute__((always_inline))
static inline void
xos_spinlock_lock(int32_t lock_id)
{
    UNUSED(lock_id);
}

__attribute__((always_inline))
static inline void
xos_spinlock_unlock(int32_t lock_id)
{
    UNUSED(lock_id);
}


#ifdef __cplusplus
}
#endif

#endif  /* XOS_INTERNAL_H */

