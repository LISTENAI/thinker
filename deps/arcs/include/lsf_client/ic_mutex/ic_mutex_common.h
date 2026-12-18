/*
 * Inter-cores synchronization primitives for multiprocessor system.
 * Copyright 2024 ListenAI
 */
#ifndef __IC_MUTEX_COMMON_H__
#define __IC_MUTEX_COMMON_H__

/*! @file */

#ifdef __cplusplus
extern "C" {
#endif

/*!
 * error conditions.
 */
typedef enum {
  /*! No Error */ 
  IC_MUTEX_OK                                       =  0, 
  /*! Arguments to the API functions are not valid  */
  IC_ERROR_INVALID_ARG                        = -1, 
  /*! Attempting to release a mutex not acquired by the core */
  IC_ERROR_MUTEX_NOT_OWNER                    = -2,
  /*! Mutex has already been acquired */
  IC_ERROR_MUTEX_ACQUIRED                     = -3,
  /*! Maximum number of waiters limit reached on mutex */
  IC_ERROR_MUTEX_MAX_WAITERS                  = -4,

  IC_MUTEX_ERROR_PREEMPTED                      = -5,

  IC_MUTEX_ERROR_REACQUIRE                      = -6,
  /*! Encountered an internal error */
  IC_ERROR_INTERNAL                           = -10
} IC_status_t;

#ifdef __cplusplus
}
#endif

#endif /* __IC_MUTEX_COMMON_H__ */
