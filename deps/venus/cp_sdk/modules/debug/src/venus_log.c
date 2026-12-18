#include <stdarg.h>
#include <stdbool.h>
#include <string.h>
#include "venus_cp.h"

//support 3 print functions: tfp_printf, tfp_snprintf, and tfp_sprintf
#include "tinyprintf.h"

extern putcf log_uart_init(int dbg, uint32_t baudrate);

#ifdef CONFIG_VENUS_LOG_TASK

static putcf put_ch_func = NULL;

#define USE_LOCAL_MEM       0 // 0

#ifndef CONFIG_VENUS_LOG_BUFFER_SIZE
#define LOG_BUF_SIZE        (1024 * 2) // 4KB or 2KB?
#else
#define LOG_BUF_SIZE CONFIG_VENUS_LOG_BUFFER_SIZE
#endif

#ifndef CONFIG_VENUS_LOG_TASK_PRIO
#define LOG_UART_PRIORITY       0 // (XOS_MAX_PRIORITY - 1) = highest, 0 = lowest
#else
#define LOG_UART_PRIORITY CONFIG_VENUS_LOG_TASK_PRIO
#endif

#if USE_LOCAL_MEM
//#define _FAST_DATA_ZI2  __attribute__ ((section (".dram1.bss")))
#define _FAST_DATA_ZI2  __attribute__ ((section (".dram0.bss")))
//#define _FAST_DATA_ZI2      _FAST_DATA_ZI_UNI(log, __LINE__)
#else
#define _FAST_DATA_ZI2
#endif

#define OVF_BUF_SIZE        256 // append log buffer for spanning
#define MAX_LOG_ITEM_SIZE   OVF_BUF_SIZE
#define MARGIN_SIZE         4 // at least free size, log_save_to_rbuf fails if less
#define LOG_UART_STACK_SIZE     (0x400 + XCHAL_TOTAL_SA_SIZE)

//memory space for log ring buffer
_FAST_DATA_ZI2 static uint32_t s_log_buf [(LOG_BUF_SIZE + OVF_BUF_SIZE) / 4];


// ring buffer descriptor structure
typedef struct _RING_BUFFER_DESC {
    char *rw_buf; // r/w buffer, one read it only and the other write it only
    char *rp; // next read pointer
    char *wp; // next write pointer
    char *limit; // limit pointer ( = rw_buf + buffer_size)
    bool buf_full;
} RBUF, *PRBUF;

_FAST_DATA_ZI static RBUF s_rbuf = { 0 };
static const char FULL_TAG[4] = { 'F', 'U', 'L', 'L' };

static uint8_t      stk_log_uart_print[LOG_UART_STACK_SIZE];
static XosThread    tcb_log_uart_print; // TCB of log_uart thread
//static XosMutex     mtx_log_uart; // synchronize access to LOG UART hardware
static XosEvent     evt_log_print; // notify of log_uart thread of data


void log_init_buffer()
{
    memset(s_log_buf, 0, sizeof(s_log_buf));
    //memset(s_rbuf, 0, sizeof(s_rbuf));

    s_rbuf.rw_buf = (char *)s_log_buf;
    s_rbuf.limit = (char *)s_log_buf + LOG_BUF_SIZE;
    s_rbuf.wp = s_rbuf.rp = (char *)s_log_buf;
    s_rbuf.buf_full = false;
}

static inline bool log_is_empty() {
    return (!s_rbuf.buf_full && s_rbuf.rp==s_rbuf.wp);
}

static inline bool log_is_full() {
    //return (s_rbuf.buf_full && s_rbuf.rp==s_rbuf.wp);
    return (s_rbuf.buf_full);
}

static uint32_t log_free_size(uint32_t *size2_p)
{
    // one continuous free block if s_rbuf.wp < s_rbuf.rp:
    // size = s_rbuf.rp - s_rbuf.wp (as return value)
    // size2 = 0
    // two separate free blocks are list below if s_rbuf.wp > s_rbuf.rp:
    // size = s_rbuf.limit - s_rbuf.wp (as return value)
    // size2 = s_rbuf.rp - s_rbuf.rw_buf (saved in *size2_p)

    if (size2_p != NULL)
        *size2_p = 0;

    if (log_is_full()) {
        return 0;
    }

    // one continuous free block
    int32_t diff = s_rbuf.rp - s_rbuf.wp;
    if (diff > 0)
        return diff;

    // two separate free blocks
    if (size2_p != NULL)
        *size2_p = s_rbuf.rp - s_rbuf.rw_buf;
    return (s_rbuf.limit - s_rbuf.wp);
}


// usually called in Interrupt Context, return bytes actually saved
_FAST_FUNC_RO int32_t log_save_to_rbuf(const char* format, va_list ap)
{
    uint32_t size1, size2;
    int32_t size, ret = 0;

    // global interrupts SHOULD be disabled so that this operation
    // would not be interrupted by some interrupt with higher priority...
    uint8_t gie = GINT_enabled();
    if (gie) { disable_GINT(); } // disable global interrupts

    // get available size
    size1 = log_free_size(&size2);
//    if (size1 + size2 < MARGIN_SIZE) // at least 1 byte for '\0'
//        goto MY_EXIT;

    size = size1 + size2;
    if (size <= MARGIN_SIZE) { // print "@#$\n" tag if there's no enough free buffer
        // s_rbuf.wp -= 4 - size; // reserve 4 bytes for "@#$\n" tag
//        if (s_rbuf.wp >= s_rbuf.limit)
//            s_rbuf.wp -= LOG_BUF_SIZE;
//        *s_rbuf.wp++ = '@';
//        if (s_rbuf.wp >= s_rbuf.limit)
//            s_rbuf.wp -= LOG_BUF_SIZE;
//        *s_rbuf.wp++ = '#';
//        if (s_rbuf.wp >= s_rbuf.limit)
//            s_rbuf.wp -= LOG_BUF_SIZE;
//        *s_rbuf.wp++ = '$';
//        if (s_rbuf.wp >= s_rbuf.limit)
//            s_rbuf.wp -= LOG_BUF_SIZE;
//        *s_rbuf.wp++ = '\n';
//        if (s_rbuf.wp >= s_rbuf.limit)
//            s_rbuf.wp -= LOG_BUF_SIZE;
        uint32_t i;

        if ((uint32_t)s_rbuf.wp >= (uint32_t)(&s_log_buf + 4)) {
            s_rbuf.wp -= 4 - size;
        } else {
            // xos_disable_interrupts();
            // tfp_printf("\rerror,s_rbuf.wp=%p\r\n", s_rbuf.wp);
            // while(1);
        }

        for(i=0; i<4; i++) {
            *s_rbuf.wp++ = FULL_TAG[i];
            if (s_rbuf.wp >= s_rbuf.limit)
                s_rbuf.wp -= LOG_BUF_SIZE;
        }

        //if (s_rbuf.wp == s_rbuf.rp)
        s_rbuf.buf_full = true;
        if (gie) { enable_GINT(); } // enable global interrupts
        goto MY_EXIT;
    }

    if (size2 == 0)
        size = size1;
    else if (size2 <= OVF_BUF_SIZE)
        size = size1 + size2;
    else
        size = size1 + OVF_BUF_SIZE;

    // ret = total bytes of printed characters
    // To print all characters, size is at least (val + 1)
    ret = tfp_vsnprintf(s_rbuf.wp, size, format, ap);
    if (ret >= size) {
        //WARNING: Too many characters to hold in the available log buffer!!
        //TODO: prompt "The printed text will be truncated..."?
        ret = size - 1;
    }

    // move write pointer, and reserve 1 more byte for '\0' when 1 log item is saved
    //s_rbuf.wp[ret] = ' '; // change '\0' to ' '
    s_rbuf.wp += ret; // + 1 // To save space, don't reserve 1 more byte for '\0'
    if (s_rbuf.wp >= s_rbuf.limit)
        s_rbuf.wp -= LOG_BUF_SIZE; // s_rbuf.limit - s_rbuf.rw_buf;

    // NEED move some characters from OVF_BUF to head of log buffer
    size = ret - size1; // + 1 // To save space, don't reserve 1 more byte for '\0'
    if (size > 0) {
        memcpy(s_rbuf.rw_buf, s_rbuf.limit, size);
    }

    if (s_rbuf.wp == s_rbuf.rp)
        s_rbuf.buf_full = true;

    if (gie) { enable_GINT(); } // enable global interrupts

MY_EXIT:
    // send event notification
    xos_event_set(&evt_log_print, 0x01);

//    if (gie) { enable_GINT(); } // enable global interrupts
    return ret;
}


static const char *sc_full_warning = "\n\n!!! LOG full, maybe miss data!!!\n\n";

void log_uart_flush(void)
{
    int32_t ret, len, len2, i;
    char *cur_wp, *cur_rp;
    const char *p;

    if (log_is_empty()) {
	    return;
    }

    cur_wp = s_rbuf.wp;
    cur_rp = s_rbuf.rp;

    len = cur_wp - cur_rp;
    if (len <= 0) {
	    len = s_rbuf.limit - cur_rp;
	    len2 = cur_wp - s_rbuf.rw_buf;
    } else {
	    len2 = 0;
    }

    // first part of len bytes
    for (i = 0, p = cur_rp; i < len; i++, p++) {
	if (*p != '\0')
	    put_ch_func(NULL, *p);
    } // end for len

    cur_rp += len;
    if (cur_rp == s_rbuf.limit)
	    cur_rp = s_rbuf.rw_buf;

    // update s_rbuf.rp & s_rbuf.buf_full here
    s_rbuf.rp = cur_rp;
    if (s_rbuf.buf_full)
	    s_rbuf.buf_full = false;

    // second part of len2 bytes
    for (i = 0, p = cur_rp; i < len2; i++, p++) {
        if (*p != '\0') {
            put_ch_func(NULL, *p);
        }
    } // end for len2

    if (len2 > 0) {
        // update s_rbuf.rp if necessary
        cur_rp += len2;
        s_rbuf.rp = cur_rp;
    }

    // print warning of full log buffer
    if (len + len2 > LOG_BUF_SIZE - MARGIN_SIZE) {
        for (p = sc_full_warning; *p != '\0'; p++) {
	        put_ch_func(NULL, *p);
        }
    }
}

static int32_t log_uart_print_func(void *arg, int32_t unused)
{
    int32_t ret, len, len2, i;
    char *cur_wp, *cur_rp;
    const char *p;

    while (true) {
        // wait event notification
        xos_event_wait_all(&evt_log_print, 0x01);

        // continue waiting if log buffer is empty
        if (log_is_empty())
            continue;

//        // acquire print MUTEX before
//        ret = xos_mutex_lock(&mtx_log_uart);
//        XOS_ASSERT (ret == XOS_OK);

        // take snapshots of s_rbuf.wp & s_rbuf.rp for later use,
        // so they will not change if current thread is interrupted by ISRs...
        cur_wp = s_rbuf.wp;
        cur_rp = s_rbuf.rp;

        len = cur_wp - cur_rp;
        if (len <= 0) {
            len = s_rbuf.limit - cur_rp;
            len2 = cur_wp - s_rbuf.rw_buf;
        } else {
            len2 = 0;
        }

        // first part of len bytes
        for (i=0, p=cur_rp; i<len; i++, p++) {
            if (*p != '\0')
                put_ch_func(NULL, *p);
        } // end for len

        cur_rp += len;
        if (cur_rp == s_rbuf.limit)
            cur_rp = s_rbuf.rw_buf;

        // update s_rbuf.rp & s_rbuf.buf_full here
        s_rbuf.rp = cur_rp;
        if (s_rbuf.buf_full)
            s_rbuf.buf_full = false;

        // second part of len2 bytes
        for (i=0, p=cur_rp; i<len2; i++, p++) {
            if (*p != '\0')
                put_ch_func(NULL, *p);
        } // end for len2

        if (len2 > 0) {
            // update s_rbuf.rp if necessary
            cur_rp += len2;
            s_rbuf.rp = cur_rp;
        }

        // print warning of full log buffer
        if (len + len2 > LOG_BUF_SIZE - MARGIN_SIZE) {
            for(p=sc_full_warning; *p!='\0'; p++)
                put_ch_func(NULL, *p);
        }

//        // release print MUTEX after
//        xos_mutex_unlock(&mtx_log_uart);

    } // end while

    return 0;
}


// NOTE:
// Use mutex (mtx_log_uart) to synchronize access to LOG UART print
// among general threads and log_uart_print thread.
// But the sequence of print actions of general threads and log_uart_print thread
// MAY not be guaranteed, so just let log_uart_print thread take charge LOG UART port,
// and other general threads and ISR handlers just call log_save_to_rbuf to "print"
// text into the log ring buffer...

static size_t log_write_to_rbuf(const uint8_t *data, size_t len)
{
    uint32_t size1, size2;
    size_t written;
    uint8_t gie = GINT_enabled();

    if (gie) { disable_GINT(); }

    size1 = log_free_size(&size2);
    written = len < size1 + size2 ? len : size1 + size2;
    if (written > 0) {
        size_t first = written < size1 ? written : size1;
        memcpy(s_rbuf.wp, data, first);
        s_rbuf.wp += first;
        if (s_rbuf.wp == s_rbuf.limit) {
            s_rbuf.wp = s_rbuf.rw_buf;
        }

        size_t second = written - first;
        if (second > 0) {
            memcpy(s_rbuf.wp, data + first, second);
            s_rbuf.wp += second;
        }

        if (s_rbuf.wp == s_rbuf.rp) {
            s_rbuf.buf_full = true;
        }
    }

    if (gie) { enable_GINT(); }
    if (written > 0) {
        xos_event_set(&evt_log_print, 0x01);
    }

    return written;
}

size_t logWrite(const void *data, size_t len)
{
    if (xos_started()) {
        return log_write_to_rbuf(data, len);
    }

    const uint8_t *bytes = data;
    for (size_t i = 0; i < len; i++) {
        put_ch_func(NULL, bytes[i]);
    }
    return len;
}

//void logDbg(const char* format, ...)
//{
//    va_list ap;
//    int32_t ret;
//
//    va_start(ap, format);
//    if(INTERRUPT_CONTEXT) {
//        log_save_to_rbuf(format, ap);
//    } else {
//        // acquire print MUTEX before
//        ret = xos_mutex_trylock(&mtx_log_uart);
//        if (ret == XOS_OK) {
//            tfp_vprintf(format, ap);
//
//            // release print MUTEX after
//            xos_mutex_unlock(&mtx_log_uart);
//        } else {
//            log_save_to_rbuf(format, ap);
//        }
//    }
//    va_end(ap);
//}

void logDbg(const char* format, ...)
{
    va_list ap;
    va_start(ap, format);
    if (xos_started()) { // save to log buffer if XOS is started
        log_save_to_rbuf(format, ap);
    } else { // print to UART port directly if XOS is not started
//        xos_mutex_lock(&mtx_log_uart);
        tfp_vprintf(format, ap);
//        xos_mutex_unlock(&mtx_log_uart);
    }
    va_end(ap);
}

void logDbg2(const char* format, va_list va)
{
    if (xos_started()) { // save to log buffer if XOS is started
        log_save_to_rbuf(format, va);
    } else { // print to UART port directly if XOS is not started
//        xos_mutex_lock(&mtx_log_uart);
        tfp_vprintf(format, va);
//        xos_mutex_unlock(&mtx_log_uart);
    }
}

void logInit(int dbg, uint32_t baudrate)
{
    int32_t ret;

    // initialize log ring buffer
    log_init_buffer();

    // create event to notify log_uart_print thread
    xos_event_create(&evt_log_print, 0x01, XOS_EVENT_AUTO_CLEAR);

//    // create mutex for exclusive access to LOG_UART
//    // TODO: use priority ceiling if use LOG_UART_PRIORITY (NOT 0) as the last parameter
//    ret = xos_mutex_create(&mtx_log_uart, XOS_MUTEX_WAIT_PRIORITY, 0);
//    if (ret != XOS_OK) {
//        xos_event_delete(&evt_log_print);
//        return;
//    }

    // create log_print thread
    ret = xos_thread_create(&tcb_log_uart_print,
                            0,
                            log_uart_print_func,
                            0,
                            "log_uart_print",
                            stk_log_uart_print,
                            LOG_UART_STACK_SIZE,
                            LOG_UART_PRIORITY,
                            0,
                            0); // TODO: XOS_THREAD_NO_CP?
    if (ret != XOS_OK) {
        xos_event_delete(&evt_log_print);
//        xos_mutex_delete(&mtx_log_uart);
        return;
    }

    // initialize LOG_UART
    put_ch_func = log_uart_init(dbg, baudrate);

    // print basic log info
    // logDbg("LOG print on UART %d, buffer: %d bytes, \r\n", dbg, LOG_BUF_SIZE);
}


#else // !XOS_USED

static putcf put_ch_func = NULL;

size_t logWrite(const void *data, size_t len)
{
    const uint8_t *bytes = data;
    for (size_t i = 0; i < len; i++) {
        put_ch_func(NULL, bytes[i]);
    }
    return len;
}

void logDbg(const char* format, ...)
{
    va_list ap;
    va_start(ap, format);
    tfp_vprintf(format, ap);
    va_end(ap);
}

void logDbg2(const char* format, va_list va)
{
    tfp_vprintf(format, va);
}

void logInit(int dbg, uint32_t baudrate)
{
    // initialize LOG_UART
    put_ch_func = log_uart_init(dbg, baudrate);
}

void log_uart_flush(void)
{

}

#endif // XOS_USED
