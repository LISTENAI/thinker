#include "play_ring_buffer.h"

#include <zephyr/logging/log.h>
LOG_MODULE_REGISTER(play_ring_buffer, CONFIG_LOG_DEFAULT_LEVEL);

K_MUTEX_DEFINE(ringbuf_mutex);
//初始化缓冲区
struct play_ring_buffer *play_ring_buffer_init(struct play_ring_buffer *ring_buf, uint8_t *buffer, unsigned int size)
{
    //struct play_ring_buffer *ring_buf = NULL;
    if (!buffer)
    {
        buffer = k_malloc(size);
        __ASSERT(buffer, "No memory");
        if (!buffer) {
            LOG_ERR("No memory");
            return NULL;
        }
    }

    if (!is_power_of_2(size))
    {
        LOG_ERR("size must be power of 2.");
        return ring_buf;
    }
    
    if (!ring_buf)
    {
        ring_buf = (struct play_ring_buffer *)k_malloc(sizeof(struct play_ring_buffer));
        if(!ring_buf)
        {
            LOG_ERR("Failed to alloct memory");
            return ring_buf;
        }
    }
    memset(ring_buf, 0, sizeof(struct play_ring_buffer));
    ring_buf->buffer = buffer;
    ring_buf->size = size;
    ring_buf->in = 0;
    ring_buf->out = 0;
    // ring_buf->ringbuff_sta = xEventGroupCreate();
    k_event_init(&ring_buf->ringbuff_sta);
    return ring_buf;
}

//重置缓冲区
void play_ring_buffer_reset(struct play_ring_buffer *ring_buf)
{
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    if (ring_buf)
    {
        if (ring_buf->buffer)
        {
            //memset(ring_buf->buffer, 0, ring_buf->size);
        }
        ring_buf->in = 0;
        ring_buf->out = 0;
        //vEventGroupDelete( ring_buf->ringbuff_sta );
        //ring_buf->ringbuff_sta = xEventGroupCreate();
    }
    k_mutex_unlock(&ringbuf_mutex);
}

//释放缓冲区
void play_ring_buffer_free(struct play_ring_buffer *ring_buf)
{
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    if (ring_buf)
    {
        if(ring_buf->buffer)
        {
            k_free(ring_buf->buffer);
        }
        k_free(ring_buf);
        ring_buf = NULL;
    }
    k_mutex_unlock(&ringbuf_mutex);
}

//缓冲区的长度
unsigned int __play_ring_buffer_len(const struct play_ring_buffer *ring_buf)
{
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    int ret = (ring_buf->in - ring_buf->out);
    k_mutex_unlock(&ringbuf_mutex);
    return ret;
}

//从缓冲区中取数据
static unsigned int __play_ring_buffer_get(struct play_ring_buffer *ring_buf, unsigned char *buffer, unsigned int size)
{
    if (!ring_buf || !buffer)
        return 0;
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    unsigned int len = 0;
    size = min(size, ring_buf->in - ring_buf->out);
    /* first get the data from fifo->out until the end of the buffer */
    len = min(size, ring_buf->size - (ring_buf->out & (ring_buf->size - 1)));
    memcpy(buffer, ring_buf->buffer + (ring_buf->out & (ring_buf->size - 1)), len);
    /* then get the rest (if any) from the beginning of the buffer */
    memcpy(buffer + len, ring_buf->buffer, size - len);
    ring_buf->out += size;
    k_mutex_unlock(&ringbuf_mutex);
    return size;
}

//向缓冲区中存放数据
unsigned int play_ring_buffer_put(struct play_ring_buffer *ring_buf, uint8_t *buffer, unsigned int size)
{
    if (!ring_buf || !buffer)
        return 0;
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    unsigned int len = 0;
    size = min(size, ring_buf->size - ring_buf->in + ring_buf->out);
    /* first put the data starting from fifo->in to buffer end */
    len = min(size, ring_buf->size - (ring_buf->in & (ring_buf->size - 1)));

    memcpy(ring_buf->buffer + (ring_buf->in & (ring_buf->size - 1)), buffer, len);
    /* then put the rest (if any) at the beginning of the buffer */
    memcpy(ring_buf->buffer, buffer + len, size - len);
    ring_buf->in += size;
    k_mutex_unlock(&ringbuf_mutex);
    return size;
}

unsigned int play_ring_buffer_len(const struct play_ring_buffer *ring_buf)
{
    unsigned int len = 0;
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    len = __play_ring_buffer_len(ring_buf);
    k_mutex_unlock(&ringbuf_mutex);
    return len;
}

unsigned int play_ring_buffer_avail(const struct play_ring_buffer *ring_buf)
{
    int availabe = 0;
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    availabe = ring_buf->size - play_ring_buffer_len(ring_buf);
    k_mutex_unlock(&ringbuf_mutex);
    return availabe;
}

unsigned int play_ring_buffer_get(struct play_ring_buffer *ring_buf, unsigned char *buffer, unsigned int size)
{
    unsigned int ret;
    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    ret = __play_ring_buffer_get(ring_buf, buffer, size);
    // buffer中没有数据
    if (ring_buf->in == ring_buf->out)
        ring_buf->in = ring_buf->out = 0;
    k_mutex_unlock(&ringbuf_mutex);
    return ret;
}


unsigned int play_ring_buffer_put_block(struct play_ring_buffer *ring_buf, uint8_t *buffer, unsigned int size, int wait_ms)
{
    if (!ring_buf || !buffer)
        return 0;

    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    int write_len = 0;
    int ret = 0;
    // EventBits_t uxBits;
    uint32_t uxBits;
    while(write_len < size)
    {
        ret = play_ring_buffer_put(ring_buf, buffer+write_len, size-write_len);
        if(ret > 0)
        {
            // xEventGroupSetBits(ring_buf->ringbuff_sta,RINGBUFF_CAN_GET);
            k_event_set(&ring_buf->ringbuff_sta, RINGBUFF_CAN_GET);
        }
        write_len += ret;
        if(write_len < size)
        {
            //xEventGroupWaitBits(ring_buf->ringbuff_sta, RINGBUFF_CAN_PUT, pdTRUE, pdFALSE, portMAX_DELAY);
            //to do：理论上应该等待portMAX_DELAY，但是为了阻塞在这里而不自知，暂定等待200ms.
            // uxBits = xEventGroupWaitBits(ring_buf->ringbuff_sta, RINGBUFF_CAN_PUT, pdTRUE, pdFALSE, pdMS_TO_TICKS(wait_ms));
            uxBits = k_event_wait(&ring_buf->ringbuff_sta, RINGBUFF_CAN_PUT, true, K_MSEC(wait_ms));
            if( ( wait_ms > 0) && ((uxBits & RINGBUFF_CAN_PUT) == 0))
            {
                k_mutex_unlock(&ringbuf_mutex);
                LOG_WRN("%s: wait for RINGBUFF_CAN_PUT bit time out!", __FUNCTION__);
                return write_len;
            }
        }

    }
    k_mutex_unlock(&ringbuf_mutex);
    return size;
}

unsigned int play_ring_buffer_get_block(struct play_ring_buffer *ring_buf, uint8_t *buffer, unsigned int size, int wait_ms)
{
    if (!ring_buf || !buffer)
        return 0;

    k_mutex_lock(&ringbuf_mutex, K_FOREVER);
    int read_len = 0;
    int ret = 0;
    // EventBits_t uxBits;
    uint32_t uxBits;

    while(read_len < size)
    {
        ret = play_ring_buffer_get(ring_buf, buffer+read_len, size-read_len);
        if(ret > 0)
        {
            // xEventGroupSetBits(ring_buf->ringbuff_sta,RINGBUFF_CAN_PUT);
            k_event_set(&ring_buf->ringbuff_sta, RINGBUFF_CAN_PUT);
        }
        read_len += ret;
        if(read_len < size)
        {
            //xEventGroupWaitBits(ring_buf->ringbuff_sta, RINGBUFF_CAN_GET, pdTRUE, pdFALSE, portMAX_DELAY);
            // uxBits = xEventGroupWaitBits(ring_buf->ringbuff_sta, RINGBUFF_CAN_GET, pdTRUE, pdFALSE, pdMS_TO_TICKS(wait_ms));
            uxBits = k_event_wait(&ring_buf->ringbuff_sta, RINGBUFF_CAN_GET, true, K_MSEC(wait_ms));
            if( ( wait_ms > 0) && ( (uxBits & RINGBUFF_CAN_GET) == 0) )
            {
                k_mutex_unlock(&ringbuf_mutex);
                LOG_WRN("%s: wait for RINGBUFF_CAN_GET bit time out!", __FUNCTION__);
                return read_len;
            }
        }
    }
    k_mutex_unlock(&ringbuf_mutex);
    return size;
}