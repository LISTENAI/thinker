#include "rpc_server.h"
#include "urpc_server.h"

#include "appinc.h"
#include <xtensa/xos.h>

#define OS_TICK_CYCLES	(xos_get_clock_freq()/100)
urpc_server_stub* RPC_Server_stub = NULL;
// 预留空槽, 在register-service和建立register-remoteObj时填充
urpc_endpoint RPC_Server_eps[] = {
    [0] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("ctrl_s") },
    // scan
    [1] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("service") },
    [2] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("stream") },
    [3] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("fence") },
    [4] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("scanservice") },
    // audio
    [5] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("aud_stream") },
    [6] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("comm") },
    [7] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("tts") },
    [8] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("trans") },
    [9] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("mic") },
    [10] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("res") },
    [11] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("disk_mem") },
    [12] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("comp_csp") },
    [13] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("comp_wsp") },
    [14] = { .handles = NULL, .handles_cnt = 0, .desc = URPC_DESC("comp_res") },
};

static urpc_cb urpc_srv_ctrl = { .endpoints = RPC_Server_eps, .ep_cnt = ARRSIZE(RPC_Server_eps) };

int8_t RPC_server_notify_cb(urpc_connection* conn, uint8_t chn)
{
    return _urpc_recv_notify_server(urpc_mbox_get_server_stub(), conn, chn);
}

void RPC_Server_init(void)
{
    RPC_Server_stub = urpc_mbox_get_server_stub();

    urpc_server_set_notify_cb(RPC_Server_stub, RPC_server_notify_cb);
    urpc_init_server(RPC_Server_stub, &urpc_srv_ctrl);
}

void RPC_Server_Start(void)
{
    int8_t ret;

    for(;;) {
        ret = urpc_accept(RPC_Server_stub);
        if (URPC_SUCCESS == ret) break;
        CLOGD("urpc_accept retry.\n");
        xos_thread_sleep(1 * OS_TICK_CYCLES);
    }

    CLOGI("urpc_accept succeed.");
}
