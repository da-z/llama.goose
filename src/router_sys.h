#pragma once
// llama.goose: Cross-platform (POSIX + Win32) router system helpers (TCP server, worker spawn/stop, detached SSE proxy, telemetry).
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <signal.h>
#include <sys/stat.h>

static volatile sig_atomic_t g_rt_stop = 0;

static void rt_wsa_once(void) {
    static int done = 0;
    if (!done) { WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa); done = 1; }
}

static BOOL WINAPI rt_ctrl_handler(DWORD ctrl) {
    (void)ctrl;
    g_rt_stop = 1;
    return TRUE;
}

static void rt_install_signals(void) {
    rt_wsa_once();
    SetConsoleCtrlHandler(rt_ctrl_handler, TRUE);
}

static int64_t rt_should_stop(void) { return g_rt_stop ? 1 : 0; }
static int64_t rt_now_ms(void) { return (int64_t)GetTickCount64(); }

static int64_t rt_now_hms(sl_u8 out) {
    SYSTEMTIME st;
    GetLocalTime(&st);
    char buf[16];
    int n = snprintf(buf, sizeof(buf), "%02d:%02d:%02d", (int)st.wHour, (int)st.wMinute, (int)st.wSecond);
    if (n < 0) return 0;
    int64_t cp = n < out.len ? n : out.len;
    memcpy(out.data, buf, (size_t)cp);
    return cp;
}

static void rt_sleep_ms(int64_t ms) {
    if (ms > 0) Sleep((DWORD)ms);
}

static int64_t rt_file_size(sl_u8 path) {
    char pbuf[1024];
    int64_t n = path.len < 1023 ? path.len : 1023;
    memcpy(pbuf, path.data, (size_t)n);
    pbuf[n] = '\0';
    struct __stat64 st;
    if (_stat64(pbuf, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

static int64_t rt_listen(int64_t port) {
    rt_wsa_once();
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return -1;
    BOOL one = TRUE;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { closesocket(fd); return -1; }
    if (listen(fd, 64) != 0) { closesocket(fd); return -1; }
    return (int64_t)fd;
}

static int64_t rt_accept_poll(int64_t srv_fd, int64_t timeout_ms) {
    WSAPOLLFD pfd;
    pfd.fd = (SOCKET)srv_fd;
    pfd.events = POLLRDNORM;
    pfd.revents = 0;
    int r = WSAPoll(&pfd, 1, (INT)timeout_ms);
    if (r <= 0) return -1;
    SOCKET cfd = accept((SOCKET)srv_fd, NULL, NULL);
    if (cfd == INVALID_SOCKET) return -1;
    BOOL one = TRUE;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
    DWORD tv_ms = 10000;
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv_ms, sizeof(tv_ms));
    return (int64_t)cfd;
}

static int64_t rt_read_http_req(int64_t fd, sl_u8 out_buf) {
    int64_t total = 0;
    int64_t hdr_end = -1;
    int64_t content_len = 0;
    while (total < out_buf.len) {
        int chunk = (out_buf.len - total) > 65536 ? 65536 : (int)(out_buf.len - total);
        int n = recv((SOCKET)fd, (char *)(out_buf.data + total), chunk, 0);
        if (n <= 0) break;
        total += (int64_t)n;
        if (hdr_end < 0 && total >= 4) {
            for (int64_t i = 0; i + 3 < total; i++) {
                if (out_buf.data[i] == '\r' && out_buf.data[i + 1] == '\n' &&
                    out_buf.data[i + 2] == '\r' && out_buf.data[i + 3] == '\n') {
                    hdr_end = i + 4;
                    for (int64_t j = 0; j + 15 < hdr_end; j++) {
                        if ((out_buf.data[j] == 'C' || out_buf.data[j] == 'c') &&
                            (out_buf.data[j + 8] == 'L' || out_buf.data[j + 8] == 'l') &&
                            out_buf.data[j + 7] == '-') {
                            const char *s = (const char *)(out_buf.data + j);
                            if (strncasecmp(s, "content-length:", 15) == 0) {
                                const char *p = s + 15;
                                while (*p == ' ' || *p == '\t') p++;
                                content_len = strtoll(p, NULL, 10);
                                if (content_len < 0) content_len = 0;
                                break;
                            }
                        }
                    }
                    break;
                }
            }
        }
        if (hdr_end >= 0 && total >= hdr_end + content_len) break;
    }
    return total;
}

static int64_t rt_write_all(int64_t fd, sl_u8 data) {
    int64_t off = 0;
    while (off < data.len) {
        int chunk = (data.len - off) > 65536 ? 65536 : (int)(data.len - off);
        int n = send((SOCKET)fd, (const char *)(data.data + off), chunk, 0);
        if (n <= 0) return -1;
        off += (int64_t)n;
    }
    return off;
}

static void rt_close_fd(int64_t fd) {
    if (fd >= 0) closesocket((SOCKET)fd);
}

static void rt_append_win_arg(char *dst, size_t cap, size_t *pos, const char *arg) {
    if (*pos + 4 >= cap) return;
    if (*pos > 0) dst[(*pos)++] = ' ';
    dst[(*pos)++] = '"';
    for (const char *p = arg; *p && *pos + 3 < cap; p++) {
        if (*p == '"') dst[(*pos)++] = '\\';
        dst[(*pos)++] = *p;
    }
    dst[(*pos)++] = '"';
    dst[*pos] = '\0';
}

static int64_t rt_spawn_worker(sl_u8 bin_path, sl_u8 args_nul) {
    char bin[1024];
    int64_t bn = bin_path.len < 1023 ? bin_path.len : 1023;
    memcpy(bin, bin_path.data, (size_t)bn);
    bin[bn] = '\0';
    char cmd[8192];
    size_t pos = 0;
    cmd[0] = '\0';
    rt_append_win_arg(cmd, sizeof(cmd), &pos, bin);
    int64_t p = 0;
    while (p < args_nul.len) {
        if (args_nul.data[p] != 0) {
            char tok[1024];
            int64_t ti = 0;
            while (p < args_nul.len && args_nul.data[p] != 0 && ti < 1023) tok[ti++] = (char)args_nul.data[p++];
            tok[ti] = '\0';
            rt_append_win_arg(cmd, sizeof(cmd), &pos, tok);
        }
        p++;
    }
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) return -1;
    CloseHandle(pi.hThread);
    return (int64_t)(uintptr_t)pi.hProcess;
}

static int64_t rt_proc_alive(int64_t pid) {
    if (pid <= 0) return 0;
    DWORD code = 0;
    if (!GetExitCodeProcess((HANDLE)(uintptr_t)pid, &code)) return 0;
    return code == STILL_ACTIVE ? 1 : 0;
}

static void rt_proc_stop(int64_t pid) {
    if (pid <= 0) return;
    HANDLE h = (HANDLE)(uintptr_t)pid;
    TerminateProcess(h, 0);
    WaitForSingleObject(h, 5000);
    CloseHandle(h);
}

static SOCKET rt_connect_local(int port, int timeout_sec) {
    rt_wsa_once();
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return INVALID_SOCKET;
    DWORD tv_ms = (DWORD)(timeout_sec * 1000);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv_ms, sizeof(tv_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv_ms, sizeof(tv_ms));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { closesocket(fd); return INVALID_SOCKET; }
    return fd;
}

static int64_t rt_check_worker_health(int64_t port) {
    SOCKET fd = rt_connect_local((int)port, 1);
    if (fd == INVALID_SOCKET) return 0;
    const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    send(fd, req, (int)strlen(req), 0);
    char buf[512];
    int n = recv(fd, buf, (int)sizeof(buf) - 1, 0);
    closesocket(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    return strstr(buf, "200") != NULL ? 1 : 0;
}

typedef struct {
    CRITICAL_SECTION mu;
    int init;
    int busy;
    int done_ready;
    int had_error;
    int is_stream;
    SOCKET client_fd;
    int worker_port;
    uint8_t *req_body;
    int64_t req_len;
    char model_id[128];
    char prompt_prev[160];
    char tail[8192];
    int64_t tail_len;
    char resp_prev[160];
    int64_t duration_ms;
} RtStreamJobWin;

static RtStreamJobWin g_rt_job_w;
static void rt_job_lock_init(void) {
    if (!g_rt_job_w.init) { InitializeCriticalSection(&g_rt_job_w.mu); g_rt_job_w.init = 1; }
}

static DWORD WINAPI rt_stream_thread_fn(LPVOID arg) {
    (void)arg;
    int64_t t0 = rt_now_ms();
    SOCKET cfd = g_rt_job_w.client_fd;
    int wport = g_rt_job_w.worker_port;
    uint8_t *body = g_rt_job_w.req_body;
    int64_t blen = g_rt_job_w.req_len;
    int had_err = 0;

    SOCKET wfd = rt_connect_local(wport, 300);
    if (wfd == INVALID_SOCKET) {
        const char *err = "HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{\"error\":\"worker_unreachable\"}\n";
        send(cfd, err, (int)strlen(err), 0);
        had_err = 1;
    } else {
        char hdr[512];
        int hlen = snprintf(hdr, sizeof(hdr),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %lld\r\nConnection: close\r\n\r\n",
            wport, (long long)blen);
        send(wfd, hdr, hlen, 0);
        int64_t sent = 0;
        while (sent < blen) {
            int ch = (blen - sent) > 65536 ? 65536 : (int)(blen - sent);
            int n = send(wfd, (const char *)(body + sent), ch, 0);
            if (n <= 0) { had_err = 1; break; }
            sent += n;
        }
        char tail_ring[8192];
        int64_t tail_len = 0;
        char buf[4096];
        int n;
        while ((n = recv(wfd, buf, sizeof(buf), 0)) > 0) {
            int off = 0;
            while (off < n) {
                int w = send(cfd, buf + off, n - off, 0);
                if (w <= 0) break;
                off += w;
            }
            if (n >= (int)sizeof(tail_ring)) {
                memcpy(tail_ring, buf + n - sizeof(tail_ring), sizeof(tail_ring));
                tail_len = sizeof(tail_ring);
            } else if (tail_len + n <= (int64_t)sizeof(tail_ring)) {
                memcpy(tail_ring + tail_len, buf, (size_t)n);
                tail_len += n;
            } else {
                int64_t keep = (int64_t)sizeof(tail_ring) - n;
                memmove(tail_ring, tail_ring + (tail_len - keep), (size_t)keep);
                memcpy(tail_ring + keep, buf, (size_t)n);
                tail_len = sizeof(tail_ring);
            }
        }
        closesocket(wfd);
        EnterCriticalSection(&g_rt_job_w.mu);
        memcpy(g_rt_job_w.tail, tail_ring, (size_t)tail_len);
        g_rt_job_w.tail_len = tail_len;
        LeaveCriticalSection(&g_rt_job_w.mu);
    }
    closesocket(cfd);
    free(body);
    EnterCriticalSection(&g_rt_job_w.mu);
    g_rt_job_w.req_body = NULL;
    g_rt_job_w.req_len = 0;
    g_rt_job_w.had_error = had_err;
    g_rt_job_w.duration_ms = rt_now_ms() - t0;
    g_rt_job_w.busy = 0;
    g_rt_job_w.done_ready = 1;
    LeaveCriticalSection(&g_rt_job_w.mu);
    return 0;
}

static int64_t rt_stream_is_busy(void) {
    rt_job_lock_init();
    EnterCriticalSection(&g_rt_job_w.mu);
    int b = g_rt_job_w.busy;
    LeaveCriticalSection(&g_rt_job_w.mu);
    return b ? 1 : 0;
}

static int64_t rt_stream_start(int64_t client_fd, int64_t worker_port, sl_u8 req_body, sl_u8 model_id, sl_u8 prompt_prev, int64_t is_stream) {
    rt_job_lock_init();
    EnterCriticalSection(&g_rt_job_w.mu);
    if (g_rt_job_w.busy) { LeaveCriticalSection(&g_rt_job_w.mu); return -1; }
    uint8_t *cp = (uint8_t *)malloc((size_t)(req_body.len > 0 ? req_body.len : 1));
    if (!cp) { LeaveCriticalSection(&g_rt_job_w.mu); return -1; }
    if (req_body.len > 0) memcpy(cp, req_body.data, (size_t)req_body.len);
    g_rt_job_w.client_fd = (SOCKET)client_fd;
    g_rt_job_w.worker_port = (int)worker_port;
    g_rt_job_w.req_body = cp;
    g_rt_job_w.req_len = req_body.len;
    g_rt_job_w.is_stream = (int)is_stream;
    g_rt_job_w.had_error = 0;
    g_rt_job_w.tail_len = 0;
    g_rt_job_w.resp_prev[0] = '\0';
    int64_t mn = model_id.len < 127 ? model_id.len : 127;
    memcpy(g_rt_job_w.model_id, model_id.data, (size_t)mn);
    g_rt_job_w.model_id[mn] = '\0';
    int64_t pn = prompt_prev.len < 159 ? prompt_prev.len : 159;
    memcpy(g_rt_job_w.prompt_prev, prompt_prev.data, (size_t)pn);
    g_rt_job_w.prompt_prev[pn] = '\0';
    g_rt_job_w.busy = 1;
    g_rt_job_w.done_ready = 0;
    LeaveCriticalSection(&g_rt_job_w.mu);
    HANDLE th = CreateThread(NULL, 0, rt_stream_thread_fn, NULL, 0, NULL);
    if (!th) {
        free(cp);
        EnterCriticalSection(&g_rt_job_w.mu);
        g_rt_job_w.busy = 0;
        g_rt_job_w.req_body = NULL;
        LeaveCriticalSection(&g_rt_job_w.mu);
        return -1;
    }
    CloseHandle(th);
    return 0;
}

static int64_t rt_stream_take_done(sl_u8 out_model, sl_u8 out_prompt, sl_u8 out_tail, sl_u8 out_prev, sl_i64 out_flags) {
    rt_job_lock_init();
    EnterCriticalSection(&g_rt_job_w.mu);
    if (!g_rt_job_w.done_ready) { LeaveCriticalSection(&g_rt_job_w.mu); return 0; }
    g_rt_job_w.done_ready = 0;
    int64_t mn = (int64_t)strlen(g_rt_job_w.model_id);
    if (mn > out_model.len) mn = out_model.len;
    memcpy(out_model.data, g_rt_job_w.model_id, (size_t)mn);
    int64_t pn = (int64_t)strlen(g_rt_job_w.prompt_prev);
    if (pn > out_prompt.len) pn = out_prompt.len;
    memcpy(out_prompt.data, g_rt_job_w.prompt_prev, (size_t)pn);
    int64_t tn = g_rt_job_w.tail_len;
    if (tn > out_tail.len) tn = out_tail.len;
    memcpy(out_tail.data, g_rt_job_w.tail, (size_t)tn);
    int64_t rn = (int64_t)strlen(g_rt_job_w.resp_prev);
    if (rn > out_prev.len) rn = out_prev.len;
    memcpy(out_prev.data, g_rt_job_w.resp_prev, (size_t)rn);
    if (out_flags.len >= 7) {
        out_flags.data[0] = g_rt_job_w.duration_ms;
        out_flags.data[1] = g_rt_job_w.had_error;
        out_flags.data[2] = g_rt_job_w.is_stream;
        out_flags.data[3] = mn;
        out_flags.data[4] = pn;
        out_flags.data[5] = tn;
        out_flags.data[6] = rn;
    }
    LeaveCriticalSection(&g_rt_job_w.mu);
    return 1;
}

static int64_t rt_run_cmd_capture_win(char *cmd, sl_u8 out_buf, DWORD timeout_ms) {
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hRead = NULL, hWrite = NULL;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0)) return -1;
    SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hWrite;
    si.hStdError = hWrite;
    BOOL ok = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    CloseHandle(hWrite);
    if (!ok) { CloseHandle(hRead); return -1; }
    int64_t total = 0;
    DWORD nr = 0;
    while (total < out_buf.len) {
        DWORD ch = (out_buf.len - total) > 65536 ? 65536 : (DWORD)(out_buf.len - total);
        if (!ReadFile(hRead, out_buf.data + total, ch, &nr, NULL) || nr == 0) break;
        total += (int64_t)nr;
    }
    char drain[2048];
    while (ReadFile(hRead, drain, sizeof(drain), &nr, NULL) && nr > 0) {}
    CloseHandle(hRead);
    WaitForSingleObject(pi.hProcess, timeout_ms);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return code == 0 ? total : -1;
}

static int64_t rt_poll_gpu_csv(sl_u8 out_csv) {
    char cmd[] = "nvidia-smi.exe --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.gr,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits";
    int64_t n = rt_run_cmd_capture_win(cmd, out_csv, 3000);
    return n > 0 ? n : 0;
}

static int64_t rt_read_host_hw(sl_i64 out_nums, sl_u8 out_cpu) {
    if (out_nums.len >= 3) {
        MEMORYSTATUSEX ms;
        memset(&ms, 0, sizeof(ms));
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        out_nums.data[0] = (int64_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
        out_nums.data[1] = (int64_t)((ms.ullTotalPhys - ms.ullAvailPhys) / (1024ULL * 1024ULL));
        out_nums.data[2] = (int64_t)si.dwNumberOfProcessors;
    }
    const char *cpu = "Windows x86_64 CPU";
    int64_t n = (int64_t)strlen(cpu);
    if (n > out_cpu.len) n = out_cpu.len;
    memcpy(out_cpu.data, cpu, (size_t)n);
    return n;
}

static int64_t rt_http_post_form(sl_u8 url, sl_u8 form_body, sl_u8 out_body) {
    if (url.len <= 7 || url.len >= 1024 || form_body.len >= 2048) return -1;
    char ubuf[1024], fbuf[2048], cmd[4096];
    memcpy(ubuf, url.data, (size_t)url.len); ubuf[url.len] = '\0';
    memcpy(fbuf, form_body.data, (size_t)form_body.len); fbuf[form_body.len] = '\0';
    snprintf(cmd, sizeof(cmd),
        "curl.exe -sS -L --compressed --max-time 10 --max-filesize 524288 -X POST "
        "-H \"Content-Type: application/x-www-form-urlencoded\" --data \"%s\" -- \"%s\"", fbuf, ubuf);
    return rt_run_cmd_capture_win(cmd, out_body, 12000);
}

static int64_t rt_now_ymd(sl_u8 out) {
    if (out.len < 11) return 0;
    SYSTEMTIME st;
    GetLocalTime(&st);
    int n = snprintf((char *)out.data, (size_t)out.len, "%04d-%02d-%02d",
                     (int)st.wYear, (int)st.wMonth, (int)st.wDay);
    return n > 0 ? (int64_t)n : 0;
}

static int64_t rt_run_self_capture(sl_u8 args_nul, sl_u8 out_buf) {
    char exe[1024];
    DWORD n = GetModuleFileNameA(NULL, exe, sizeof(exe) - 1);
    if (n == 0 || n >= sizeof(exe) - 1) return -1;
    exe[n] = '\0';
    char cmd[8192];
    size_t pos = 0;
    cmd[0] = '\0';
    rt_append_win_arg(cmd, sizeof(cmd), &pos, exe);
    int64_t p = 0;
    while (p < args_nul.len) {
        if (args_nul.data[p] != 0) {
            char tok[1024];
            int64_t ti = 0;
            while (p < args_nul.len && args_nul.data[p] != 0 && ti < 1023) tok[ti++] = (char)args_nul.data[p++];
            tok[ti] = '\0';
            rt_append_win_arg(cmd, sizeof(cmd), &pos, tok);
        }
        p++;
    }
    return rt_run_cmd_capture_win(cmd, out_buf, 600000);
}

#else
// POSIX implementation
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <signal.h>
#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

static volatile sig_atomic_t g_rt_stop = 0;

static void rt_sig_handler(int sig) {
    (void)sig;
    g_rt_stop = 1;
}

static void rt_install_signals(void) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = rt_sig_handler;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

static int64_t rt_should_stop(void) {
    return g_rt_stop ? 1 : 0;
}

static int64_t rt_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

static int64_t rt_now_hms(sl_u8 out) {
    time_t t = time(NULL);
    struct tm lt;
    localtime_r(&t, &lt);
    char buf[16];
    int n = snprintf(buf, sizeof(buf), "%02d:%02d:%02d", lt.tm_hour, lt.tm_min, lt.tm_sec);
    if (n < 0) return 0;
    int64_t cp = n < out.len ? n : out.len;
    memcpy(out.data, buf, (size_t)cp);
    return cp;
}

static void rt_sleep_ms(int64_t ms) {
    if (ms <= 0) return;
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000;
    nanosleep(&ts, NULL);
}

static int64_t rt_file_size(sl_u8 path) {
    char pbuf[1024];
    int64_t n = path.len < 1023 ? path.len : 1023;
    memcpy(pbuf, path.data, (size_t)n);
    pbuf[n] = '\0';
    struct stat st;
    if (stat(pbuf, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

static int64_t rt_listen(int64_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 64) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
}

static int64_t rt_accept_poll(int64_t srv_fd, int64_t timeout_ms) {
    struct pollfd pfd;
    pfd.fd = (int)srv_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int r = poll(&pfd, 1, (int)timeout_ms);
    if (r <= 0) return -1;
    int cfd = accept((int)srv_fd, NULL, NULL);
    if (cfd < 0) return -1;
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv;
    tv.tv_sec = 10;
    tv.tv_usec = 0;
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    return (int64_t)cfd;
}

// Read a full HTTP/1.1 request (headers + Content-Length body) into out_buf.
// Returns total bytes read, or <= 0 on EOF/error.
static int64_t rt_read_http_req(int64_t fd, sl_u8 out_buf) {
    int64_t total = 0;
    int64_t cap = out_buf.len;
    int64_t hdr_end = -1;
    int64_t content_len = 0;
    while (total < cap) {
        ssize_t n = read((int)fd, out_buf.data + total, (size_t)(cap - total));
        if (n <= 0) break;
        total += (int64_t)n;
        if (hdr_end < 0 && total >= 4) {
            for (int64_t i = 0; i <= total - 4; i++) {
                if (out_buf.data[i] == '\r' && out_buf.data[i + 1] == '\n' &&
                    out_buf.data[i + 2] == '\r' && out_buf.data[i + 3] == '\n') {
                    hdr_end = i + 4;
                    // Parse Content-Length (case-insensitive)
                    for (int64_t k = 0; k < i; k++) {
                        if ((k == 0 || out_buf.data[k - 1] == '\n') && i - k > 15) {
                            if (strncasecmp((const char *)(out_buf.data + k), "Content-Length:", 15) == 0) {
                                int64_t p = k + 15;
                                while (p < i && (out_buf.data[p] == ' ' || out_buf.data[p] == '\t')) p++;
                                int64_t cl = 0;
                                while (p < i && out_buf.data[p] >= '0' && out_buf.data[p] <= '9') {
                                    cl = cl * 10 + (out_buf.data[p] - '0');
                                    p++;
                                }
                                content_len = cl;
                                break;
                            }
                        }
                    }
                    break;
                }
            }
        }
        if (hdr_end >= 0 && total >= hdr_end + content_len) break;
    }
    return total;
}

static int64_t rt_write_all(int64_t fd, sl_u8 data) {
    int64_t off = 0;
    while (off < data.len) {
        ssize_t n = write((int)fd, data.data + off, (size_t)(data.len - off));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        off += (int64_t)n;
    }
    return off;
}

static void rt_close_fd(int64_t fd) {
    if (fd >= 0) close((int)fd);
}

// Spawn worker process: bin_path + NUL-separated args in args_nul (len = args_nul.len).
static int64_t rt_spawn_worker(sl_u8 bin_path, sl_u8 args_nul) {
    char bbuf[1024];
    int64_t bl = bin_path.len < 1023 ? bin_path.len : 1023;
    memcpy(bbuf, bin_path.data, (size_t)bl);
    bbuf[bl] = '\0';

    char *arg_copy = (char *)malloc((size_t)(args_nul.len + 2));
    if (!arg_copy) return -1;
    memcpy(arg_copy, args_nul.data, (size_t)args_nul.len);
    arg_copy[args_nul.len] = '\0';

    char *argv[64];
    int argc = 0;
    argv[argc++] = bbuf;
    int64_t p = 0;
    while (p < args_nul.len && argc < 62) {
        while (p < args_nul.len && arg_copy[p] == '\0') p++;
        if (p >= args_nul.len) break;
        argv[argc++] = arg_copy + p;
        while (p < args_nul.len && arg_copy[p] != '\0') p++;
    }
    argv[argc] = NULL;

    pid_t pid = fork();
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        execvp(bbuf, argv);
        _exit(127);
    }
    free(arg_copy);
    return (int64_t)pid;
}

static int64_t rt_proc_alive(int64_t pid) {
    if (pid <= 0) return 0;
    int status = 0;
    pid_t r = waitpid((pid_t)pid, &status, WNOHANG);
    if (r == 0) return 1;
    return 0;
}

static void rt_proc_stop(int64_t pid) {
    if (pid <= 0) return;
    if (!rt_proc_alive(pid)) return;
    kill((pid_t)pid, SIGTERM);
    for (int i = 0; i < 20; i++) {
        if (!rt_proc_alive(pid)) return;
        rt_sleep_ms(100);
    }
    kill((pid_t)pid, SIGKILL);
    int status = 0;
    waitpid((pid_t)pid, &status, 0);
}

static int rt_connect_local(int port, int timeout_sec) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv;
    tv.tv_sec = timeout_sec;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

// Check if worker on 127.0.0.1:port responds 200 to GET /v1/health.
static int64_t rt_check_worker_health(int64_t port) {
    int fd = rt_connect_local((int)port, 2);
    if (fd < 0) return 0;
    const char *req = "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    ssize_t wn = write(fd, req, strlen(req));
    if (wn <= 0) { close(fd); return 0; }
    char buf[256];
    ssize_t rn = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (rn <= 0) return 0;
    buf[rn] = '\0';
    return strstr(buf, "200") != NULL ? 1 : 0;
}

// Detached streaming proxy thread for POST /v1/chat/completions so main loop stays responsive.
typedef struct {
    pthread_mutex_t mu;
    int busy;
    int done;
    int status;
    int is_stream;
    int client_fd;
    int worker_port;
    char *req_body;
    size_t req_len;
    char model_id[128];
    char prompt_preview[256];
    char tail_json[4096];
    size_t tail_len;
    char resp_preview[512];
    size_t prev_len;
} RtStreamJob;

static RtStreamJob g_rt_job = { PTHREAD_MUTEX_INITIALIZER, 0, 0, 0, 0, -1, 0, NULL, 0, {0}, {0}, {0}, 0, {0}, 0 };

static void *rt_stream_thread_fn(void *arg) {
    (void)arg;
    int cfd = g_rt_job.client_fd;
    int wport = g_rt_job.worker_port;
    int wfd = rt_connect_local(wport, 300);
    int status = 502;
    char tail_buf[4096];
    size_t tail_len = 0;
    char prev_buf[512];
    size_t prev_len = 0;

    if (wfd < 0) {
        const char *err = "HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 43\r\n\r\n{\"error\":{\"message\":\"Worker unreachable\"}}";
        ssize_t _w = write(cfd, err, strlen(err));
        (void)_w;
    } else {
        char hdr[512];
        int hlen = snprintf(
            hdr, sizeof(hdr),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            wport, g_rt_job.req_len
        );
        size_t off = 0;
        while (off < (size_t)hlen) {
            ssize_t n = write(wfd, hdr + off, (size_t)hlen - off);
            if (n <= 0) break;
            off += (size_t)n;
        }
        off = 0;
        while (off < g_rt_job.req_len) {
            ssize_t n = write(wfd, g_rt_job.req_body + off, g_rt_job.req_len - off);
            if (n <= 0) break;
            off += (size_t)n;
        }

        char buf[4096];
        int first = 1;
        while (1) {
            ssize_t rn = read(wfd, buf, sizeof(buf));
            if (rn <= 0) break;
            if (first) {
                first = 0;
                const char *sp = (const char *)memchr(buf, ' ', (size_t)rn);
                if (sp && (sp + 3) < (buf + rn)) status = atoi(sp + 1);
            }
            // Forward immediately to client
            ssize_t woff = 0;
            while (woff < rn) {
                ssize_t wn = write(cfd, buf + woff, (size_t)(rn - woff));
                if (wn <= 0) break;
                woff += wn;
            }
            // Keep rolling tail (last 4095 bytes) for usage/timings extraction
            if ((size_t)rn >= sizeof(tail_buf) - 1) {
                memcpy(tail_buf, buf + rn - (sizeof(tail_buf) - 1), sizeof(tail_buf) - 1);
                tail_len = sizeof(tail_buf) - 1;
            } else {
                if (tail_len + (size_t)rn > sizeof(tail_buf) - 1) {
                    size_t drop = tail_len + (size_t)rn - (sizeof(tail_buf) - 1);
                    memmove(tail_buf, tail_buf + drop, tail_len - drop);
                    tail_len -= drop;
                }
                memcpy(tail_buf + tail_len, buf, (size_t)rn);
                tail_len += (size_t)rn;
            }
            if (prev_len < sizeof(prev_buf) - 1) {
                size_t cp = (size_t)rn < (sizeof(prev_buf) - 1 - prev_len) ? (size_t)rn : (sizeof(prev_buf) - 1 - prev_len);
                memcpy(prev_buf + prev_len, buf, cp);
                prev_len += cp;
            }
        }
        close(wfd);
    }

    close(cfd);
    free(g_rt_job.req_body);
    g_rt_job.req_body = NULL;

    pthread_mutex_lock(&g_rt_job.mu);
    g_rt_job.status = status;
    g_rt_job.tail_len = tail_len;
    if (tail_len > 0) memcpy(g_rt_job.tail_json, tail_buf, tail_len);
    g_rt_job.tail_json[tail_len] = '\0';
    g_rt_job.prev_len = prev_len;
    if (prev_len > 0) memcpy(g_rt_job.resp_preview, prev_buf, prev_len);
    g_rt_job.resp_preview[prev_len] = '\0';
    g_rt_job.done = 1;
    g_rt_job.busy = 0;
    pthread_mutex_unlock(&g_rt_job.mu);
    return NULL;
}

static int64_t rt_stream_is_busy(void) {
    pthread_mutex_lock(&g_rt_job.mu);
    int b = g_rt_job.busy;
    pthread_mutex_unlock(&g_rt_job.mu);
    return b ? 1 : 0;
}

static int64_t rt_stream_start(int64_t client_fd, int64_t worker_port, sl_u8 req_body, sl_u8 model_id, sl_u8 prompt_prev, int64_t is_stream) {
    pthread_mutex_lock(&g_rt_job.mu);
    if (g_rt_job.busy) {
        pthread_mutex_unlock(&g_rt_job.mu);
        return 0;
    }
    char *copy = (char *)malloc((size_t)(req_body.len + 1));
    if (!copy) {
        pthread_mutex_unlock(&g_rt_job.mu);
        return 0;
    }
    memcpy(copy, req_body.data, (size_t)req_body.len);
    copy[req_body.len] = '\0';

    g_rt_job.busy = 1;
    g_rt_job.done = 0;
    g_rt_job.status = 0;
    g_rt_job.is_stream = is_stream ? 1 : 0;
    g_rt_job.client_fd = (int)client_fd;
    g_rt_job.worker_port = (int)worker_port;
    g_rt_job.req_body = copy;
    g_rt_job.req_len = (size_t)req_body.len;

    int64_t ml = model_id.len < 127 ? model_id.len : 127;
    memcpy(g_rt_job.model_id, model_id.data, (size_t)ml);
    g_rt_job.model_id[ml] = '\0';

    int64_t pl = prompt_prev.len < 255 ? prompt_prev.len : 255;
    memcpy(g_rt_job.prompt_preview, prompt_prev.data, (size_t)pl);
    g_rt_job.prompt_preview[pl] = '\0';

    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    int rc = pthread_create(&th, &attr, rt_stream_thread_fn, NULL);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        free(copy);
        g_rt_job.req_body = NULL;
        g_rt_job.busy = 0;
        pthread_mutex_unlock(&g_rt_job.mu);
        return 0;
    }
    pthread_mutex_unlock(&g_rt_job.mu);
    return 1;
}

// Poll completed stream job. Returns HTTP status (>0) if a job just finished, else 0.
static int64_t rt_stream_take_done(sl_u8 out_model, sl_u8 out_prompt, sl_u8 out_tail, sl_u8 out_prev, sl_i64 out_flags) {
    pthread_mutex_lock(&g_rt_job.mu);
    if (!g_rt_job.done) {
        pthread_mutex_unlock(&g_rt_job.mu);
        return 0;
    }
    int st = g_rt_job.status;
    if (out_flags.len >= 3) {
        out_flags.data[0] = g_rt_job.is_stream;
        out_flags.data[1] = (int64_t)g_rt_job.tail_len;
        out_flags.data[2] = (int64_t)g_rt_job.prev_len;
    }
    size_t ml = strlen(g_rt_job.model_id);
    if (out_model.len > 1) {
        size_t cp = ml < (size_t)(out_model.len - 1) ? ml : (size_t)(out_model.len - 1);
        memcpy(out_model.data, g_rt_job.model_id, cp);
        out_model.data[cp] = 0;
    }
    size_t pl = strlen(g_rt_job.prompt_preview);
    if (out_prompt.len > 1) {
        size_t cp = pl < (size_t)(out_prompt.len - 1) ? pl : (size_t)(out_prompt.len - 1);
        memcpy(out_prompt.data, g_rt_job.prompt_preview, cp);
        out_prompt.data[cp] = 0;
    }
    if (out_tail.len > 0 && g_rt_job.tail_len > 0) {
        size_t cp = g_rt_job.tail_len < (size_t)out_tail.len ? g_rt_job.tail_len : (size_t)out_tail.len;
        memcpy(out_tail.data, g_rt_job.tail_json, cp);
        if (out_flags.len >= 2) out_flags.data[1] = (int64_t)cp;
    }
    if (out_prev.len > 0 && g_rt_job.prev_len > 0) {
        size_t cp = g_rt_job.prev_len < (size_t)out_prev.len ? g_rt_job.prev_len : (size_t)out_prev.len;
        memcpy(out_prev.data, g_rt_job.resp_preview, cp);
        if (out_flags.len >= 3) out_flags.data[2] = (int64_t)cp;
    }
    g_rt_job.done = 0;
    pthread_mutex_unlock(&g_rt_job.mu);
    return st > 0 ? st : 200;
}

// Poll nvidia-smi CSV telemetry (returns byte length, or 0 on failure).
static int64_t rt_poll_gpu_csv(sl_u8 out_csv) {
    int pfd[2];
    if (pipe(pfd) != 0) return 0;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return 0; }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) { dup2(dn, STDIN_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        close(pfd[1]);
        char *argv[] = {
            (char *)"nvidia-smi",
            (char *)"--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks.current.graphics,clocks.max.graphics,clocks.current.memory,clocks.max.memory",
            (char *)"--format=csv,noheader,nounits",
            NULL
        };
        execvp("nvidia-smi", argv);
        _exit(127);
    }
    close(pfd[1]);
    int64_t n = 0;
    while (n < out_csv.len - 1) {
        ssize_t r = read(pfd[0], out_csv.data + n, (size_t)(out_csv.len - 1 - n));
        if (r <= 0) break;
        n += (int64_t)r;
    }
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 0;
    while (n > 0 && (out_csv.data[n - 1] == '\n' || out_csv.data[n - 1] == '\r')) n--;
    out_csv.data[n] = 0;
    return n;
}

// Read RAM used/total (in tenths of GB) and CPU threads into out_nums[0..2], CPU model into out_cpu.
static int64_t rt_read_host_hw(sl_i64 out_nums, sl_u8 out_cpu) {
    long total_kb = 0, avail_kb = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "MemTotal:", 9) == 0) total_kb = atol(line + 9);
            else if (strncmp(line, "MemAvailable:", 13) == 0) avail_kb = atol(line + 13);
        }
        fclose(f);
    }
    int64_t total_t = (int64_t)((double)total_kb / 104857.6 + 0.5);
    int64_t used_t = (int64_t)((double)(total_kb - avail_kb) / 104857.6 + 0.5);
    if (out_nums.len >= 3) {
        out_nums.data[0] = used_t;
        out_nums.data[1] = total_t;
        out_nums.data[2] = (int64_t)sysconf(_SC_NPROCESSORS_ONLN);
    }
    int64_t clen = 0;
    FILE *cf = fopen("/proc/cpuinfo", "r");
    if (cf) {
        char line[256];
        while (fgets(line, sizeof(line), cf)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *col = strchr(line, ':');
                if (col) {
                    col++;
                    while (*col == ' ' || *col == '\t') col++;
                    size_t l = strlen(col);
                    while (l > 0 && (col[l - 1] == '\n' || col[l - 1] == '\r')) l--;
                    clen = (int64_t)l < out_cpu.len ? (int64_t)l : out_cpu.len;
                    memcpy(out_cpu.data, col, (size_t)clen);
                }
                break;
            }
        }
        fclose(cf);
    }
    return clen;
}

// POST application/x-www-form-urlencoded to a public HTTPS URL (e.g. DuckDuckGo Lite).
static int64_t rt_http_post_form(sl_u8 url, sl_u8 form_body, sl_u8 out_body) {
    if (url.len <= 7 || url.len >= 2048 || form_body.len >= 2048) return -1;
    char ubuf[2048];
    memcpy(ubuf, url.data, (size_t)url.len);
    ubuf[url.len] = '\0';
    char fbuf[2048];
    memcpy(fbuf, form_body.data, (size_t)form_body.len);
    fbuf[form_body.len] = '\0';

    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return -1; }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) { dup2(dn, STDIN_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        close(pfd[1]);
        char *argv[] = {
            (char *)"curl",
            (char *)"-sS",
            (char *)"-L",
            (char *)"--compressed",
            (char *)"--max-time", (char *)"10",
            (char *)"--max-filesize", (char *)"524288",
            (char *)"-A", (char *)"Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
            (char *)"-X", (char *)"POST",
            (char *)"-H", (char *)"Content-Type: application/x-www-form-urlencoded",
            (char *)"--data", fbuf,
            (char *)"--",
            ubuf,
            NULL
        };
        execvp("curl", argv);
        _exit(127);
    }
    close(pfd[1]);
    int64_t total = 0;
    while (total < out_body.len) {
        ssize_t n = read(pfd[0], out_body.data + total, (size_t)(out_body.len - total));
        if (n <= 0) break;
        total += (int64_t)n;
    }
    char drain[2048];
    while (read(pfd[0], drain, sizeof(drain)) > 0) {}
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return -1;
    return total;
}

static int64_t rt_now_ymd(sl_u8 out) {
    if (out.len < 11) return 0;
    time_t t = time(NULL);
    struct tm tmv;
    localtime_r(&t, &tmv);
    int n = snprintf((char *)out.data, (size_t)out.len, "%04d-%02d-%02d",
                     tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday);
    return n > 0 ? (int64_t)n : 0;
}

static int64_t rt_run_self_capture(sl_u8 args_nul, sl_u8 out_buf) {
    char exe[1024];
#if defined(__APPLE__)
    uint32_t sz = sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) != 0) return -1;
#else
    ssize_t rl = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (rl <= 0) return -1;
    exe[rl] = '\0';
#endif
    char *copy = (char *)malloc((size_t)args_nul.len + 2);
    if (!copy) return -1;
    if (args_nul.len > 0) memcpy(copy, args_nul.data, (size_t)args_nul.len);
    copy[args_nul.len] = '\0';
    copy[args_nul.len + 1] = '\0';

    char *argv[64];
    int argc = 0;
    argv[argc++] = exe;
    int64_t p = 0;
    while (p < args_nul.len && argc < 62) {
        if (copy[p] != '\0') {
            argv[argc++] = copy + p;
            while (p < args_nul.len && copy[p] != '\0') p++;
        }
        p++;
    }
    argv[argc] = NULL;

    int pfd[2];
    if (pipe(pfd) != 0) { free(copy); return -1; }
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); free(copy); return -1; }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) { dup2(dn, STDIN_FILENO); close(dn); }
        execv(exe, argv);
        _exit(127);
    }
    close(pfd[1]);
    int64_t total = 0;
    while (total < out_buf.len) {
        ssize_t n = read(pfd[0], out_buf.data + total, (size_t)(out_buf.len - total));
        if (n <= 0) break;
        total += (int64_t)n;
    }
    char drain[2048];
    while (read(pfd[0], drain, sizeof(drain)) > 0) {}
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    free(copy);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return -1;
    return total;
}
#endif
