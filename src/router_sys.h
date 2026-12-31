#pragma once
// llama.goose: POSIX router system helpers (TCP server, worker spawn/stop, detached SSE proxy, telemetry).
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
