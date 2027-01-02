#pragma once
// llama.goose: Cross-platform (POSIX + Win32) pread() streaming helper + SSRF-checked HTTP fetch helper.
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <stdio.h>
static void goose_wsa_init(void) {
    static int done = 0;
    if (!done) { WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa); done = 1; }
}
#else
#include <unistd.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <pthread.h>
#include <stdatomic.h>
#endif

static int64_t goose_file_open(sl_u8 path) {
    char pbuf[1024];
    int64_t n = path.len < 1023 ? path.len : 1023;
    for (int64_t i = 0; i < n; i++) pbuf[i] = (char)path.data[i];
    pbuf[n] = '\0';
#ifdef _WIN32
    return (int64_t)_open(pbuf, _O_RDONLY | _O_BINARY);
#else
    return (int64_t)open(pbuf, O_RDONLY);
#endif
}

static int64_t goose_file_size(int64_t fd) {
#ifdef _WIN32
    struct __stat64 st;
    if (_fstat64((int)fd, &st) != 0) return -1;
    return (int64_t)st.st_size;
#else
    struct stat st;
    if (fstat((int)fd, &st) != 0) return -1;
    return (int64_t)st.st_size;
#endif
}

static int64_t goose_file_pread(int64_t fd, int64_t off, sl_u8 out) {
    int64_t done = 0;
#ifdef _WIN32
    if (_lseeki64((int)fd, off, SEEK_SET) < 0) return 0;
    while (done < out.len) {
        int64_t rem = out.len - done;
        unsigned int chunk = rem > (1LL << 30) ? (1U << 30) : (unsigned int)rem;
        int n = _read((int)fd, out.data + done, chunk);
        if (n <= 0) break;
        done += (int64_t)n;
    }
#else
    while (done < out.len) {
        ssize_t n = pread((int)fd, out.data + done, (size_t)(out.len - done), (off_t)(off + done));
        if (n <= 0) break;
        done += (int64_t)n;
    }
#endif
    return done;
}

static void goose_file_close(int64_t fd) {
#ifdef _WIN32
    if (fd >= 0) _close((int)fd);
#else
    if (fd >= 0) close((int)fd);
#endif
}

static int64_t goose_file_mmap_ro(int64_t fd, int64_t off, int64_t len) {
#ifdef _WIN32
    (void)fd; (void)off; (void)len;
    return 0;
#else
    if (fd < 0 || off < 0 || len <= 0) return 0;
    int64_t page_off = off & ~4095LL;
    int64_t delta = off - page_off;
    void* p = mmap(NULL, (size_t)(len + delta), PROT_READ, MAP_PRIVATE, (int)fd, (off_t)page_off);
    if (p == MAP_FAILED) return 0;
#ifdef MADV_HUGEPAGE
    madvise(p, (size_t)(len + delta), MADV_HUGEPAGE);
#endif
    return (int64_t)((uintptr_t)p + (size_t)delta);
#endif
}

#ifndef _WIN32
typedef struct {
    const uint8_t* ptr;
    size_t len;
} GoosePrefaultArg;
static pthread_t g_pf_thread;
static int g_pf_active = 0;
static _Atomic int g_pf_stop = 0;
static _Atomic int g_pf_done = 0;
static GoosePrefaultArg g_pf_arg;

static void* goose_pf_worker(void* arg) {
    GoosePrefaultArg* a = (GoosePrefaultArg*)arg;
    const uint8_t* p = a->ptr;
    size_t len = a->len;
    const size_t chunk = 16ULL * 1024ULL * 1024ULL;
    volatile uint64_t sink = 0;
    for (size_t off = 0; off < len; off += chunk) {
        if (atomic_load_explicit(&g_pf_stop, memory_order_relaxed)) break;
        size_t n = (len - off < chunk) ? (len - off) : chunk;
#ifdef MADV_WILLNEED
        madvise((void*)(uintptr_t)((uintptr_t)(p + off) & ~(uintptr_t)4095U), n, MADV_WILLNEED);
#endif
        for (size_t i = 0; i < n; i += 4096) {
            sink += p[off + i];
        }
    }
    (void)sink;
    if (!atomic_load_explicit(&g_pf_stop, memory_order_relaxed)) {
        atomic_store_explicit(&g_pf_done, 1, memory_order_release);
    }
    return NULL;
}

static int64_t goose_mmap_is_warm(void) {
    return atomic_load_explicit(&g_pf_done, memory_order_acquire) ? 1 : 0;
}

static uint64_t goose_mem_available_bytes(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            const char* q = line + 13;
            while (*q == ' ' || *q == '\t') q++;
            kb = (uint64_t)strtoull(q, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb * 1024ULL;
}
#else
static int64_t goose_mmap_is_warm(void) { return 0; }
#endif

static void goose_mmap_prefault_async(int64_t base_ptr, int64_t len) {
#ifdef _WIN32
    (void)base_ptr; (void)len;
#else
    if (base_ptr == 0 || len <= 0 || g_pf_active) return;
    if (getenv("LG_PLE_NO_WARM")) return;
    uint64_t avail = goose_mem_available_bytes();
    if (avail < (uint64_t)len + (6ULL << 30)) return;
    atomic_store_explicit(&g_pf_stop, 0, memory_order_relaxed);
    g_pf_arg.ptr = (const uint8_t*)(uintptr_t)base_ptr;
    g_pf_arg.len = (size_t)len;
    if (pthread_create(&g_pf_thread, NULL, goose_pf_worker, &g_pf_arg) == 0) {
        g_pf_active = 1;
    }
#endif
}

static void goose_file_munmap(int64_t ptr, int64_t len) {
#ifdef _WIN32
    (void)ptr; (void)len;
#else
    if (g_pf_active) {
        atomic_store_explicit(&g_pf_stop, 1, memory_order_relaxed);
        pthread_join(g_pf_thread, NULL);
        g_pf_active = 0;
        atomic_store_explicit(&g_pf_done, 0, memory_order_relaxed);
    }
    if (ptr != 0 && len > 0) {
        uintptr_t p = (uintptr_t)ptr;
        uintptr_t p_aligned = p & ~(uintptr_t)4095U;
        munmap((void*)p_aligned, (size_t)len + (size_t)(p - p_aligned));
    }
#endif
}

static char g_tokens_file_path[1024] = {0};

// Returns 0 if the file cannot be read or holds no token ids.
static int64_t goose_set_tokens_file(sl_u8 path) {
    int64_t n = path.len < 1023 ? path.len : 1023;
    for (int64_t i = 0; i < n; i++) g_tokens_file_path[i] = (char)path.data[i];
    g_tokens_file_path[n] = '\0';
    FILE* f = fopen(g_tokens_file_path, "rb");
    if (!f) return 0;
    int ch;
    while ((ch = fgetc(f)) != EOF && !(ch >= '0' && ch <= '9')) {}
    fclose(f);
    return ch != EOF;
}

static int64_t goose_has_tokens_file(void) { return g_tokens_file_path[0] != 0; }

// Returns the number of ids, or -1 if one is not below vocab.
static int64_t goose_load_tokens_file(sl_u32 out, int64_t vocab) {
    if (!g_tokens_file_path[0] || out.len <= 0) return 0;
    FILE* f = fopen(g_tokens_file_path, "rb");
    if (!f) return 0;
    int64_t cnt = 0;
    uint32_t cur = 0;
    int in_num = 0;
    int ch;
    while ((ch = fgetc(f)) != EOF) {
        if (ch >= '0' && ch <= '9') {
            if (cur <= (uint32_t)vocab) cur = cur * 10u + (uint32_t)(ch - '0');
            in_num = 1;
            if (cur >= (uint32_t)vocab) {
                fprintf(stderr, "llama.goose: --tokens-file holds an id outside the vocabulary of %lld\n", (long long)vocab);
                fclose(f);
                return -1;
            }
        } else if (in_num) {
            if (cnt < out.len) out.data[cnt++] = cur;
            cur = 0;
            in_num = 0;
            if (cnt >= out.len) {
                fprintf(stderr, "llama.goose: --tokens-file cut to %lld tokens (--max-seq)\n", (long long)cnt);
                break;
            }
        }
    }
    if (in_num && cnt < out.len) out.data[cnt++] = cur;
    fclose(f);
    return cnt;
}

// --score-from / --score-out: teacher-forced rows, each int64 position + int32 next token + f32 logits
static int64_t g_score_from = -1;
static void goose_exit_failure(void) {
    fflush(NULL);
    exit(1);
}

static FILE* g_score_out = NULL;
static int64_t g_score_rows = 0;

static void goose_score_report(void) {
    if (g_score_rows > 0) return;
    fprintf(stderr, "llama.goose: --score-out wrote no rows (it needs Qwen4 or Inkling 2 with a drafter, and --score-from inside the prompt)\n");
    fflush(NULL);
    _exit(1);
}

static int64_t goose_score_open(sl_u8 path, int64_t from) {
    char p[1024];
    if (path.len <= 0 || path.len >= (int64_t)sizeof p || from < 1) return 0;
    memcpy(p, path.data, (size_t)path.len);
    p[path.len] = '\0';
    g_score_out = fopen(p, "wb");
    if (!g_score_out) return 0;
    g_score_from = from;
    atexit(goose_score_report);
    return 1;
}

static int64_t goose_score_from(void) { return g_score_from; }

static int64_t goose_score_write(int64_t pos, uint32_t next, sl_f32 logits) {
    if (!g_score_out) return 0;
    g_score_rows++;
    return fwrite(&pos, 8, 1, g_score_out) == 1 && fwrite(&next, 4, 1, g_score_out) == 1 &&
           fwrite(logits.data, 4, (size_t)logits.len, g_score_out) == (size_t)logits.len && fflush(g_score_out) == 0;
}

static int64_t goose_mmap_read(int64_t base_ptr, int64_t off, sl_u8 out) {
    if (base_ptr == 0 || off < 0 || out.len <= 0) return 0;
    memcpy(out.data, (const uint8_t*)(uintptr_t)base_ptr + off, (size_t)out.len);
    return out.len;
}

static int64_t goose_try_open_cstr(const char* p) {
    if (!p || !p[0]) return -1;
#ifdef _WIN32
    return (int64_t)_open(p, _O_RDONLY | _O_BINARY);
#else
    return (int64_t)open(p, O_RDONLY);
#endif
}

static int64_t goose_env_i64(sl_u8 name, int64_t dflt) {
    char n[64];
    if (name.len <= 0 || name.len > 63) return dflt;
    memcpy(n, name.data, (size_t)name.len); n[name.len] = 0;
    const char* v = getenv(n);
    return v && v[0] ? (int64_t)strtoll(v, NULL, 10) : dflt;
}

static int64_t goose_open_profile(sl_u8 model_path, sl_u8 explicit_path, sl_u8 prof_name) {
    char buf[1024];
    if (explicit_path.len > 0 && explicit_path.len < 1023) {
        memcpy(buf, explicit_path.data, (size_t)explicit_path.len);
        buf[explicit_path.len] = '\0';
        int64_t fd = goose_try_open_cstr(buf);
        if (fd >= 0) return fd;
    }
    char pname[256];
    int64_t pn = prof_name.len < 255 ? prof_name.len : 255;
    memcpy(pname, prof_name.data, (size_t)pn);
    pname[pn] = '\0';
    // 1. Same dir / sibling profiles dir next to model
    int64_t last_sep = -1;
    for (int64_t i = 0; i < model_path.len; i++) {
        if (model_path.data[i] == '/' || model_path.data[i] == '\\') last_sep = i;
    }
    if (last_sep > 0 && last_sep < 700) {
        char mdir[720];
        memcpy(mdir, model_path.data, (size_t)last_sep);
        mdir[last_sep] = '\0';
        snprintf(buf, sizeof(buf), "%s/%s", mdir, pname);
        int64_t fd = goose_try_open_cstr(buf);
        if (fd >= 0) return fd;
        snprintf(buf, sizeof(buf), "%s/profiles/%s", mdir, pname);
        fd = goose_try_open_cstr(buf);
        if (fd >= 0) return fd;
        snprintf(buf, sizeof(buf), "%s/../profiles/%s", mdir, pname);
        fd = goose_try_open_cstr(buf);
        if (fd >= 0) return fd;
    }
    // 2. XDG / standard user profile dirs
    const char* home = getenv("HOME");
    if (home && home[0]) {
        snprintf(buf, sizeof(buf), "%s/.local/share/llama-goose/profiles/%s", home, pname);
        int64_t fd = goose_try_open_cstr(buf);
        if (fd >= 0) return fd;
        snprintf(buf, sizeof(buf), "%s/.local/share/basalt/profiles/%s", home, pname);
        fd = goose_try_open_cstr(buf);
        if (fd >= 0) return fd;
    }
    snprintf(buf, sizeof(buf), "profiles/%s", pname);
    int64_t fd = goose_try_open_cstr(buf);
    if (fd >= 0) return fd;
    snprintf(buf, sizeof(buf), "data/profiles/%s", pname);
    return goose_try_open_cstr(buf);
}

static int64_t goose_is_apple(void) {
#ifdef __APPLE__
    return 1;
#else
    return 0;
#endif
}

static int goose_ipv4_is_private(uint32_t ip) {
    uint8_t a = (uint8_t)(ip >> 24);
    uint8_t b = (uint8_t)((ip >> 16) & 0xFF);
    if (a == 0 || a == 10 || a == 127) return 1;
    if (a == 100 && (b >= 64 && b <= 127)) return 1;
    if (a == 169 && b == 254) return 1;
    if (a == 172 && (b >= 16 && b <= 31)) return 1;
    if (a == 192 && b == 168) return 1;
    if (a >= 224) return 1;
    return 0;
}

static int goose_url_is_public(const char *url) {
    const char *p = NULL;
    if (strncmp(url, "http://", 7) == 0) p = url + 7;
    else if (strncmp(url, "https://", 8) == 0) p = url + 8;
    else return 0;

    for (const char *c = url; *c; c++) {
        if ((unsigned char)*c < 0x20 || *c == 0x7F || *c == ' ') return 0;
    }

    char host[256];
    size_t hi = 0;
    if (*p == '[') {
        p++;
        while (*p && *p != ']' && hi < sizeof(host) - 1) host[hi++] = *p++;
        if (*p != ']') return 0;
    } else {
        while (*p && *p != '/' && *p != '?' && *p != '#' && *p != ':' && *p != '@' && hi < sizeof(host) - 1) {
            host[hi++] = *p++;
        }
        if (*p == '@') return 0;
    }
    host[hi] = '\0';
    if (hi == 0) return 0;

    char lhost[256];
    for (size_t i = 0; i <= hi; i++) lhost[i] = (char)tolower((unsigned char)host[i]);
    if (strcmp(lhost, "localhost") == 0 || strcmp(lhost, "localhost.localdomain") == 0) return 0;
    if (hi > 6 && strcmp(lhost + hi - 6, ".local") == 0) return 0;

#ifdef _WIN32
    goose_wsa_init();
#endif
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    if (getaddrinfo(host, NULL, &hints, &res) != 0 || !res) return 0;

    int ok = 1;
    int seen = 0;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        seen = 1;
        if (ai->ai_family == AF_INET) {
            struct sockaddr_in *sin = (struct sockaddr_in *)ai->ai_addr;
            uint32_t ip = ntohl(sin->sin_addr.s_addr);
            if (goose_ipv4_is_private(ip)) { ok = 0; break; }
        } else if (ai->ai_family == AF_INET6) {
            struct sockaddr_in6 *sin6 = (struct sockaddr_in6 *)ai->ai_addr;
            const uint8_t *b = sin6->sin6_addr.s6_addr;
            int all_zero = 1;
            for (int i = 0; i < 15; i++) if (b[i] != 0) { all_zero = 0; break; }
            if (all_zero && (b[15] == 0 || b[15] == 1)) { ok = 0; break; }
            if ((b[0] & 0xFE) == 0xFC) { ok = 0; break; }
            if (b[0] == 0xFE && (b[1] & 0xC0) == 0x80) { ok = 0; break; }
            if (b[0] == 0xFF) { ok = 0; break; }
            int is_v4mapped = 1;
            for (int i = 0; i < 10; i++) if (b[i] != 0) { is_v4mapped = 0; break; }
            if (is_v4mapped && b[10] == 0xFF && b[11] == 0xFF) {
                uint32_t ip = ((uint32_t)b[12] << 24) | ((uint32_t)b[13] << 16) | ((uint32_t)b[14] << 8) | (uint32_t)b[15];
                if (goose_ipv4_is_private(ip)) { ok = 0; break; }
            }
        }
    }
    freeaddrinfo(res);
    return ok && seen;
}

// Fetch a public HTTP/HTTPS URL via fork+execvp(curl) without invoking a shell.
// Returns body byte length (>= 0) on success, or negative error code:
//   -1: invalid URL, -2: blocked non-public address, -3: fetch failed.
// Writes null-terminated Content-Type into out_mime and final effective URL into out_final_url.
static int64_t goose_http_fetch(sl_u8 url, sl_u8 out_body, sl_u8 out_mime, sl_u8 out_final_url) {
    if (out_mime.len > 0) out_mime.data[0] = 0;
    if (out_final_url.len > 0) out_final_url.data[0] = 0;
    if (url.len <= 7 || url.len >= 2048) return -1;

    char ubuf[2048];
    memcpy(ubuf, url.data, (size_t)url.len);
    ubuf[url.len] = '\0';
    if (!goose_url_is_public(ubuf)) return -2;

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hRead = NULL, hWrite = NULL;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0)) return -3;
    SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hWrite;
    si.hStdError = hWrite;
    char cmd[3072];
    snprintf(cmd, sizeof(cmd),
        "curl.exe -sS -L --compressed --max-time 15 --max-redirs 5 --max-filesize 2097152 --proto =http,https "
        "-A \"Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:132.0) Gecko/20100101 Firefox/132.0\" "
        "-w \"\\n__LG_META__%%{content_type}\\n%%{url_effective}\" -- \"%s\"", ubuf);
    BOOL okp = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    CloseHandle(hWrite);
    if (!okp) { CloseHandle(hRead); return -3; }
    int64_t total = 0;
    int64_t cap = out_body.len;
    DWORD nr = 0;
    while (total < cap) {
        DWORD chunk = (cap - total) > 65536 ? 65536 : (DWORD)(cap - total);
        if (!ReadFile(hRead, out_body.data + total, chunk, &nr, NULL) || nr == 0) break;
        total += (int64_t)nr;
    }
    char drain[4096];
    while (ReadFile(hRead, drain, sizeof(drain), &nr, NULL) && nr > 0) {}
    CloseHandle(hRead);
    WaitForSingleObject(pi.hProcess, 15000);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    if (exit_code != 0) return -3;
#else
    int pfd[2];
    if (pipe(pfd) != 0) return -3;

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -3;
    }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(pfd[1]);
        char *argv[] = {
            (char *)"curl",
            (char *)"-sS",
            (char *)"-L",
            (char *)"--compressed",
            (char *)"--max-time", (char *)"15",
            (char *)"--max-redirs", (char *)"5",
            (char *)"--max-filesize", (char *)"2097152",
            (char *)"--proto", (char *)"=http,https",
            (char *)"-A", (char *)"Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
            (char *)"-w", (char *)"\n__LG_META__%{content_type}\n%{url_effective}",
            (char *)"--",
            ubuf,
            NULL
        };
        execvp("curl", argv);
        _exit(127);
    }

    close(pfd[1]);
    int64_t total = 0;
    int64_t cap = out_body.len;
    while (total < cap) {
        ssize_t n = read(pfd[0], out_body.data + total, (size_t)(cap - total));
        if (n <= 0) break;
        total += (int64_t)n;
    }
    // Drain any excess bytes so child does not SIGPIPE before exiting
    char drain[4096];
    while (read(pfd[0], drain, sizeof(drain)) > 0) {}
    close(pfd[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return -3;
#endif

    const char *marker = "\n__LG_META__";
    int64_t mlen = 12;
    int64_t mpos = -1;
    int64_t scan_start = total > 2400 ? total - 2400 : 0;
    for (int64_t i = total - mlen; i >= scan_start; i--) {
        if (memcmp(out_body.data + i, marker, (size_t)mlen) == 0) {
            mpos = i;
            break;
        }
    }
    if (mpos < 0) return -3;

    int64_t meta_start = mpos + mlen;
    int64_t nl = -1;
    for (int64_t i = meta_start; i < total; i++) {
        if (out_body.data[i] == '\n') { nl = i; break; }
    }
    if (nl < 0) return -3;

    int64_t mime_len = nl - meta_start;
    if (out_mime.len > 1) {
        int64_t cp = mime_len < out_mime.len - 1 ? mime_len : out_mime.len - 1;
        memcpy(out_mime.data, out_body.data + meta_start, (size_t)cp);
        out_mime.data[cp] = 0;
    }
    int64_t furl_start = nl + 1;
    int64_t furl_len = total - furl_start;
    char fbuf[2048];
    int64_t fcp = furl_len < 2047 ? furl_len : 2047;
    memcpy(fbuf, out_body.data + furl_start, (size_t)fcp);
    fbuf[fcp] = '\0';
    if (!goose_url_is_public(fbuf)) return -2;

    if (out_final_url.len > 1) {
        int64_t cp = fcp < out_final_url.len - 1 ? fcp : out_final_url.len - 1;
        memcpy(out_final_url.data, fbuf, (size_t)cp);
        out_final_url.data[cp] = 0;
    }
    return mpos;
}

static int64_t goose_memcpy_host_ptr(int64_t dst_ptr, int64_t dst_off, int64_t src_ptr, int64_t src_off, int64_t bytes) {
    if (dst_ptr == 0 || src_ptr == 0 || bytes <= 0) return 0;
    memcpy((uint8_t*)(uintptr_t)dst_ptr + dst_off, (const uint8_t*)(uintptr_t)src_ptr + src_off, (size_t)bytes);
    return bytes;
}

static int64_t goose_bsl_emb_ple_range(
    sl_u8 emb_tbl, int64_t ple_mmap, sl_u32 hist, sl_u32 toks,
    int64_t t0, int64_t t1, int64_t out_emb_ptr, int64_t out_ple_ptr, sl_f32 f16_lut
) {
    if (ple_mmap == 0 || out_emb_ptr == 0 || out_ple_ptr == 0 || t0 >= t1) return 0;
    static const float iq4[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
           1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
    };
    static const int64_t offsets[16] = {
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    };
    static const uint64_t vocabs[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL, 10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL, 10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };
    const uint64_t eos = 248044ULL;
    const uint64_t m0 = 23703573157769ULL;
    const uint64_t m1 = 20109073645365ULL;
    const uint64_t m2 = 8052911324071ULL;
    const uint8_t* emb_p = emb_tbl.data;
    const uint8_t* ple_p = (const uint8_t*)(uintptr_t)ple_mmap;
    const float* lut = f16_lut.data;
    float* out_emb = (float*)(uintptr_t)out_emb_ptr;
    float* out_ple = (float*)(uintptr_t)out_ple_ptr;
    const int64_t nh = hist.len;
    for (int64_t b = t0; b < t1; b++) {
        // 1. Q8_0 token_embd dequant directly into pinned host out_emb[b * 2048]
        uint32_t tok = toks.data[b];
        const uint8_t* er = emb_p + (int64_t)tok * 2176;
        float* ed = out_emb + b * 2048;
        for (int g = 0; g < 64; g++) {
            const uint8_t* bp = er + g * 34;
            uint32_t d16 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8);
            float d = lut[d16];
            const int8_t* qp = (const int8_t*)(bp + 2);
            float* dg = ed + g * 32;
            for (int j = 0; j < 32; j++) dg[j] = (float)qp[j] * d;
        }
        // 2. IQ4_NL PLE lookup directly from ple_mmap into pinned host out_ple[b * 2048]
        uint64_t c0 = (uint64_t)tok;
        uint64_t c1 = eos, c2 = eos;
        if (b == 0) {
            if (nh >= 1) {
                uint64_t u1 = (uint64_t)hist.data[nh - 1];
                if (u1 != eos) {
                    c1 = u1;
                    if (nh >= 2) { uint64_t u2 = (uint64_t)hist.data[nh - 2]; if (u2 != eos) c2 = u2; }
                }
            }
        } else if (b == 1) {
            uint64_t u1 = (uint64_t)toks.data[0];
            if (u1 != eos) {
                c1 = u1;
                if (nh >= 1) { uint64_t u2 = (uint64_t)hist.data[nh - 1]; if (u2 != eos) c2 = u2; }
            }
        } else {
            uint64_t u1 = (uint64_t)toks.data[b - 1];
            if (u1 != eos) {
                c1 = u1;
                uint64_t u2 = (uint64_t)toks.data[b - 2];
                if (u2 != eos) c2 = u2;
            }
        }
        uint64_t mix2 = (c0 * m0) ^ (c1 * m1);
        uint64_t mix3 = mix2 ^ (c2 * m2);
        float* pd = out_ple + b * 2048;
        for (int h = 0; h < 16; h++) {
            uint64_t mix = (h < 8) ? mix2 : mix3;
            int64_t rid = (int64_t)(mix % vocabs[h]) + offsets[h];
            const uint8_t* pr = ple_p + rid * 72;
            float* ph = pd + h * 128;
            for (int blk = 0; blk < 4; blk++) {
                const uint8_t* bp = pr + blk * 18;
                uint32_t d16 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8);
                float d = lut[d16];
                float* o0 = ph + blk * 32;
                const uint8_t* qb = bp + 2;
                for (int j = 0; j < 16; j++) {
                    uint8_t bv = qb[j];
                    o0[j]      = iq4[bv & 15] * d;
                    o0[16 + j] = iq4[bv >> 4] * d;
                }
            }
        }
    }
    return t1 - t0;
}
