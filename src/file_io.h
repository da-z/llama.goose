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
#include <sys/wait.h>
#include <sys/socket.h>
#include <netdb.h>
#include <arpa/inet.h>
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
