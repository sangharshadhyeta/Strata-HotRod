// include/strata/core/io_channel.hpp - the line channel of an engine: where its commands come from and where its protocol lines and log text go.
// One engine in its own process uses StdioChannel (stdin / stdout / stderr, exit() on a fatal error): exactly what the executables did before.
// Two engines in ONE process (strata-duo) each get their own channel: a command queue fed by the front end, a writer that tags and serialises the
// lines, and a request_exit() that ends that engine only - never the process.
#pragma once

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

// printf-style checking where the compiler has it (MSVC has no __attribute__)
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_IO_PRINTF_FMT(a, b) __attribute__((format(printf, a, b)))
#else
#define STRATA_IO_PRINTF_FMT(a, b)
#endif

namespace strata::core {

class IoChannel {
public:
    virtual ~IoChannel() = default;
    // the next command line (without the newline); blocks; false when the channel is closed (EOF on stdin)
    virtual bool read_line(std::string& out) = 0;
    // protocol bytes (what the engine printed on stdout); the caller passes whole lines or fragments, flush() ends a batch
    virtual void write(const char* s, size_t n) = 0;
    virtual void flush() = 0;
    // diagnostic text (what the engine printed on stderr)
    virtual void log(const char* s, size_t n) = 0;
    // the engine's fatal exit: a StdioChannel exits the process as before; an in-process channel stops this engine only
    virtual void request_exit(int code) = 0;

    // printf into the protocol stream / the log
    void printf(const char* fmt, ...) STRATA_IO_PRINTF_FMT(2, 3) {
        char stack[1024];
        va_list ap;
        va_start(ap, fmt);
        va_list ap2;
        va_copy(ap2, ap);
        const int n = std::vsnprintf(stack, sizeof stack, fmt, ap);
        va_end(ap);
        if (n < 0) { va_end(ap2); return; }
        if ((size_t) n < sizeof stack) { write(stack, (size_t) n); va_end(ap2); return; }
        std::string big((size_t) n + 1, '\0');
        std::vsnprintf(big.data(), big.size(), fmt, ap2);
        va_end(ap2);
        write(big.data(), (size_t) n);
    }
    void logf(const char* fmt, ...) STRATA_IO_PRINTF_FMT(2, 3) {
        char stack[1024];
        va_list ap;
        va_start(ap, fmt);
        va_list ap2;
        va_copy(ap2, ap);
        const int n = std::vsnprintf(stack, sizeof stack, fmt, ap);
        va_end(ap);
        if (n < 0) { va_end(ap2); return; }
        if ((size_t) n < sizeof stack) { log(stack, (size_t) n); va_end(ap2); return; }
        std::string big((size_t) n + 1, '\0');
        std::vsnprintf(big.data(), big.size(), fmt, ap2);
        va_end(ap2);
        log(big.data(), (size_t) n);
    }
};

// stdin / stdout / stderr and exit(): the single-process behaviour, byte for byte
class StdioChannel final : public IoChannel {
public:
    // read(2) on fd 0, not stdio: a reader blocked in fgetc would hold stdin's lock, and glibc's exit() waits for it
    // (the reason the engine never used std::cin). Same contract as the engine's former reader: a line without its
    // '\n'; the last line without one is returned at EOF; false at EOF with nothing pending.
    bool read_line(std::string& out) override {
        // leaked on purpose: the reader thread is detached and may still be inside read_line when main has returned
        static std::string* buf = new std::string();
        char chunk[4096];
        for (;;) {
            const size_t nlpos = buf->find('\n');
            if (nlpos != std::string::npos) {
                out.assign(*buf, 0, nlpos);
                buf->erase(0, nlpos + 1);
                return true;
            }
#if defined(_WIN32)
            const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
            const ssize_t n = ::read(0, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) {
                if (buf->empty()) return false;
                out.swap(*buf);
                buf->clear();
                return true;
            }
            buf->append(chunk, (size_t) n);
        }
    }
    void write(const char* s, size_t n) override { std::fwrite(s, 1, n, stdout); }
    void flush() override { std::fflush(stdout); }
    void log(const char* s, size_t n) override { std::fwrite(s, 1, n, stderr); }
    void request_exit(int code) override { std::exit(code); }
};

}  // namespace strata::core
