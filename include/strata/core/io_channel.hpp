// include/strata/core/io_channel.hpp - the line channel of an engine: where its commands come from and where its protocol lines and log text go.
// One engine in its own process uses StdioChannel (stdin / stdout / stderr, exit() on a fatal error): exactly what the executables did before.
// Two engines in ONE process (strata-duo) each get their own channel: a command queue fed by the front end, a writer that tags and serialises the
// lines, and a request_exit() that ends that engine only - never the process.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>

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
    void printf(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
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
    void logf(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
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
    bool read_line(std::string& out) override {
        out.clear();
        int c;
        bool any = false;
        while ((c = std::fgetc(stdin)) != EOF) {
            any = true;
            if (c == '\n') return true;
            out.push_back((char) c);
        }
        return any;
    }
    void write(const char* s, size_t n) override { std::fwrite(s, 1, n, stdout); }
    void flush() override { std::fflush(stdout); }
    void log(const char* s, size_t n) override { std::fwrite(s, 1, n, stderr); }
    void request_exit(int code) override { std::exit(code); }
};

}  // namespace strata::core
