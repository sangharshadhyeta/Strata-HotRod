// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
//
// The hyper-connection read is one body (fused_gr_body.inc), compiled twice: once for Qwen3.8-Flash-Next (gr_q38) and
// once for Qwen4-35B-A3B (gr_q4).  Each copy sees its instance constants through the GR_* macros below, so its kernels,
// statics and globals are distinct symbols.  The public functions in strata::kernels dispatch to the selected instance
// (fused_gr_select; the default is Qwen3.8), except fused_gr_supported, which dispatches on its own geometry arguments,
// and fused_gr_set_fast, which sets both.
#include "strata/kernels/fused_gr.hpp"

#include <cstdio>
#include <cstdlib>

// ---- instance 0: Qwen3.8-Flash-Next (the geometry the kernels were written for)
#define GR_NS gr_q38
#define GR_N 2560
#define GR_HC 4
#define GR_LR 320
#define GR_Q8_KC 640
#define GR_NB 80
#include "fused_gr_body.inc"
#undef GR_NS
#undef GR_N
#undef GR_HC
#undef GR_LR
#undef GR_Q8_KC
#undef GR_NB

// ---- instance 1: Qwen4-35B-A3B (n_embd 2048, hc_lr 256; Q8_KC 512 divides 8192, NB 64 divides 2048)
#define GR_NS gr_q4
#define GR_N 2048
#define GR_HC 4
#define GR_LR 256
#define GR_Q8_KC 512
#define GR_NB 64
#include "fused_gr_body.inc"
#undef GR_NS
#undef GR_N
#undef GR_HC
#undef GR_LR
#undef GR_Q8_KC
#undef GR_NB

namespace strata::kernels {
namespace {
// 0 = gr_q38, 1 = gr_q4.  Set by fused_gr_select; Qwen3.8 unless a caller selects Qwen4.
int g_fused_gr_instance = 0;
}  // namespace

void fused_gr_select(int n_embd, int hc, int hc_lr) {
    // each instance answers for its own compiled geometry (its N, HC, LR): no shape is restated here
    if (gr_q38::fused_gr_supported(n_embd, hc, hc_lr)) g_fused_gr_instance = 0;
    else if (gr_q4::fused_gr_supported(n_embd, hc, hc_lr)) g_fused_gr_instance = 1;
    else {
        std::fprintf(stderr, "fused_gr_select: n_embd %d / hc %d / hc_lr %d matches no compiled hyper-connection instance\n", n_embd,
                     hc, hc_lr);
        std::exit(1);
    }
}

#define GR_PICK(fn, ...) (g_fused_gr_instance == 0 ? gr_q38::fn(__VA_ARGS__) : gr_q4::fn(__VA_ARGS__))

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return gr_q38::fused_gr_supported(n_embd, hc, hc_lr) || gr_q4::fused_gr_supported(n_embd, hc, hc_lr);
}

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    GR_PICK(hc_q8_to_bf16, codes, scales, out, n, stream);
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    GR_PICK(fused_gr_read, a, stream);
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
    GR_PICK(fused_gr_dequant_q8_0, q8, bf16, n_blocks, stream);
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    GR_PICK(fused_gr_quantize_q8_0, bf16, out, n_blocks, stream);
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    return GR_PICK(fused_gr_read_multi, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
}

void fused_gr_set_fast(int on) {
    gr_q38::fused_gr_set_fast(on);
    gr_q4::fused_gr_set_fast(on);
}

void fused_gr_check() {
    GR_PICK(fused_gr_check);
}

int fused_gr_variant() {
    return GR_PICK(fused_gr_variant);
}

void fused_gr_persist_init() {
    GR_PICK(fused_gr_persist_init);
}

bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    return GR_PICK(fused_gr_read_persist, a, n_tok, stream);
}

#undef GR_PICK

}  // namespace strata::kernels
