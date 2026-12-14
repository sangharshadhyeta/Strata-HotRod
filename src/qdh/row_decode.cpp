// src/qdh/row_decode.cpp - QDH phase 2, step M5: the donor row's device state (see include/strata/qdh/row_decode.hpp).
// Built into strata_engine (verify.cpp calls it).  The expert and the maps are read and dequantised by QdhRow (row.cpp) on the host,
// once, then copied to the device; no host work happens inside a window.
#include "strata/qdh/row_decode.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::qdh {
namespace {

// Allocates n floats on the device and copies the host vector (size must be exactly n).  Synchronous: this runs before a window.
bool upload(float** dev, const std::vector<float>& host, size_t n, std::string& err) {
    if (host.size() != n) {
        err = "qdh row: a dense matrix has " + std::to_string(host.size()) + " values, expected " + std::to_string(n);
        return false;
    }
    if (cudaMalloc((void**) dev, n * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: no device memory for a dense matrix (" + std::to_string(n * sizeof(float) / 1048576) + " MB)";
        return false;
    }
    if (cudaMemcpy(*dev, host.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: copy to the device failed";
        return false;
    }
    return true;
}

bool alloc_zero(void** dev, size_t bytes, std::string& err) {
    if (cudaMalloc(dev, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: no device memory for a scratch row (" + std::to_string(bytes / 1048576) + " MB)";
        return false;
    }
    if (cudaMemset(*dev, 0, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: clearing a scratch row failed";
        return false;
    }
    return true;
}

}  // namespace

DecodeRow::~DecodeRow() { release(); }

void DecodeRow::release() {
    float** all[] = {&gate_, &up_, &down_, &fwd_W_, &fwd_in_, &fwd_out_, &bwd_W_, &bwd_in_, &bwd_out_, &routed_, &zero_, &g_,
                     &dump_x_, &dump_r_, &dump_y_};
    for (float** p : all) {
        if (*p != nullptr) (void) cudaFree(*p);
        *p = nullptr;
    }
    if (counters_ != nullptr) (void) cudaFree(counters_);
    counters_ = nullptr;
    if (dump_n_ != nullptr) (void) cudaFree(dump_n_);
    dump_n_ = nullptr;
    open_ = false;
}

bool DecodeRow::open(const std::string& spec_path, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::string& err) {
    release();
    RowSpec s;
    if (!load_spec(spec_path, s, err)) return false;
    if (s.host_layer >= host_n_layers) {
        err = "qdh row: host layer " + std::to_string(s.host_layer) + " is past the model's " + std::to_string(host_n_layers) + " layers";
        return false;
    }
    QdhRow row;   // host copies only: uploaded below, then dropped
    if (!row.open(s, host_n_embd, err)) return false;
    if (row.router_mode()) {
        err = "qdh row: router mode (donor_top_n) has no decode-path kernel yet; the prompt path runs it";
        return false;
    }
    const int64_t H = row.host_n_embd(), Q = row.donor_n_embd(), F = row.donor_n_ff();
    host_layer_ = s.host_layer;
    H_ = H;
    Q_ = Q;
    F_ = F;
    max_t_ = max_t;
    weight_ = s.weight;

    const bool ok = upload(&gate_, row.gate_dense(), (size_t) (F * Q), err) && upload(&up_, row.up_dense(), (size_t) (F * Q), err) &&
                    upload(&down_, row.down_dense(), (size_t) (Q * F), err) && upload(&fwd_W_, row.fwd_W_dense(), (size_t) (H * Q), err) &&
                    upload(&fwd_in_, row.fwd_in_dense(), (size_t) H, err) && upload(&fwd_out_, row.fwd_out_dense(), (size_t) Q, err) &&
                    upload(&bwd_W_, row.bwd_W_dense(), (size_t) (Q * H), err) && upload(&bwd_in_, row.bwd_in_dense(), (size_t) Q, err) &&
                    upload(&bwd_out_, row.bwd_out_dense(), (size_t) H, err);
    if (!ok) {
        release();
        return false;
    }
    // the dump: the first spec.dump_rows rows of this layer, when STRATA_QDH_ROW_DUMP is set (its file is <path>.decode)
    const char* dump_env = std::getenv("STRATA_QDH_ROW_DUMP");
    dump_path_ = dump_env != nullptr && dump_env[0] != '\0' ? std::string(dump_env) + ".decode" : std::string();
    dump_slots_ = dump_path_.empty() ? 0 : s.dump_rows;
    fixed_e_ = s.donor_expert;
    dump_written_ = 0;
    if (!dump_path_.empty() && (!alloc_zero((void**) &dump_x_, (size_t) dump_slots_ * (size_t) H * sizeof(float), err) ||
                                !alloc_zero((void**) &dump_r_, (size_t) dump_slots_ * (size_t) H * sizeof(float), err) ||
                                !alloc_zero((void**) &dump_y_, (size_t) dump_slots_ * (size_t) H * sizeof(float), err) ||
                                !alloc_zero((void**) &dump_n_, sizeof(uint32_t), err))) {
        release();
        return false;
    }
    if (!alloc_zero((void**) &routed_, (size_t) max_t * (size_t) H * sizeof(float), err) ||
        !alloc_zero((void**) &zero_, (size_t) max_t * (size_t) H * sizeof(float), err)   /* one zero shared row per window row: the multi-row combines read shared at row t */ ||
        !alloc_zero((void**) &counters_, 2 * sizeof(uint32_t), err) ||
        !alloc_zero((void**) &g_, (size_t) max_t * sizeof(float), err)) {
        release();
        return false;
    }
    // every row starts at the spec's weight (set_weights overwrites it between windows; the trigger is a later step)
    const std::vector<float> g0((size_t) max_t, s.weight);
    if (cudaMemcpy(g_, g0.data(), g0.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: writing the row weights failed";
        release();
        return false;
    }
    open_ = true;
    return true;
}

kernels::QdhRowArgs DecodeRow::args(const float* x_tb, float* bo_tb, const float* routed_tb, int64_t tb, int n) const {
    kernels::QdhRowArgs a;
    a.x = x_tb;
    a.bo = bo_tb;
    a.routed = routed_tb;
    a.g = g_ + tb;
    a.counters = counters_;
    a.fwd_W = fwd_W_;
    a.fwd_in = fwd_in_;
    a.fwd_out = fwd_out_;
    a.bwd_W = bwd_W_;
    a.bwd_in = bwd_in_;
    a.bwd_out = bwd_out_;
    a.gate = gate_;
    a.up = up_;
    a.down = down_;
    a.H = (int) H_;
    a.Q = (int) Q_;
    a.F = (int) F_;
    a.n = n;
    a.dump_n = dump_n_;
    a.dump_x = dump_x_;
    a.dump_r = dump_r_;
    a.dump_y = dump_y_;
    a.dump_slots = (int) dump_slots_;
    return a;
}

bool DecodeRow::set_weights(const std::vector<float>& g, std::string& err) {
    if (!open_) return false;
    if ((int64_t) g.size() != max_t_) {
        err = "qdh row: the weight array has " + std::to_string(g.size()) + " rows, expected " + std::to_string(max_t_);
        return false;
    }
    if (cudaMemcpy(g_, g.data(), g.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: writing the row weights failed";
        return false;
    }
    return true;
}

void DecodeRow::copy_dump_out(uint32_t have) {
    const size_t H = (size_t) H_, n = (size_t) have;
    std::vector<float> x(n * H), r(n * H), y(n * H), w(n, 1.0f);
    std::vector<int32_t> p(n, (int32_t) fixed_e_);   // fixed mode: the one expert, weight 1
    if (cudaMemcpy(x.data(), dump_x_, n * H * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(r.data(), dump_r_, n * H * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(y.data(), dump_y_, n * H * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    std::string err;
    if (!write_dump_file(dump_path_, H_, 1, (int64_t) n, x.data(), r.data(), y.data(), p.data(), w.data(), err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return;
    }
    dump_written_ = have;
}

std::string DecodeRow::report() {
    if (!open_ || counters_ == nullptr) return "";
    uint32_t c[2] = {0, 0};
    if (cudaMemcpy(c, counters_, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return "";
    }
    const uint32_t applied = c[0] - last_applied_, seen = c[1] - last_seen_;
    last_applied_ = c[0];
    last_seen_ = c[1];
    if (dump_n_ != nullptr && dump_slots_ > 0) {   // the dump: the slots taken so far (the counter may pass the slots; they are not written)
        uint32_t taken = 0;
        if (cudaMemcpy(&taken, dump_n_, sizeof taken, cudaMemcpyDeviceToHost) == cudaSuccess) {
            const uint32_t have = taken < (uint32_t) dump_slots_ ? taken : (uint32_t) dump_slots_;
            if (have > dump_written_) copy_dump_out(have);
        } else {
            (void) cudaGetLastError();
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "strata qdh row: layer %lld weight %.3f, rows applied %u of %u this request\n", (long long) host_layer_,
                  (double) weight_, applied, seen);
    return buf;
}

}  // namespace strata::qdh
