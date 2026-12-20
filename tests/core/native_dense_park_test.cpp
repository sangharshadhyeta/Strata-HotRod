// tests/core/native_dense_park_test.cpp - NativeDense's VMM layout (STRATA_DENSE_VMM=1): park / unpark / verify.
//
//   0. checksum (CPU only): the empty input gives the FNV offset basis; a changed byte, in a whole word or in the tail, changes it.
//   1. (device) three synthetic Q8_0 matrices loaded into one VmmRange: each native pointer is 256-byte aligned and the
//      device bytes equal the GGUF payload. park: parked(), a second park is a no-op, verify refuses while parked.
//      unpark: the same addresses come back (native_data unchanged), the refill is checked by verify, and a byte flipped
//      on the device makes verify fail.
//   2. (device) the default (STRATA_DENSE_VMM unset): park and verify refuse, the matrices are the cudaMalloc layout.
//   Timing for a later GPU run, NOT run here: STRATA_DENSE_VMM_BENCH=1 loads 4096 x 4096 matrices in the mode the
//   environment selects (STRATA_DENSE_VMM=1 = the range, unset = cudaMalloc) and prints the mean native_mmvq call time over
//   200 calls after warm-up. Run the binary once per mode on a quiet device and compare the two lines.
// Synthetic files only; exits 77 without a CUDA device or without virtual memory (like native_dense_ple_key_test).
#include "gguf_fixture.hpp"

#include "strata/core/native_dense.hpp"
#include "strata/core/vmm.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::NativeDense;
using strata::core::WeightTable;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-park-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

const char* kQkv = "blk.0.attn_qkv.weight";
const char* kGate = "blk.0.attn_gate.weight";
const char* kOut = "blk.0.attn_output.weight";
const char* kNames[] = {kQkv, kGate, kOut};

std::vector<fixture::Kv> arch_keys() {
    return {fixture::str("general.architecture", "qwen4exp"), fixture::u32("qwen4exp.block_count", 48),
            fixture::u32("qwen4exp.embedding_length", 2560), fixture::u32("qwen4exp.expert_count", 512),
            fixture::u32("qwen4exp.expert_used_count", 10), fixture::u32("qwen4exp.attention.head_count", 24),
            fixture::u32("qwen4exp.attention.head_count_kv", 2)};
}

// A shape-only index for three quantized Q8_0 rows (what iq_pack writes for tensors the GGUF serves natively).
void write_pack(const fs::path& dir, uint64_t ne0, uint64_t ne1) {
    fs::create_directories(dir);
    std::string idx = "# align 256 pool 256 tensors 3\n";
    for (const char* name : kNames)
        idx += std::string(name) + " 0 0 0 0 0 0 " + std::to_string(ne0) + " " + std::to_string(ne1) + " 8 0 32 0 0 0 0 0 0 0\n";
    std::ofstream(dir / "index.txt", std::ios::binary) << idx;
    std::vector<char> bytes(16, 0);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
}

struct Loaded {
    bool ok = false;
    std::string err;
    std::set<std::string> skip;
    WeightTable wt;
    NativeDense dense;
    void* arena = nullptr;
    ~Loaded() { if (arena) cudaFree(arena); }
};

// generate.cpp's order: served_names, pool_bytes, the arena, WeightTable::load, NativeDense::load.
void load(const fs::path& pack, const std::string& shard, Loaded& l) {
    const std::vector<std::string> shards{shard};
    if (!NativeDense::served_names(shards, false, l.skip, l.err)) return;
    uint64_t pool = 0;
    if (!WeightTable::pool_bytes(pack.string(), pool, l.err, &l.skip)) return;
    if (cudaMalloc(&l.arena, pool ? pool : 256) != cudaSuccess) { l.err = "cudaMalloc"; return; }
    if (!l.wt.load(pack.string(), l.arena, pool ? pool : 256, l.err, &l.skip)) return;
    l.ok = l.dense.load(shards, l.wt, l.err, false);
}

bool same_as_payload(const Loaded& l, const std::string& name, uint64_t ne0, uint64_t ne1, const std::vector<unsigned char>& want) {
    (void) ne0; (void) ne1;
    const auto* r = l.wt.find(name);
    if (!r || !r->native_data) return false;
    std::vector<unsigned char> back(want.size());
    return cudaMemcpy(back.data(), r->native_data, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess && back == want;
}

// The GGUF payload of one Q8_0 matrix of ne0 x ne1 (what the fixture writes), as the device should hold it.
std::vector<unsigned char> payload_of(uint64_t ne0, uint64_t ne1, uint8_t seed) {
    const uint64_t bytes = ne0 / 32 * 34 * ne1;
    std::vector<unsigned char> out(bytes);
    for (uint64_t i = 0; i < bytes; ++i) out[i] = fixture::pattern(seed, i);
    return out;
}

void test_checksum() {
    std::printf("0. checksum (CPU)\n");
    const std::vector<unsigned char> a(37, 7);
    check(NativeDense::checksum(nullptr, 0) == 14695981039346656037ull, "the empty input is the FNV offset basis");
    check(NativeDense::checksum(a.data(), a.size()) == NativeDense::checksum(a.data(), a.size()), "deterministic");
    std::vector<unsigned char> b = a;
    b[3] ^= 1;   // inside a whole 8-byte word
    check(NativeDense::checksum(a.data(), a.size()) != NativeDense::checksum(b.data(), b.size()), "a changed byte in a word changes it");
    b = a;
    b[36] ^= 1;  // in the 5-byte tail
    check(NativeDense::checksum(a.data(), a.size()) != NativeDense::checksum(b.data(), b.size()), "a changed tail byte changes it");
}

void test_park_round_trip(const fs::path& tmp, uint64_t ne0, uint64_t ne1) {
    std::printf("1. VMM layout: park / unpark / verify\n");
    const fs::path pack = tmp / "pack";
    write_pack(pack, ne0, ne1);
    const std::string shard = (tmp / "m.gguf").string();
    fixture::write(shard, arch_keys(), {{kQkv, {ne0, ne1}, 8, 1}, {kGate, {ne0, ne1}, 8, 2}, {kOut, {ne0, ne1}, 8, 3}});
    Loaded l;
    load(pack, shard, l);
    check(l.ok, "load in the VMM layout " + l.err);
    if (!l.ok) return;
    check(l.dense.vmm_layout() && l.dense.tensor_count() == 3, "three matrices, the VMM layout");
    std::vector<const void*> before;
    for (const char* name : kNames) {
        const auto* r = l.wt.find(name);
        before.push_back(r ? r->native_data : nullptr);
        check(r && r->native_data && reinterpret_cast<uintptr_t>(r->native_data) % 256 == 0, std::string("256-byte aligned: ") + name);
    }
    check(same_as_payload(l, kQkv, ne0, ne1, payload_of(ne0, ne1, 1)) && same_as_payload(l, kGate, ne0, ne1, payload_of(ne0, ne1, 2)) &&
              same_as_payload(l, kOut, ne0, ne1, payload_of(ne0, ne1, 3)),
          "device bytes equal the GGUF payload");
    std::string err;
    check(!l.dense.verify(err), "verify refuses before any park (" + err + ")");
    check(l.dense.park(err) && l.dense.parked(), "park unmaps the chunks " + err);
    check(l.dense.park(err), "a second park is a no-op");
    check(!l.dense.verify(err), "verify refuses while parked");
    check(l.dense.unpark(err) && !l.dense.parked(), "unpark maps and refills " + err);
    bool same_addresses = true;
    for (size_t i = 0; i < 3; ++i) same_addresses = same_addresses && l.wt.find(kNames[i])->native_data == before[i];
    check(same_addresses, "the same addresses after unpark (no pointer moves)");
    check(l.dense.verify(err), "verify after unpark (refill checksums match) " + err);
    check(same_as_payload(l, kOut, ne0, ne1, payload_of(ne0, ne1, 3)), "refilled bytes equal the GGUF payload");
    // a byte flipped on the device after unpark must be seen
    const auto* r = l.wt.find(kGate);
    unsigned char flip = 0;
    if (r && r->native_data) {
        cudaMemcpy(&flip, r->native_data, 1, cudaMemcpyDeviceToHost);
        flip ^= 0x40;
        cudaMemcpy(const_cast<void*>(r->native_data), &flip, 1, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
    }
    check(!l.dense.verify(err) && err.find("mismatch") != std::string::npos, "a flipped device byte fails verify");
    check(cudaGetLastError() == cudaSuccess, "no CUDA error");
}

void test_default_off(const fs::path& tmp, uint64_t ne0, uint64_t ne1) {
    std::printf("2. default (STRATA_DENSE_VMM unset): cudaMalloc layout\n");
    const fs::path pack = tmp / "pack";
    const std::string shard = (tmp / "m.gguf").string();
    Loaded l;
    load(pack, shard, l);
    check(l.ok, "load without the switch " + l.err);
    if (!l.ok) return;
    std::string err;
    check(!l.dense.vmm_layout() && !l.dense.park(err) && !l.dense.verify(err), "park and verify refuse (not the VMM layout)");
    check(l.dense.tensor_count() == 3, "three matrices");
    (void) ne0; (void) ne1;
}

// The timing hook for the later GPU run (not run by this change): mean call time of one native_mmvq per mode.
void bench_mmvq(const fs::path& tmp) {
    const uint64_t n = 4096;
    const fs::path pack = tmp / "bench_pack";
    write_pack(pack, n, n);
    const std::string shard = (tmp / "bench.gguf").string();
    fixture::write(shard, arch_keys(), {{kQkv, {n, n}, 8, 1}, {kGate, {n, n}, 8, 2}, {kOut, {n, n}, 8, 3}});
    Loaded l;
    load(pack, shard, l);
    if (!l.ok) { std::printf("bench: load failed: %s\n", l.err.c_str()); return; }
    const auto* r = l.wt.find(kQkv);
    void* xq = nullptr;
    float* y = nullptr;
    cudaMalloc(&xq, strata::kernels::native_q8_1_bytes((int) n));
    cudaMalloc((void**) &y, n * sizeof(float));
    cudaMemset(xq, 0, strata::kernels::native_q8_1_bytes((int) n));
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 20; ++i) strata::kernels::native_mmvq(8, r->native_data, xq, y, (int) n, (int) n, 1, s);
    cudaStreamSynchronize(s);
    const int calls = 200;
    cudaEventRecord(e0, s);
    for (int i = 0; i < calls; ++i) strata::kernels::native_mmvq(8, r->native_data, xq, y, (int) n, (int) n, 1, s);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const char* env = std::getenv("STRATA_DENSE_VMM");
    std::printf("bench mode=%s n=%llu mean_mmvq_ms=%.4f over %d calls\n", env && env[0] == '1' ? "vmm" : "cudaMalloc",
                (unsigned long long) n, ms / calls, calls);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    cudaFree(xq);
    cudaFree(y);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("native_dense_park_test: no CUDA device, skipped\n");
        return 77;
    }
    if (!strata::core::vmm_available()) {
        std::printf("native_dense_park_test: no virtual memory on this device, skipped\n");
        return 77;
    }
    test_checksum();
    TempDir tmp;
    const uint64_t ne0 = 256, ne1 = 4;
    {
        set_env("STRATA_DENSE_VMM", "1");
        test_park_round_trip(tmp.path, ne0, ne1);
        set_env("STRATA_DENSE_VMM", nullptr);
        test_default_off(tmp.path, ne0, ne1);
    }
    if (const char* b = std::getenv("STRATA_DENSE_VMM_BENCH"); b && b[0] == '1') bench_mmvq(tmp.path);
    std::printf("native_dense_park_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
