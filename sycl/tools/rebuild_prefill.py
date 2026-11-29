"""rebuild_prefill.py: the SYCL engine's prefill.cpp = our real src/prefill/prefill.cpp + the Intel pieces of the SYCL
copy (read from the commit that holds it: COPY below; needs that commit in the clone).  Every step asserts its anchor; nothing is guessed."""
import os
import re
import subprocess

W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
COPY = "e5c73c16e:sycl/src/prefill/prefill.cpp"   # the SYCL copy the Intel pieces are cut from
s = open(f"{W}/src/prefill/prefill.cpp").read()
H = subprocess.run(["git", "-C", W, "show", COPY], capture_output=True, text=True, check=True).stdout


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:80], s.count(old))
    s = s.replace(old, new)


# 1. the SYCL includes, and the mmq headers by path (this file lives in sycl/src/prefill)
nl = s.index("\n") + 1
s = s[:nl] + ("#define DPCT_PROFILING_ENABLED\n#include <sycl/sycl.hpp>\n#include <dpct/dpct.hpp>\n"
              "#include \"strata/sycl_queue.hpp\"\n#include \"strata/copy_queue.hpp\"\n#include \"strata/prefill/xmx_moe.hpp\"\n"
              "#include \"strata/core/gguf_expert_source.hpp\"\n#include \"strata/kernels/iq_dequant_expert.hpp\"\n") + s[nl:]
sub('#include "mmq_resident_sort.hpp"\n', '#include "../../../src/prefill/mmq_resident_sort.hpp"\n')
sub('#include "wmma_gemm.h"\n', '#include "../../../src/prefill/wmma_gemm.h"\n')

# 2. the stream-all rule (by the VRAM's share of pairs), the XMX staging sizes
sub("inline int ring_slots(size_t T) {",
    "// SYCL engine: the share of (layer, expert) pairs the VRAM cache does not hold (set_nonresident_share, from generate.cpp)\n"
    "double g_nonres_share = 0.0;\ninline int ring_slots(size_t T) {")
sub("""    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;""",
"""    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    // SYCL engine: the stream-all walk copies EVERY non-resident expert of a layer, routed or not: with a big host tier (the
    // IQ2_XS: a quarter of the experts in the pinned mirror) that is several times the routed ones, and a 2,184-token prompt
    // fell from ~570 to 254 tok/s on the B70. So by default only while the VRAM holds more than 90% of the pairs.
    // STRATA_PREFILL_STREAM_ALL=0 keeps routed-only staging, =1 forces the walk.
    static const int stream_all_env = [] { const char* e = std::getenv("STRATA_PREFILL_STREAM_ALL"); return e ? (e[0] == '1' ? 1 : 0) : -1; }();
    const bool stream_all_ok = stream_all_env == 1 || (stream_all_env == -1 && g_nonres_share < 0.10);
    if (!stream_all_ok) return STAGE;
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;""")
sub("inline int stage_slots(size_t T) { return std::max(ring_slots(T), STAGE_GRP); }",
    "// A770 port: STRATA_PF_XMX=2 holds up to a group of staged experts until its launch, so routed-only staging needs\n"
    "// that many more slots for the lookahead to keep copying (the slots are only reused once the group's event is in)\n"
    "inline int stage_slots() { return strata::prefill::xmx::mode() == 2 ? STAGE + strata::prefill::xmx::kMaxGroup : STAGE; }\n"
    "inline int stage_slots(size_t T) { return std::max(std::max(ring_slots(T), STAGE_GRP), stage_slots()); }   // (and XMX=2's group)")
i = s.index("constexpr int DQ = 2;"); j = s.index("\n", i) + 1
s = s[:j] + ("// A770 port: STRATA_PF_XMX=1 dequantizes a whole group of experts, then one grouped XMX launch per product\n"
             "inline int dq_slots() { return strata::prefill::xmx::mode() == 1 ? strata::prefill::xmx::kMaxGroup : DQ; }\n") + s[j:]


# 3. the SYCL copy's Stager (one job at a time; GGUF reads by the stager's thread; DMA completion as a sequence number in
#    page-locked memory: the Level Zero v2 adapter did not survive host waits on queue events), with our batch knobs
def struct_block(text, name):
    m = re.search(r"^struct " + name + r" \{\n", text, re.M)
    a = m.start()
    b = text.index("\n};\n", a) + 4
    return a, b


a, b = struct_block(s, "Stager")
ha, hb = struct_block(H, "Stager")
st = H[ha:hb]
st = st.replace("struct Stager {\n", "struct Stager {\n"
                "    // (ours: batched source reads; the SYCL engine reads one job at a time, so these only keep the API)\n"
                "    static constexpr int kMaxBatch = 32;\n    int batch = 1;\n", 1)
s = s[:a] + st + s[b:]

# 3b. (ported) the stager's batched source reads, and "a failed read stops the request, not the engine".  Our file: a failed
#     copy_blobs sets `failed` (wait() answers null, the launcher's copy check returns an error) and every job of the run is
#     still marked ready.  The SYCL Stager instead zero-filled the buffer on a failed GGUF read (silent: the request went on
#     with zeros as expert weights) and called std::abort() on a failed copy_blob.  Both now set `failed` the same way.
#     Batching: STRATA_STAGER_BATCH (default 1 = one job per claim, as the SYCL engine always ran).  A run of k <= kRing jobs
#     has distinct buffers; each job waits for its own buffer, its reads are one copy_blobs call, and only the host reads
#     change - every DMA is still queued per job by the launcher (issued_one).  GGUF jobs (gsrc) are never batched.
sub("""    // (ours: batched source reads; the SYCL engine reads one job at a time, so these only keep the API)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
""", """    // pp-opt, ported: the jobs one thread claims at once and reads as one copy_blobs call (a FileExpertSource over native
    // shards merges neighbouring blobs into one request).  STRATA_STAGER_BATCH, read where the stager is set up; 1 (the default
    // in the SYCL build) is one job per claim, as the SYCL engine always ran.  Only the host reads are batched: each job's DMA is still queued by the launching
    // thread, one job at a time (issued_one), so the DMAs in flight are the same as with batch 1.  A GGUF job (gsrc) is never
    // batched: its source has no copy_blobs, and the base one goes through blob(), which writes a ring shared by all threads.
    static constexpr int kMaxBatch = 32;
    int batch = 1;
""")
sub("""        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
""", """        batch = std::min(batch, kRing);   // a run's buffers are distinct only when batch <= kRing (the caller sets batch)
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
""")
# The caller (shared init code, also the CUDA build's) defaults batch to 8 for file-backed sources.  The SYCL stager
# never batched before this port, so its default stays 1; STRATA_STAGER_BATCH still sets it (the same env, read by the caller).
sub("""            const int want = bv ? std::atoi(bv) : files ? 8 : 1;
""", """            const int want = bv ? std::atoi(bv) : 1;   // SYCL: 1 by default (the CUDA default of 8 is not measured here)
""")
sub("""                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing)   // job j - kRing's DMA from this buffer is queued
                    while (issued.load(std::memory_order_acquire) <= j - kRing) std::this_thread::yield();
                // and done (#385) - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP)
                while (!buffer_free(b)) std::this_thread::yield();
                const Job& jb = jobs[(size_t) j];
                if (jb.gsrc != nullptr) {
                    if (!jb.gsrc->read_into(jb.l, jb.e, buf[b], jb.bytes)) {
                        std::fprintf(stderr, "prefill: reading expert %d of layer %d from the GGUF failed\\n", jb.e, jb.l);
                        std::memset(buf[b], 0, jb.bytes);
                    }
                } else if (jb.from == nullptr) {
                    std::memcpy(buf[b], jb.src, jb.bytes);
                } else if (!jb.from->copy_blob(jb.l, jb.e, buf[b])) {
                    std::fprintf(stderr, "prefill: the expert source could not copy expert %d of layer %d\\n", jb.e, jb.l);
                    std::abort();
                }
                ready[(size_t) j].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
""", """                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt, ported: a run of up to `batch` consecutive jobs (batch <= kRing: the run's buffers are distinct, and
                // the earliest unfinished run never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) {
                    if (i >= kRing)   // job i - kRing's DMA from this buffer is queued
                        while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                    // and done (#385) - for a generation's first kRing jobs that is the previous generation's last DMA from
                    // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP)
                    while (!buffer_free(i % kRing)) std::this_thread::yield();
                }
                // The run's reads.  A failed read or copy sets `failed` (wait() answers null from then on, and the launcher's
                // copy check ends the request).  Every job of the run is marked ready below on every path, so no waiter hangs,
                // and this thread never exits or aborts the engine.
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;   // every source job of a layer names the same source (the run's m.src)
                for (int i = j; i < j + k; ++i) {
                    const Job& jb = jobs[(size_t) i];
                    if (jb.gsrc != nullptr) {   // --stream-experts: this thread reads it from the GGUF (one read, never batched)
                        if (!jb.gsrc->read_into(jb.l, jb.e, buf[i % kRing], jb.bytes)) {
                            std::fprintf(stderr, "prefill: reading expert %d of layer %d from the GGUF failed (the request stops)\\n",
                                         jb.e, jb.l);
                            failed.store(true, std::memory_order_release);
                        }
                    } else if (jb.from == nullptr) {
                        std::memcpy(buf[i % kRing], jb.src, jb.bytes);
                    } else {
                        from = jb.from;
                        rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                    }
                }
                bool copy_ok = true;
                if (nr == 1) copy_ok = from->copy_blob(rl[0], re[0], rd[0]);   // one job: the call the SYCL stager always made
                else if (nr > 1) copy_ok = from->copy_blobs(rl, re, rd, nr);
                if (!copy_ok) {
                    std::fprintf(stderr, "prefill: the expert source could not copy expert %d of layer %d, %zu in its run (the request stops)\\n",
                                 re[0], rl[0], nr);
                    failed.store(true, std::memory_order_release);
                }
                for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
""")

# 4. Impl: the XMX=1 dequant group, the PLE sequence numbers
sub("    uint16_t* dq_gu[DQ] = {};\n    uint16_t* dq_d[DQ] = {};",
    "    uint16_t* dq_gu[strata::prefill::xmx::kMaxGroup > DQ ? strata::prefill::xmx::kMaxGroup : DQ] = {};   // A770: STRATA_PF_XMX=1 (dq_slots)\n"
    "    uint16_t* dq_d[strata::prefill::xmx::kMaxGroup > DQ ? strata::prefill::xmx::kMaxGroup : DQ] = {};")
a, b = struct_block(s, r"Prefill::Impl")
body = s[a:b]
body = body[:-4] + ("\n    // SYCL engine: the PLE uploads' completion, written by the queue into page-locked memory (see run_impl)\n"
                    "    uint64_t* ple_done_seq = nullptr;\n    uint64_t ple_want[2] = {};\n    uint64_t ple_seq = 0;\n};\n")
s = s[:a] + body + s[b:]
sub("        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);",
    "        if (!m.ple_done_seq) {   // SYCL engine: the PLE uploads' sequence numbers (page-locked)\n"
    "            m.ple_done_seq = sycl::malloc_host<uint64_t>(2, dpct::get_in_order_queue());\n"
    "            if (m.ple_done_seq) m.ple_done_seq[0] = m.ple_done_seq[1] = 0;\n            else ok = false;\n        }\n"
    "        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);")

# 5. run_impl: the PLE sequence numbers, the GGUF jobs
sub("""                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], m.cs) != cudaSuccess) {""",
"""                    cudaSuccess ||
                // SYCL engine: the upload's completion is a sequence number the queue writes into page-locked memory after
                // it (the host waiting on queue events hung the B70 under the Level Zero v2 adapter, 2026-10-02)
                [&] {
                    try { m.ple_want[ple_buf] = ++m.ple_seq; m.cs->fill<uint64_t>(m.ple_done_seq + ple_buf, m.ple_want[ple_buf], 1); return false; }
                    catch (const sycl::exception&) { return true; }
                }()) {""")
sub("""                if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }""",
"""                while (*(volatile const uint64_t*) (m.ple_done_seq + (ple_buf ^ 1)) < m.ple_want[ple_buf ^ 1])
                    std::this_thread::yield();   // SYCL engine: the sequence number above""")
sub("""        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;""",
"""        // SYCL engine, --stream-experts: a GGUF source's experts are read by the stager's thread itself (Stager::Job::gsrc);
        // STRATA_GGUF_PLAN_READ=1 reads them here instead
        static const bool plan_reads = [] { const char* v = std::getenv("STRATA_GGUF_PLAN_READ"); return v && v[0] == '1'; }();
        const core::GgufExpertSource* gsrc = plan_reads ? nullptr : dynamic_cast<const core::GgufExpertSource*>(m.src);
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;""")
sub("""                    if (m.src->prompt_copies(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});""",
"""                    if (gsrc != nullptr) {   // read by the stager's thread when its turn comes (see Stager::Job)
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), nullptr, (int32_t) l, e, gsrc});
                    } else if (m.src->prompt_copies(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});""")
sub("""                                job_of[j] = (int) js.size();
                                if (m.src->prompt_copies(l, e)) {   // CS-T: copied by the source""",
"""                                job_of[j] = (int) js.size();
                                if (gsrc != nullptr) {   // SYCL engine, --stream-experts: the stager's thread reads it from the GGUF
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), nullptr, (int32_t) l, e, gsrc});
                                    continue;
                                }
                                if (m.src->prompt_copies(l, e)) {   // CS-T: copied by the source""")

# 6. set_nonresident_share (generate.cpp calls it)
sub("void Prefill::set_pinned_share(double share) { g_pinned_share = share; }",
    "void Prefill::set_pinned_share(double share) { g_pinned_share = share; }\n"
    "void set_nonresident_share(double share) { g_nonres_share = share; }   // SYCL engine (see ring_slots)")

# 7. A770 port, STRATA_PF_XMX=2 (opt-in): the streamed walk's experts join an open group; the group's products are one
#    fused grouped XMX launch per product, decoding the quantized weights itself (xmx::iq_xmx_grouped).  Off by default.
#    Streamed walk only, no MMQ layer, no latent layer, and only where the layer's gate/up and down formats are the ones
#    the parity test covers.  The group's ring slots are released by one event after its down product (xflush).
sub(r"""                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
""", r"""                        // A770 port, STRATA_PF_XMX=2 (streamed walk, native pack, FP16 path): the experts' quantized blobs are
                        // held until a group of kXmxGroupMax, then each product runs over the group in one launch that decodes
                        // the weights itself.  Their ring slots are released by ONE event after the group's down product, and
                        // nothing is given back to the issuer while any are held.  (The formats the parity test covers: gate/up
                        // IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS, down IQ4_NL / Q2_0; a layer in another format keeps the dequantize +
                        // oneMKL path.)  Only in the streamed walk, never on an MMQ or latent layer, never with a tail (scales).
                        auto xmx2_fmt = [&]() {
                            if (!lay.native || lay.fmt[(size_t) l].tail_off) return false;
                            const int gt = lay.fmt[(size_t) l].gu_type, dt = lay.fmt[(size_t) l].d_type;
                            return (gt == 18 || gt == 21 || gt == 22 || gt == 23) && (dt == 20 || dt == 42);
                        };
                        const bool xmx2 = strata::prefill::xmx::mode() == 2 && stream_all && !use_mmq && !latent && xmx2_fmt();
                        if (strata::prefill::xmx::mode() == 2 && !xmx2) {
                            static bool said = false;
                            if (!said) {
                                said = true;
                                std::fprintf(stderr, "strata: STRATA_PF_XMX=2 not taken at layer %lld (stream_all %d, mmq %d, "
                                                     "native %d, formats %d/%d)\n", (long long) l, (int) stream_all,
                                             (int) use_mmq, (int) lay.native, lay.native ? lay.fmt[(size_t) l].gu_type : -1,
                                             lay.native ? lay.fmt[(size_t) l].d_type : -1);
                            }
                        }
                        const uint8_t* xg_g[strata::kernels::kXmxGroupMax];
                        const uint8_t* xg_u[strata::kernels::kXmxGroupMax];
                        const uint8_t* xg_d[strata::kernels::kXmxGroupMax];
                        int32_t xg_c[strata::kernels::kXmxGroupMax];
                        int xg_slots[strata::kernels::kXmxGroupMax];
                        int xg_n = 0, xg_ns = 0;
                        int64_t xg_r0 = 0;
                        auto xflush = [&]() {
                            if (xg_n == 0) return;
                            if (static bool said = false; !said) {
                                said = true;
                                std::fprintf(stderr, "strata: prompt experts on the fused grouped XMX (STRATA_PF_XMX=2)\n");
                            }
                            const auto& f = lay.fmt[(size_t) l];
                            int64_t nr = 0;
                            for (int i = 0; i < xg_n; ++i) nr += xg_c[i];
                            // measured (xmx_group_parity, 16 experts): the fused launch wins below ~200 rows per
                            // expert, dequantize + oneMKL above (gate/up 0.67-0.76x at 320); STRATA_PF_XMX_ROWS moves it
                            static const int xg_max = [] {
                                const char* v = std::getenv("STRATA_PF_XMX_ROWS");
                                return v ? std::atoi(v) : 200;
                            }();
                            if (nr / xg_n < xg_max) {
                                pt.mark(kPfGemmGU, cs);
                                strata::kernels::iq_xmx_grouped(f.gu_type, xg_g, xg_u, xg_c, xg_n, m.Xs + xg_r0 * N,
                                                                m.GU + xg_r0 * 1280, 1280, (int) N, m.cs);
                                swiglu_interleaved(m.GU + xg_r0 * 1280, m.Hh + xg_r0 * 640, nr, m.cs);
                                pt.mark(kPfGemmD, cs);
                                strata::kernels::iq_xmx_grouped(f.d_type, xg_d, nullptr, xg_c, xg_n, m.Hh + xg_r0 * 640,
                                                                m.Dm + xg_r0 * N, (int) N, 640, m.cs);
                            } else {
                                int64_t o = xg_r0;
                                for (int i = 0; i < xg_n; ++i) {
                                    const int q = i % DQ;
                                    pt.mark(kPfDequant, cs);
                                    strata::kernels::iq_dequant_gu_f16(f.gu_type, xg_g[i], xg_u[i], f.n_ff, f.n_embd,
                                                                       m.dq_gu[q], m.cs, nullptr);
                                    strata::kernels::iq_dequant_f16(f.d_type, xg_d[i], f.n_embd * f.n_ff, m.dq_d[q], m.cs, nullptr);
                                    pt.mark(kPfGemmGU, cs);
                                    m.gemm.f16(m.Xs + o * N, m.dq_gu[q], m.GU + o * 1280, xg_c[i], 1280, N);
                                    swiglu_interleaved(m.GU + o * 1280, m.Hh + o * 640, xg_c[i], m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    m.gemm.f16(m.Hh + o * 640, m.dq_d[q], m.Dm + o * N, xg_c[i], N, 640);
                                    o += xg_c[i];
                                }
                            }
                            if (xg_ns > 0) {
                                const int rel = xg_slots[xg_ns - 1];
                                cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < xg_ns; ++i) m.used_of[xg_slots[i]] = rel;
                            }
                            xg_n = 0;
                            xg_ns = 0;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
""")

# 8. compute(): the STRATA_PF_XMX=2 group intake, and the dequant ring's size for STRATA_PF_XMX=1 (dq_slots: DQ otherwise)
sub("""                            const int q = (int) (j % DQ);
""", """                            // A770 port, STRATA_PF_XMX=2: a streamed-walk expert joins the open group (see xflush)
                            if (xmx2) {
                                const auto& f = lay.fmt[(size_t) l];
                                if (xg_n == 0) xg_r0 = m.off[(size_t) e];
                                xg_g[xg_n] = blob_dev;
                                xg_u[xg_n] = blob_dev + f.up_off;
                                xg_d[xg_n] = blob_dev + f.down_off;
                                xg_c[xg_n] = m.cnt[(size_t) e];
                                ++xg_n;
                                if (slot >= 0) xg_slots[xg_ns++] = slot;
                                if (xg_n == strata::kernels::kXmxGroupMax || j + 1 == order.size()) xflush();
                                return true;
                            }
                            // A770 port, STRATA_PF_XMX=1 (mode 0 and latent layers: unchanged): the group's experts sit in dq slots
                            const bool xmx_on = strata::prefill::xmx::mode() == 1 && !latent;
                            const int q = (int) (j % (size_t) dq_slots());
""")

# 9. compute(): STRATA_PF_XMX=1 - the dequantized group goes through one grouped XMX GEMM per product (prefill/xmx_moe.hpp)
sub("""                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
""", """                            if (xmx_on) {
                                if (static bool said = false; !said) {
                                    said = true;
                                    std::fprintf(stderr, "strata: prompt experts on the grouped XMX GEMM (STRATA_PF_XMX=1)\\n");
                                }
                                // A770 port: the group's experts sit in dq slots 0..q, their rows back to back from the first
                                // one's (the order is by id and so are the offsets)
                                if (q + 1 < dq_slots() && j + 1 < order.size()) return true;
                                const size_t j0 = j - (size_t) q;
                                const int ng = q + 1;
                                int32_t gc[strata::prefill::xmx::kMaxGroup];
                                const uint16_t* wg[strata::prefill::xmx::kMaxGroup];
                                const uint16_t* wd[strata::prefill::xmx::kMaxGroup];
                                int64_t nr = 0;
                                for (int i = 0; i < ng; ++i) {
                                    gc[i] = m.cnt[(size_t) order[j0 + (size_t) i]];
                                    wg[i] = m.dq_gu[i]; wd[i] = m.dq_d[i];
                                    nr += gc[i];
                                }
                                const int64_t r0 = m.off[(size_t) order[j0]];
                                pt.mark(kPfGemmGU, cs);
                                if (nr / ng < strata::prefill::xmx::gu_max_mean()) {
                                    strata::prefill::xmx::grouped_f16(m.Xs + r0 * N, wg, gc, ng, m.GU + r0 * 1280, 1280,
                                                                      (int) N, m.cs);
                                } else {
                                    int64_t o = r0;
                                    for (int i = 0; i < ng; ++i) {
                                        m.gemm.f16(m.Xs + o * N, wg[i], m.GU + o * 1280, gc[i], 1280, N);
                                        o += gc[i];
                                    }
                                }
                                swiglu_interleaved(m.GU + r0 * 1280, m.Hh + r0 * 640, nr, m.cs);
                                pt.mark(kPfGemmD, cs);
                                strata::prefill::xmx::grouped_f16(m.Hh + r0 * 640, wd, gc, ng, m.Dm + r0 * N, (int) N, 640,
                                                                  m.cs);
                                return true;
                            }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
""")

# 10. the streamed walk: the open XMX=2 group gets its event before a slot is released, and the last group is flushed
#     at the walk's end (give_back only when XMX=2 held slots, so the default walk is the same)
sub("""                                    if (gg_nslots > 0) flush(0);   // the open group's slots get their event first
""", """                                    if (gg_nslots > 0) flush(0);   // the open group's slots get their event first
                                    if (xg_n > 0) xflush();   // A770 port: the open STRATA_PF_XMX=2 group, likewise
""")
sub("""                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
""", """                                    if ((!group_gather || gg_nslots == 0) && xg_ns == 0) give_back(consumed);   // its group was gathered
""")
sub("""                            release_to(m.g->n_expert);
""", """                            release_to(m.g->n_expert);
                            xflush();   // A770 port: the last STRATA_PF_XMX=2 group
                            if (xmx2) give_back(consumed);
""")

# 11. the dequantized experts' ring: dq_slots() deep (DQ unless STRATA_PF_XMX=1), in the buffers and in the byte count
sub("""    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(1280 * 2560, ok); m.dq_d[i] = o.take<uint16_t>(2560 * 640, ok); }
""", """    for (int i = 0; i < dq_slots(); ++i) { m.dq_gu[i] = o.take<uint16_t>(1280 * 2560, ok); m.dq_d[i] = o.take<uint16_t>(2560 * 640, ok); }
""")
sub("""    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(1280 * 2560, ok); o.take<uint16_t>(2560 * 640, ok); }
""", """    for (int i = 0; i < dq_slots(); ++i) { o.take<uint16_t>(1280 * 2560, ok); o.take<uint16_t>(2560 * 640, ok); }
""")

# 12. STRATA_PREFILL_FIRST (opt-in name, old default): a short first chunk, so the GPU starts while the rest of the prompt's PLE
#     rows are read.  Every chunk after it is the full C.  The chunk index math of co-prefill (c0 / C), the layer-major path
#     (ci * C) and a peer / layer split / planned chunk all assume C-sized chunks, so the short one is taken only in the plain
#     chunk-major loop (first_on, set once the layer-major decision is known, before that loop).
sub("""    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [this, &m, &ss, tokens, n, prev0, C](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = multi_ != nullptr ? multi_->len[(size_t) (c0 / C)] : std::min(C, n - c0);
""", """    const int32_t prev0[2] = {prev[0], prev[1]};
    // SYCL port: a short first chunk so the GPU starts while the rest of the prompt's PLE rows are still being read
    // (27k random 4 KB reads per 2k tokens, 330 ms at the drive's ~85k IOPS, otherwise all before the first kernel).
    // STRATA_PREFILL_FIRST=<tokens> (0: off), default 256 when the prompt is longer than twice that - but only when the
    // cache holds every expert: every chunk streams the experts the cache does not hold (over PCIe), so with part of the
    // model in the host mirror a short first chunk costs a whole extra pass of that stream (an Arc Pro B70 on IQ3_S: a
    // 4,095-token prompt 784 -> 1,002 tok/s without it).  STRATA_PREFILL_FIRST=<tokens> decides explicitly.
    const bool all_cached = m.cache != nullptr && m.g != nullptr && m.cache->slots() >= m.g->n_layers * m.g->n_expert;
    static const char* const first_env = std::getenv("STRATA_PREFILL_FIRST");
    const int64_t first_chunk = first_env ? std::atoll(first_env) : (all_cached ? 256 : 0);
    bool first_on = false;   // set before the chunk-major loop (see below)
    auto chunk_len = [&](int64_t c0) -> int64_t {
        if (c0 == 0 && first_on && first_chunk < C && n > 2 * first_chunk) return first_chunk;
        return std::min(C, n - c0);
    };
    auto ple_gather = [this, &m, &ss, tokens, n, prev0, C, &chunk_len](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = multi_ != nullptr ? multi_->len[(size_t) (c0 / C)] : chunk_len(c0);
""")
sub("""        const int64_t T = mj ? multi_->len[(size_t) ci] : std::min(C, n - c0), p0 = mj ? 0 : pos0 + c0;
""", """        const int64_t T = mj ? multi_->len[(size_t) ci] : chunk_len(c0), p0 = mj ? 0 : pos0 + c0;
""")
sub("""            if (c0 + C < n) {
""", """            if (c0 + chunk_len(c0) < n) {
""")
sub("""[&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1]""",
    """[&ple_gather, &ple_next_err, c1 = c0 + chunk_len(c0), b = ple_buf ^ 1]""")
sub("""    const int64_t streamed0 = stats_.experts_streamed;
""", """    // the short first chunk only in the chunk-major loop: not with the layer-major path (its ci * C), co-prefill (c0 / C),
    // a layer split (either end), a peer, a forced or planned chunk, or a helper stage
    first_on = !lm && first_chunk > 0 && multi_ == nullptr && hand_in_ == nullptr && next_ == nullptr && !helped &&
               forced == 0 && planned_C == 0 && m.pp == nullptr;
    const int64_t streamed0 = stats_.experts_streamed;
""")
sub("""        for (int64_t c0 = 0; c0 < n; c0 += C) {
""", """        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
""")

# 13. STRATA_PREFILL_TIMING: the chunk's setup laps (the host time between them, as the old SYCL copy printed them)
sub("""        const auto tsetup = Clock::now();
""", """        const auto tsetup = Clock::now();
        auto tlap = tsetup;   // STRATA_PREFILL_TIMING=1: where the host's chunk setup goes
        auto lap = [&](const char* what) {
            if (pt.on) { std::fprintf(stderr, "strata prefill timing: setup %s %.1f ms\\n", what, ms_since(tlap)); tlap = Clock::now(); }
        };
""")
sub("""            pt.mark(kPfStart, cs);
            // ---- embeddings, broadcast to the four streams""", """            pt.mark(kPfStart, cs);
            if (pt.on) { cudaStreamSynchronize(cs); lap("work queued before the chunk"); }
            // ---- embeddings, broadcast to the four streams""")
sub("""        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
""", """        if (setup) lap("embeddings");
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
""")
sub("""        if (setup) {
            if (mj) {
""", """        if (setup) lap("PLE rows");
        if (setup) {
            if (mj) {
""")
sub("""            if (phase == PH_SETUP)
                std::copy_n(m.steps_host.data(),""", """            lap("step records");
            if (phase == PH_SETUP)
                std::copy_n(m.steps_host.data(),""")
sub("""        } else if (stream_all) {
            issue_until((size_t) m.ring);""", """            lap("expert stream plan");
        } else if (stream_all) {
            issue_until((size_t) m.ring);""")

# 14. (review) the debug dump's last residual row: with the short first chunk the chunks no longer start at multiples of C
sub("""        const int64_t last = (n - 1) % C;
""", """        const int64_t last = chunk_len(0) < std::min(C, n) ? (n - 1 - chunk_len(0)) % C : (n - 1) % C;
""")

# 15. upstream PR #6566 (non-lookback layers on Battlemage): the residual write and RMS norm in one kernel
sub('#include "strata/prefill/kernels.hpp"\n',
    '#include "strata/prefill/kernels.hpp"\n#include "bmg_gdn_tiles.hpp"\n#include "bmg_gdn_residual.hpp"\n')
sub("""                } else if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo, ldx, xf16);
""", """                } else if (wnn) {
                    const int64_t row_stride = ldx > 0 ? ldx : D;
                    if (half == 0 && !core::is_qsa_layer(g, l) && !m.f16_io && !xf16 &&
                        use_bmg_gdn_tiles(*strata::q_of(m.cs), T) && N == 2560 && HC == 4 && row_stride % 2 == 0 &&
                        ((reinterpret_cast<uintptr_t>(m.R) | reinterpret_cast<uintptr_t>(m.bo) |
                          reinterpret_cast<uintptr_t>(wnn->data)) & 7u) == 0 &&
                        ((reinterpret_cast<uintptr_t>(m.xn16) | reinterpret_cast<uintptr_t>(m.xn16_lo)) & 3u) == 0) {
                        bmg_gdn_residual::write_norm(*strata::q_of(m.cs), m.R, m.bo, m.inj, HC, (const float*) wnn->data,
                                                     EPS, m.grs, m.xn16, m.xn16_lo, int(T), int(row_stride));
                    } else {
                        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                         m.xn16_lo, ldx, xf16);
                    }
""")

# 16. upstream d34c9a31e / a29977bd2 / 8fffe81d4 (prompt kernels of PR #3248): the QSA block scores as oneMKL GEMM tiles (default on a
#     Battlemage card from STRATA_SELECT_GEMM_MIN = 2048 blocks; STRATA_SELECT_GEMM=0 off, =1 every card), and the per-cell prompt
#     attention as the fallback when the ESIMD kernel refuses the pools (Battlemage only here; STRATA_ATTN_PERCELL=0 off, =1 any card)
sub('#include "bmg_gdn_residual.hpp"\n',
    '#include "bmg_gdn_residual.hpp"\n'
    '#include <oneapi/mkl.hpp>   // the QSA block scores as GEMM tiles\n'
    'namespace strata::kernels {   // SYCL-only entry points (qsa_select.dp.cpp, qsa_decode_attn.dp.cpp), kept out of the shared headers\n'
    'void qsa_block_scores_reduce(const float* S, int64_t ld, int64_t b0, int64_t nb, const float* dead, const float* q_idx,\n'
    '                             const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores, void* stream);\n'
    'void qsa_prompt_attn_percell(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,\n'
    '                             int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);\n'
    '}\n')
sub("""                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active))
""", """                        // SYCL: the scores as oneMKL FP32 GEMM tiles (pooled keys x the batch's indexer queries) and a relu-sum
                        // (qsa_block_scores_reduce); FP32, another summation order than the warp kernel (not bitwise).  The tile
                        // lives in the attention scratch, free until this layer's attention.  Default: a Battlemage card, from
                        // STRATA_SELECT_GEMM_MIN blocks (2048; +19% to +28% prompt at 100K-128K on 2x Arc Pro B65, upstream);
                        // STRATA_SELECT_GEMM=0 the warp kernel always, =1 the GEMM on every card.
                        static const int sel_gemm_mode = [] { const char* v = std::getenv("STRATA_SELECT_GEMM"); return v ? std::atoi(v) : -1; }();
                        static const int64_t sel_gemm_min = [] { const char* v = std::getenv("STRATA_SELECT_GEMM_MIN"); return v ? (int64_t) std::atoll(v) : (int64_t) 2048; }();
                        const bool sel_gemm = sel_gemm_mode > 0 || (sel_gemm_mode < 0 && active >= sel_gemm_min &&
                                                                    strata::intel_gpu_gen(m.cs->get_device()) == strata::IntelGpuGen::Battlemage);
                        const int64_t sel_tile = std::min<int64_t>(8192, (int64_t) ((uint64_t) m.attn_batch *
                            strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s) / (uint64_t) (nb * 4)));
                        bool sel_done = false;
                        if (sel_gemm && !old_sel && m.attn_scratch != nullptr && s.idx_dim == 128 && s.idx_n_head == 4 && sel_tile >= 256) {
                            try {
                                for (int64_t b0 = 0; b0 < active; b0 += sel_tile) {
                                    const int64_t nbk = std::min<int64_t>(sel_tile, active - b0);
                                    oneapi::mkl::blas::column_major::gemm(*m.cs, oneapi::mkl::transpose::trans,
                                                                          oneapi::mkl::transpose::nontrans, nbk, nb * 4, 128,
                                                                          1.0f, st.idx_pooled + b0 * 128, 128,
                                                                          m.q_idx + t0 * 512, 128, 0.0f, m.attn_scratch, sel_tile);
                                    strata::kernels::qsa_block_scores_reduce(m.attn_scratch, sel_tile, b0, nbk, st.idx_dead,
                                                                             m.q_idx + t0 * 512, steps0, nb, m.max_blocks,
                                                                             m.sel_scores, m.cs);
                                }
                                sel_done = true;
                                static bool told = false;
                                if (!told) { told = true; std::fprintf(stderr, "strata: prompt block selection on oneMKL GEMM tiles (STRATA_SELECT_GEMM)\\n"); }
                            } catch (const std::exception& ex) {
                                static bool said = false;
                                if (!said) std::fprintf(stderr, "prefill: the GEMM block scores failed (%s); the warp kernel instead\\n", ex.what());
                                said = true;
                            }
                        }
                        if (!sel_done && (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active)))
""")
sub("""                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,""",
"""                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            // SYCL: the scores one work-item per cell (qsa_prompt_attn_percell, 128-cell chunks; FP32, not bitwise
                            // with the warp kernel), reached when the ESIMD kernel refused the pools.  Default on a Battlemage
                            // card; STRATA_ATTN_PERCELL=0 the warp kernel, =1 every card.
                            static const int percell_env = [] { const char* v = std::getenv("STRATA_ATTN_PERCELL"); return v ? std::atoi(v) : -1; }();
                            if (percell_env > 0 || (percell_env < 0 &&
                                    strata::intel_gpu_gen(m.cs->get_device()) == strata::IntelGpuGen::Battlemage)) {
                                static bool told = false;
                                if (!told) { told = true; std::fprintf(stderr, "strata: prompt attention on the per-cell kernel (STRATA_ATTN_PERCELL)\\n"); }
                                strata::kernels::qsa_prompt_attn_percell(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                                         m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                         s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                                continue;
                            }
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,""")

# 17. upstream f59c0da97 (#5405): release() destroys only queues the prompt path created.  Our file starts `copy` and `kv_copy` at
#     nullptr (cudaStream_t 0 = the default queue) and makes them with cudaStreamCreate*, so a borrowed default queue is never
#     destroyed (cudaStreamDestroy(nullptr) does nothing); this only clears both pointers after the destroy, as upstream does.
sub("""    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
""", """    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    impl_->copy = nullptr;
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
    impl_->kv_copy = nullptr;
""")

# 18. upstream 2856a8045 / ebdfaacd1 / 9a01b6e3b / c765c5f87: the fused int8 DPAS expert products (sycl/src/prefill/esimd_moe.dp.cpp),
#     auto on a Battlemage GPU, STRATA_PREFILL_MMQ=0 (alias STRATA_PF_I8=0) off.  They ride the held group of the STRATA_PF_XMX=2 walk
#     (step 7), so they run where that walk runs (the streamed walk, no MMQ and no latent layer) and only for the formats they cover
#     (IQ3_S / IQ3_XXS / IQ2_S gate/up with IQ4_NL / Q2_0 down, the 640 x 2560 expert, no tail); every other layer keeps our path.
I8_UP = "c765c5f87:sycl/src/prefill/prefill.cpp"   # upstream's prefill.cpp at the commit that made the int8 path automatic
U = subprocess.run(["git", "-C", W, "show", I8_UP], capture_output=True, text=True, check=True).stdout
sub('#include "strata/prefill/xmx_moe.hpp"\n', '#include "strata/prefill/xmx_moe.hpp"\n#include "strata/prefill/esimd_moe.hpp"\n')
sub("#include <algorithm>\n", "#include <algorithm>\n#include <set>\n#include <map>\n#include <stdexcept>\n#include <sys/stat.h>\n#include <tuple>\n")
a = U.index("// 151-b70: the fused int8 DPAS expert products (prefill/esimd_moe.dp.cpp, Battlemage).")
b = U.index("constexpr int DQ = 2;")
blk = U[a:b]
sub("inline int stage_slots() { return strata::prefill::xmx::mode() == 2 ? STAGE + strata::prefill::xmx::kMaxGroup : STAGE; }\n", blk)
a = U.index("// ------------------------------------------------------------------------------------------------ 151-b70: int8 or FP16 experts")
b = U.index("Prefill::Prefill() : impl_(new Impl) {}")
cal = U[a:b]
sub("Prefill::Prefill() : impl_(new Impl) {}", cal + "Prefill::Prefill() : impl_(new Impl) {}")
sub("    cudaGetDevice(&m.device);\n",
    "    cudaGetDevice(&m.device);\n"
    "    if (static bool said_i8 = false; !said_i8 && i8_mode(m.cs) != 0) {\n"
    "        said_i8 = true;\n"
    "        std::fprintf(stderr, \"strata: int8 prompt experts are on (%s); STRATA_PREFILL_MMQ=0 turns them off\\n\",\n"
    "                     i8_env() == nullptr ? \"Battlemage default, auto\" : \"STRATA_PREFILL_MMQ set\");\n"
    "    }\n")
sub("                        const bool xmx2 = strata::prefill::xmx::mode() == 2 && stream_all && !use_mmq && !latent && xmx2_fmt();\n",
    """                        const bool xmx2_only = strata::prefill::xmx::mode() == 2 && stream_all && !use_mmq && !latent && xmx2_fmt();
                        // the fused int8 DPAS products (IQ3_S gate/up, IQ4_NL down, the 640 x 2560 expert), the same held group of
                        // staged experts as above; only where the XMX=2 walk would run (streamed walk, no MMQ / latent layer, no tail)
                        const int i8m = i8_mode(m.cs);
                        const bool i8on = !xmx2_only && i8m != 0 && stream_all && !use_mmq && !latent && lay.native &&
                                          !lay.fmt[(size_t) l].tail_off &&
                                          (lay.fmt[(size_t) l].gu_type == 21 || lay.fmt[(size_t) l].gu_type == 18 || lay.fmt[(size_t) l].gu_type == 22) &&
                                          (lay.fmt[(size_t) l].d_type == 20 || lay.fmt[(size_t) l].d_type == 42) &&
                                          lay.fmt[(size_t) l].n_ff == 640 && lay.fmt[(size_t) l].n_embd == 2560 &&
                                          strata::prefill::i8::available(m.cs);
                        const bool xmx2 = xmx2_only || i8on;
                        if (i8_env() != nullptr && i8m != 0 && lay.native) {
                            static std::set<std::tuple<int, int, int, int, int>> said_fmt;
                            const auto& ff = lay.fmt[(size_t) l];
                            if (said_fmt.insert({ff.gu_type, ff.d_type, (int) ff.n_ff, (int) ff.n_embd, (int) i8on}).second)
                                std::fprintf(stderr, "strata: layer %lld experts gate/up type %d, down type %d, n_ff %d, n_embd %d -> int8 path %s\\n",
                                             (long long) l, ff.gu_type, ff.d_type, (int) ff.n_ff, (int) ff.n_embd, i8on ? "yes" : "no");
                        }
""")
# the group launch: upstream's int8 branch of xflush, with our FP16 fallback kept in the same place
a = U.index("                            if (i8on) {\n                                // STRATA_PREFILL_MMQ=1: always;")
b = U.index("                                xg_n = 0;\n                                xg_ns = 0;\n                                return;\n                            }\n", a) + len("                                xg_n = 0;\n                                xg_ns = 0;\n                                return;\n                            }\n")
i8blk = U[a:b].replace("dpct::sync_barrier(m.used[rel], m.cs);", "cudaEventRecord(m.used[rel], m.cs);")   # our compat layer's event record
sub("""                            if (static bool said = false; !said) {
                                said = true;
                                std::fprintf(stderr, "strata: prompt experts on the fused grouped XMX (STRATA_PF_XMX=2)\\n");
                            }
                            const auto& f = lay.fmt[(size_t) l];
                            int64_t nr = 0;
                            for (int i = 0; i < xg_n; ++i) nr += xg_c[i];
""", """                            const auto& f = lay.fmt[(size_t) l];
                            int64_t nr = 0;
                            for (int i = 0; i < xg_n; ++i) nr += xg_c[i];
""" + i8blk + """                            if (static bool said = false; !said) {
                                said = true;
                                std::fprintf(stderr, "strata: prompt experts on the fused grouped XMX (STRATA_PF_XMX=2)\\n");
                            }
""")

open(f"{W}/sycl/src/prefill/prefill.cpp", "w").write(s)
print("prefill.cpp rebuilt:", s.count("\n"), "lines")
