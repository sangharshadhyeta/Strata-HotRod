// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "strata/core/expert_source.hpp"
#include "strata/core/learned_identity.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/latent_share.hpp"   // latent-experts branch: the D rows and the group labels the CPU pool reads
#include "strata/core/on_device.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include "strata/core/pinned.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/cpu/kq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <deque>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <system_error>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <mutex>
#include <unordered_map>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // std::numeric_limits<T>::max() below
#endif
#include <windows.h>
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach/mach.h>   // host_statistics64: the available memory
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cerrno>
#include <linux/aio_abi.h>   // the kernel's own asynchronous reads (io_submit): no library, allowed by Docker's seccomp
#include <sched.h>   // STRATA_PAGECACHE_WARM_GIB: SCHED_IDLE for the warm thread
#include <sys/syscall.h>
#endif

// a 64-bit seek (as in pinned.cu): the 32-bit `fseek` wraps past 4 GiB, and the spelling differs per platform
#ifndef STRATA_FSEEK64
#ifdef _WIN32
#define STRATA_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define STRATA_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif
#endif

namespace strata::core {

namespace detail {

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // memory.stat's inactive_file can race memory.current, so bound it to charged usage first.
    uint64_t reclaimable = std::min(stat.inactive_file, stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

uint64_t clamp_resident_budget(uint64_t requested, uint64_t physical, uint64_t commit, uint64_t headroom) {
    const uint64_t available = std::min(physical, commit);
    const uint64_t room = available > headroom ? available - headroom : 0;
    if (requested <= room) return requested;
    const uint64_t margin = 256ull << 20;
    return room > margin ? room - margin : 0;
}

bool pin_depends_on_reclaim(uint64_t free_now, uint64_t bytes, uint64_t reserve) {
    return bytes > 0 && free_now < bytes + reserve;
}

bool pin_step_fits(uint64_t available, uint64_t step, uint64_t reserve) {
    return available >= step + reserve;
}

uint64_t meminfo_bytes(const std::string& meminfo_text, const std::string& key) {
    std::istringstream in(meminfo_text);
    std::string line;
    const std::string want = key + ":";
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string k, unit;
        uint64_t value = 0;
        if (fields >> k >> value && k == want) {
            fields >> unit;
            return unit == "kB" ? value * 1024 : value;
        }
    }
    return 0;
}

uint64_t numa_pin_free(uint64_t global_free, const std::vector<uint64_t>& node_free) {
    if (node_free.size() < 2) return global_free;
    const uint64_t smallest = *std::min_element(node_free.begin(), node_free.end());
    return std::min<uint64_t>(global_free, smallest * (uint64_t) node_free.size());
}

std::string page_cache_hint(const std::string& meminfo_text) {
    const uint64_t cache = meminfo_bytes(meminfo_text, "Cached") + meminfo_bytes(meminfo_text, "Buffers");
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start strata serve with "
                  "STRATA_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err) {
    const size_t blobs = (size_t) (n_layers * n_expert);
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers || offsets.size() != blobs) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    std::vector<std::pair<int32_t, int32_t>> sorted;
    for (const auto& region : regions) {   // validate the whole request before touching the plan
        for (const auto& pair : region)
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
        sorted = region;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 1; i < sorted.size(); ++i)
            if (sorted[i] == sorted[i - 1]) {
                err = "append_stage_lend_regions: a stage's lend region repeats an expert";
                return -1;
            }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy: the complement, or a
                                                                  // CUDA0 lend slot the region is asked to skip
            const uint64_t b = layer_blob_bytes[(size_t) pair.first];
            if (b > cap_bytes - bytes) break;                     // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

}  // namespace detail

namespace {

#if defined(__linux__)
/// True when `path` is a cgroup v2 group whose cgroup.controllers is readable and does not list "memory".
bool cgroup_lacks_memory_controller(const std::filesystem::path& path) {
    std::ifstream input(path / "cgroup.controllers");
    if (!input) return false;
    for (std::string name; input >> name;)
        if (name == "memory") return false;
    return input.eof();
}

bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             detail::CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;

    bool inactive_file = false, file_dirty = false, file_writeback = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        }
    }
    if (!input.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}
#endif

}  // namespace

namespace detail {

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root) {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    m.available = (uint64_t) status.ullAvailPhys;
    m.commit = (uint64_t) status.ullAvailPageFile;
    return m.available > 0;
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
    }
    if (bytes == 0) return false;
    // Account for the tightest cgroup ancestor limit when its normal mount is visible.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    std::ifstream groups(self_cgroup);
    if (!groups) return false;
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0 || !std::filesystem::is_directory(path)) return false;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            // The host's root cgroup has no memory.max; ordinary child groups must expose their limits - unless the
            // parent leaves the memory controller off, so the group's cgroup.controllers does not list it (elogind
            // sessions on sysvinit hosts, such as Devuan): no limit at that level.
            if (!readable && !(!std::filesystem::exists(path / "memory.max") &&
                               (path == root ? std::filesystem::exists(path / "cgroup.controllers")
                                             : cgroup_lacks_memory_controller(path)))) return false;
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) return false;
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) return false;
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) return false;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // #633: cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An
        // unlimited group says a number near 2^63 (rounded to its page size); a group whose files are not
        // visible (no mount in this namespace) is skipped - MemAvailable alone, as with no cgroup at all.
        const std::filesystem::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                bytes = std::min(bytes, usage < cap ? cap - usage : 0);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.available = bytes;
    return true;
#elif defined(__APPLE__)
    // macOS: free + inactive + purgeable pages (what the OS can hand out without swapping), as vm_stat reports them
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_bytes = 0;
    if (host_page_size(mach_host_self(), &page_bytes) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    m.available = ((uint64_t) vs.free_count + vs.inactive_count + vs.purgeable_count) * (uint64_t) page_bytes;
    return m.available > 0;
#else
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_bytes = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_bytes <= 0 ||
        (uint64_t) pages > std::numeric_limits<uint64_t>::max() / (uint64_t) page_bytes) return false;
    m.available = (uint64_t) pages * (uint64_t) page_bytes;
    return m.available > 0;
#endif
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes, uint64_t* commit = nullptr) {
    detail::HostMemory m;
    if (!detail::host_available_memory(m)) return false;
    bytes = m.available;
    if (commit != nullptr) *commit = m.commit;
    return bytes > 0;
}

/// #1250: the pages that are really free (MemFree), not the reclaimable cache MemAvailable counts; false when unknown.
bool free_memory_bytes(uint64_t& bytes) {
#if defined(__linux__)
    std::ifstream info("/proc/meminfo");
    if (!info) return false;
    std::stringstream text;
    text << info.rdbuf();
    bytes = detail::meminfo_bytes(text.str(), "MemFree");
    if (bytes == 0) return false;
    // 0.1.42: a multi-socket host's nodes each have their own free pages; judge by the emptiest one too
    std::vector<uint64_t> nodes;
    for (int n = 0; n < 64; ++n) {
        std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
        if (!node) break;
        std::string line;
        while (std::getline(node, line)) {
            std::istringstream f(line);
            std::string a, id, key;
            uint64_t kb = 0;
            if (f >> a >> id >> key >> kb && key == "MemFree:") { nodes.push_back(kb * 1024); break; }
        }
    }
    bytes = detail::numa_pin_free(bytes, nodes);
    return bytes > 0;
#else
    bytes = 0;
    return false;
#endif
}

void log_complement_memory(const char* stage, uint64_t requested) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        std::fprintf(stderr, "FileExpertSource: %s: GlobalMemoryStatusEx failed (error %lu)\n", stage, GetLastError());
        return;
    }
    std::fprintf(stderr, "FileExpertSource: %s: requested %.2f GiB, available RAM %.2f GiB, available commit %.2f GiB "
                         "(limit %.2f GiB), available virtual address space %.2f GiB\n",
                 stage, (double) requested / 1073741824.0, (double) status.ullAvailPhys / 1073741824.0,
                 (double) status.ullAvailPageFile / 1073741824.0, (double) status.ullTotalPageFile / 1073741824.0,
                 (double) status.ullAvailVirtual / 1073741824.0);
#else
    (void) stage;
    (void) requested;
#endif
}

/// #286: an unbuffered file handle - a HANDLE on Windows, an O_DIRECT descriptor (as a pointer-sized integer) on Linux.
void close_direct(void* h) {
#if defined(_WIN32)
    CloseHandle((HANDLE) h);
#else
    ::close((int) (intptr_t) h);
#endif
}

/// #286/#577: whether the file tier reads its `read_bytes` unbuffered, beside `arena_bytes` of RAM copy still to be
/// taken.  Windows times probe reads too (experts_unbuffered); on Linux the same rule as its `cache_counts = false`
/// arm decides: whether the file cache could keep those bytes at all, from MemAvailable and the tightest cgroup
/// limit (host_available_memory).  STRATA_UNBUFFERED_LOAD=1 / 0 forces it either way, as on Windows.
bool file_tier_unbuffered(const std::vector<std::string>& paths, uint64_t arena_bytes, uint64_t read_bytes,
                          std::string& why) {
#if defined(_WIN32)
    return experts_unbuffered(paths, arena_bytes, why, /*cache_counts=*/false, read_bytes);
#elif defined(__linux__)
    (void) paths;
    if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        return env[0] != '0';
    }
    uint64_t avail = 0;
    if (!available_memory_bytes(avail)) {
        why = "the available RAM is unknown";
        return false;
    }
    // #1194: the experts read from the files are a skewed set: a cache holding a twentieth of them (at least 1.5 GiB)
    // serves most of the repeats, and beat the unbuffered reads at every room measured (it reads 2 to 7 times less from
    // the drive).  `avail` already has what this process and the cgroup hold taken off, so 1 GiB is left for the rest.
    // #1752 (KevinX8): ROCm queues are suspended while the kernel reclaims around the process's HMM-tracked arena
    // (#1691) on an MI50 (gfx906): the cached reads churn the page cache and reclaim unmaps the arena, so the gfx906
    // backend keeps the old room >= read_bytes rule.  Other HIP cards (gfx1201 measured: not affected) keep the new
    // rule; STRATA_FILE_CACHE_OLD_RULE=1 / 0 forces the old rule on / off on any Linux build.
    bool old_rule = false;
#if defined(STRATA_HIP_GFX906)
    old_rule = true;
#endif
    if (const char* r = std::getenv("STRATA_FILE_CACHE_OLD_RULE"); r != nullptr && r[0] != '\0') old_rule = r[0] != '0';
    const bool keepable = old_rule
        ? strata::platform::file_cache_keeps(avail, arena_bytes, read_bytes)
        : strata::platform::file_cache_keeps(avail, arena_bytes, read_bytes, 1ull << 30, 0.05, 3ull << 29);
    char msg[256];
    std::snprintf(msg, sizeof msg, "%.1f GiB available, %.1f GiB of it still to be taken by the RAM copy, %.1f GiB "
                  "of experts read from the files: the file cache %s keep the ones that come back",
                  (double) avail / (1ull << 30), (double) arena_bytes / (1ull << 30), (double) read_bytes / (1ull << 30),
                  keepable ? "can" : "cannot");
    why = msg;
    return !keepable;
#else
    (void) paths; (void) arena_bytes; (void) read_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

}  // namespace

// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::~FileExpertSource() { close(); }

// The microseconds since `t0` (the timers below: a clock read and an atomic add each, on paths that run per blob or per window).
// STRATA_IO_TIMERS=1 (diagnosis, off by default): the blob()/prefetch() timers below read the clock only when it is set;
// off, tnow() is the zero time point and us_since() of it is 0 (no clock reads on the fetch path).
static bool io_timers_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_IO_TIMERS"); return v != nullptr && v[0] == '1'; }();
    return on;
}
static inline std::chrono::steady_clock::time_point tnow() {
    return io_timers_on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
}
static inline uint64_t us_since(std::chrono::steady_clock::time_point t0) {
    if (t0 == std::chrono::steady_clock::time_point{}) return 0;
    return (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

#if defined(__linux__)
namespace {
/// Bytes of [p, p + n) whose pages are in the page cache (mincore, page-granular); 0 when the call fails.
uint64_t resident_in(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    static thread_local std::vector<unsigned char> vec;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n + 4095) & ~(uintptr_t) 4095;
    vec.resize((size_t) ((e - a) / 4096));
    if (mincore((void*) a, (size_t) (e - a), vec.data()) != 0) return 0;
    uint64_t pages = 0;
    for (unsigned char c : vec) pages += c & 1;
    return std::min<uint64_t>(n, pages * 4096);
}
/// A cheap residency probe: the first, last and two inner pages; the bytes of the range when all four are cached, else 0.
uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n - 1) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    for (uintptr_t x : at) {
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}
bool resident_sampled_n(const uint8_t* p, uint64_t n) { return resident_sampled(p, n) >= n; }
/// The whole range with pread (a short read continues); false on an error or an end of file.
bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}
}  // namespace
#endif

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (!role_ptr_.empty()) {
        if (unmapped_) return 0;   // the GGUF views are closed (drop_mapping)
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            out[r] = {p, per, f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (p - maps_[f].base), at};
            at += per;
        }
        return 3;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return 0;
    out[0] = {b, layer_blob_bytes_[(size_t) layer], io_fds_.empty() ? -1 : io_fds_[0], (uint64_t) (b - base_), 0};
    return 1;
}

uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const {
    total = 0;
#if defined(__linux__)
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_in(sp[i].p, sp[i].n) : resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    c.cached_bytes = io_cached_.load(std::memory_order_relaxed);
    c.uncached_bytes = io_uncached_.load(std::memory_order_relaxed);
    c.pread_bytes = io_pread_bytes_.load(std::memory_order_relaxed);
    c.pread_us = io_pread_us_.load(std::memory_order_relaxed);
    c.pread_n = io_pread_n_.load(std::memory_order_relaxed);
    c.pf_jobs = io_pf_jobs_.load(std::memory_order_relaxed);
    c.pf_demand = io_pf_demand_.load(std::memory_order_relaxed);
    c.pf_read_blobs = io_pf_blobs_.load(std::memory_order_relaxed);
    c.pf_resident_skips = io_pf_skips_.load(std::memory_order_relaxed);
    c.pf_dropped = io_pf_dropped_.load(std::memory_order_relaxed);
    c.pf_stale = io_pf_stale_.load(std::memory_order_relaxed);
    c.pf_used = io_pf_used_.load(std::memory_order_relaxed);
    c.pf_unused = io_pf_unused_.load(std::memory_order_relaxed);
    c.guess_cap = (uint64_t) io_guess_cap_.load(std::memory_order_relaxed);
    c.guess_cap_min = (uint64_t) io_guess_cap_min_.load(std::memory_order_relaxed);
    c.guess_cap_max = (uint64_t) io_guess_cap_max_.load(std::memory_order_relaxed);
    c.guess_moves = io_guess_moves_.load(std::memory_order_relaxed);
    c.crit_us = io_crit_us_.load(std::memory_order_relaxed);
    c.crit_n = io_crit_n_.load(std::memory_order_relaxed);
    c.blob_n = n_blob_.load(std::memory_order_relaxed);
    c.blob_us = t_blob_us_.load(std::memory_order_relaxed);
    c.blob_lock_us = t_blob_lock_us_.load(std::memory_order_relaxed);
    c.blob_wait_us = t_blob_wait_us_.load(std::memory_order_relaxed);
    c.pf_calls = n_pf_calls_.load(std::memory_order_relaxed);
    c.pf_probe_us = t_pf_probe_us_.load(std::memory_order_relaxed);
    c.pf_fill_us = t_pf_fill_us_.load(std::memory_order_relaxed);
    c.pf_thread_us = t_pf_thread_us_.load(std::memory_order_relaxed);
    for (int b = 0; b < 2; ++b)
        for (int a = 0; a < 6; ++a) c.arr[b][a] = io_arr_[b][a].load(std::memory_order_relaxed);
    return c;
}

void FileExpertSource::set_io_prefetch(bool on, int threads) {
    io_stop();
#if defined(__linux__)
    if (!on) return;
    // unbuffered readers batch their own reads - except under the RAM overlay once the complement holds the room: then the
    // pipeline's reads are the O_DIRECT ones (copy_from_files reads direct_ first), so the page cache keeps no copy
    if (base_ == nullptr || paths_.empty() || (!direct_.empty() && !io_overlay_active())) return;
    std::vector<int> fds;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // read exactly the range asked for, no read-ahead beyond it
        fds.push_back(fd);
    }
    io_fds_ = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    if (!warm_stamp_) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    // default 2 since 24 Oct (was 8): of ~25,000 guesses read ahead only ~3,000 were used, and 8 threads' wasted reads queued in
    // front of the decode's own reads on the drive; 2 threads: +8% code, +15% reasoning, +8% prose, drive wait 3.8-4.7 -> 2.5-3.3 s
    // (two runs each, IQ3_S on the 3060 box's NVMe).  STRATA_IO_PF_THREADS=<n> sets it
    // STRATA_IO_PF_THREADS=auto (opt-in, untested): eight workers, and the guesses in flight follow the decode's read times (auto_read)
    const char* pft = std::getenv("STRATA_IO_PF_THREADS");
    io_auto_ = pft != nullptr && std::strcmp(pft, "auto") == 0;
    io_threads_ = io_auto_ ? 8 : (threads > 0 ? threads : 2);
    io_guess_busy_ = 0;
    io_guess_held_ = false;
    io_guess_cap_.store(2, std::memory_order_relaxed);
    io_guess_cap_min_.store(2, std::memory_order_relaxed);
    io_guess_cap_max_.store(2, std::memory_order_relaxed);
    io_guess_moves_.store(0, std::memory_order_relaxed);
    auto_n_.store(0, std::memory_order_relaxed);
    auto_us_.store(0, std::memory_order_relaxed);
    auto_bytes_.store(0, std::memory_order_relaxed);
    auto_floor_ = 0.0;
    auto_moves_said_ = 0;
    auto_said_ = std::chrono::steady_clock::time_point{};
    if (io_auto_)
        std::fprintf(stderr, "FileExpertSource: guess reads in flight set by the decode's read times (STRATA_IO_PF_THREADS=auto, 1-8)\n");
    if (const char* v = std::getenv("STRATA_IO_PF_AHEAD")) io_ahead_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("STRATA_IO_DEMAND_FIRST")) io_demand_first_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("STRATA_IO_EDF")) io_edf_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("STRATA_IO_PF_YIELD")) io_yield_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("STRATA_IO_ARRIVAL")) io_arrival_ = std::atoi(v) != 0;
    if (io_edf_ || io_yield_)
        std::fprintf(stderr, "FileExpertSource: read-ahead order %s%s\n", io_edf_ ? "next layer first (STRATA_IO_EDF)" : "newest first",
                     io_yield_ ? ", no guess started while the decode's own reads run (STRATA_IO_PF_YIELD)" : "");
    // a switch that does nothing in this combination: said, rather than measured as an arm that is the control
    if (io_yield_ && io_demand_first_)
        std::fprintf(stderr, "FileExpertSource: STRATA_IO_PF_YIELD has no effect with STRATA_IO_DEMAND_FIRST (its demand reads go "
                             "through the I/O threads, not the decode's own reads)\n");
    {   // experts.bin: fill the page cache from the workers and let the kernels read the mapping; otherwise stage.
        // solid-wins fork: staging is the DEFAULT (SPEC.md T1 measured the staged variant; the fill variant was not
        // measured on this box). STRATA_IO_PF_STAGE=0 selects the fill variant.
        const char* v = std::getenv("STRATA_IO_PF_STAGE");
        const bool stage = v == nullptr || std::atoi(v) != 0;
        io_fill_ = role_ptr_.empty() && !stage && direct_.empty();   // the fill variant reads the page cache: never over O_DIRECT
    }
    io_pf_ = true;
    // the page-cache counts of handed-out blobs are statistics only (the request line's "page cache held"): STRATA_IO_STATS=1;
    // the prefetch's own residency checks (copy_from_files) run on io_pf_ and do not need it
    if (const char* sv = std::getenv("STRATA_IO_STATS")) io_stats_ = std::atoi(sv) != 0;
    io_quit_ = false;
    for (int i = 0; i < io_threads_; ++i) io_workers_.emplace_back([this] { io_worker(); });
#else
    (void) on; (void) threads;
#endif
}

void FileExpertSource::io_stop() {
    std::deque<std::pair<int32_t, int32_t>> left;   // demand reads no worker took: their reservations are released below
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_quit_ = true;
        io_q_.clear();
        left.swap(io_dq_);
    }
    io_cv_.notify_all();
    for (std::thread& t : io_workers_)
        if (t.joinable()) t.join();
    io_workers_.clear();
    if (!left.empty()) {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (const auto& d : left) {
            const auto it = stage_of_.find((int64_t) d.first * n_expert_ + d.second);
            if (it == stage_of_.end() || !stage_queued_[it->second]) continue;
            const size_t v = it->second;
            stage_queued_[v] = 0;
            stage_busy_[v] = 0;
            stage_key_[v] = -1;
            stage_of_.erase(it);
        }
    }
#if defined(__linux__)
    for (int f : io_fds_) ::close(f);
#endif
    io_fds_.clear();
    io_pf_ = false;
    io_auto_ = false;   // STRATA_IO_PF_THREADS=auto: the cap's hooks follow io_pf_
    io_quit_ = false;
}

namespace {
// set while the decode's dispatch queues its look-ahead guesses (the only guesses with a deadline: STRATA_IO_EDF); the prompt's
// look-ahead thread and the CPU look-ahead queue theirs untagged
thread_local bool t_decode_guess = false;
// the blobs the last prefetch() on this thread read from the files itself or handed to the I/O threads as demand reads (the timeline's
// "demand reads": the RAM tier's and the landed guesses' blobs are not reads)
thread_local int32_t t_pf_reads = 0;

// ---- the decode timeline (STRATA_TIMELINE_FILE + STRATA_TIMELINE_CTL; the server sets both for the Monitor).  HOST times only:
// each MoE layer's dispatch (the doorbell, the plan published, the demand reads, the CPU pool) and each file-tier read the I/O
// threads make are stamped into fixed rings.  The GPU's graph is not touched - its work shows as the time between the host's
// hand-offs.  On from the start (the server writes "1" to the CTL file; config "timeline": false keeps it off until switched on).
// Off: one relaxed load per layer and per read.  timeline_tick() reads the CTL file at most every 0.5 s, from the adaptive tier's
// round (between windows, not on the decode thread), and writes the windows finished since the last write as one chunk (v 2: times
// in us after g_tl_base, one clock for the whole run).  A chunk also holds the windows of the write before it, so a reader that
// polls once a second gets every window (it skips the ones it has).  Each ring entry carries a sequence number written last, so a
// chunk skips an entry a writer is still filling.
struct TlLayer { std::atomic<uint64_t> seq{0}; int64_t t[7]; int32_t layer, n_tok, misses, jobs; uint32_t win; uint8_t first; };
struct TlRead { std::atomic<uint64_t> seq{0}; int64_t t0, t1; int32_t layer, worker; uint32_t win; uint8_t demand; };
constexpr uint64_t kTlWindows = 64;               // a window is one decode step (about 30 ms): the rings hold about 2 s of them
constexpr uint64_t kTlLayers = 48 * kTlWindows;   // 48 layers a window
constexpr uint64_t kTlReads = 65536;
TlLayer g_tl_layers[kTlLayers];
TlRead g_tl_reads[kTlReads];
std::atomic<uint64_t> g_tl_layer_next{0}, g_tl_read_next{0};
std::atomic<bool> g_tl_on{false};
std::atomic<uint32_t> g_tl_win{0};
std::atomic<int32_t> g_tl_last_layer{-1};
std::atomic<int> g_tl_workers{0};
int64_t tl_ns(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
int64_t tl_ns() { return tl_ns(std::chrono::steady_clock::now()); }
const int64_t g_tl_base = tl_ns();                // the run's one clock: the chunks' times are us after it
// the decode thread, at the end of a layer's dispatch
void tl_layer(int32_t layer, int32_t n_tok, int32_t misses, int32_t jobs, const int64_t* t) {
    const int32_t last = g_tl_last_layer.exchange(layer, std::memory_order_relaxed);
    if (layer < last) g_tl_win.fetch_add(1, std::memory_order_relaxed);
    const uint64_t i = g_tl_layer_next.fetch_add(1, std::memory_order_relaxed);
    TlLayer& e = g_tl_layers[i % kTlLayers];
    e.seq.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (int j = 0; j < 7; ++j) e.t[j] = t[j];
    e.layer = layer;
    e.n_tok = n_tok;
    e.misses = misses;
    e.jobs = jobs;
    e.win = g_tl_win.load(std::memory_order_relaxed);
    e.first = last < 0 || layer < last;           // the window's first layer: the rings overwrite oldest first, so this marks a whole window
    e.seq.store(i + 1, std::memory_order_release);
}
// an I/O thread, after a file-tier read (a guess, or a demand read the decode handed it)
void tl_read(int32_t layer, bool demand, int64_t t0) {
    static thread_local int worker = -1;
    if (worker < 0) worker = g_tl_workers.fetch_add(1, std::memory_order_relaxed);
    const int64_t t1 = tl_ns();
    const uint64_t i = g_tl_read_next.fetch_add(1, std::memory_order_relaxed);
    TlRead& e = g_tl_reads[i % kTlReads];
    e.seq.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    e.t0 = t0;
    e.t1 = t1;
    e.layer = layer;
    e.worker = worker;
    e.win = g_tl_win.load(std::memory_order_relaxed);
    e.demand = demand ? 1 : 0;
    e.seq.store(i + 1, std::memory_order_release);
}
}  // namespace

bool timeline_on() { return g_tl_on.load(std::memory_order_relaxed); }

void timeline_tick() {
    static const char* ctl = std::getenv("STRATA_TIMELINE_CTL");
    static const char* out = std::getenv("STRATA_TIMELINE_FILE");
    if (ctl == nullptr || out == nullptr || ctl[0] == '\0' || out[0] == '\0') return;
    static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now() - std::chrono::hours(1);
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::milliseconds(500)) return;
    last = now;
    char c = '0';
    if (FILE* f = std::fopen(ctl, "rb")) {
        if (std::fread(&c, 1, 1, f) != 1) c = '0';
        std::fclose(f);
    }
    const bool want = c == '1';
    // the newest whole window of the last write and of the write before it (-1: none); the entries from this switch-on on
    static int64_t hi_prev = -1, hi_prev2 = -1;
    static uint64_t from_layer = 0, from_read = 0;
    if (want != g_tl_on.load(std::memory_order_relaxed)) {
        g_tl_on.store(want, std::memory_order_relaxed);
        hi_prev = hi_prev2 = -1;
        if (want) {
            from_layer = g_tl_layer_next.load(std::memory_order_acquire);
            from_read = g_tl_read_next.load(std::memory_order_acquire);
        } else {
            std::error_code ec;
            std::filesystem::remove(out, ec);
        }
        return;                              // just switched: nothing to write yet
    }
    if (!want) return;
    // the windows the rings hold whole: the newest one may still be filling and waits for the next write
    struct L { int64_t t[7]; int32_t layer, n_tok, misses, jobs; uint32_t win; };
    std::vector<L> ls;
    uint32_t w0 = UINT32_MAX, wmax = 0;
    const uint64_t ln = g_tl_layer_next.load(std::memory_order_acquire);
    for (uint64_t i = std::max(ln > kTlLayers ? ln - kTlLayers : 0, from_layer); i < ln; ++i) {
        const TlLayer& e = g_tl_layers[i % kTlLayers];
        if (e.seq.load(std::memory_order_acquire) != i + 1) continue;
        L x;
        for (int j = 0; j < 7; ++j) x.t[j] = e.t[j];
        x.layer = e.layer; x.n_tok = e.n_tok; x.misses = e.misses; x.jobs = e.jobs; x.win = e.win;
        const bool first = e.first != 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e.seq.load(std::memory_order_relaxed) != i + 1) continue;   // overwritten while copied
        ls.push_back(x);
        wmax = std::max(wmax, x.win);
        if (first) w0 = std::min(w0, x.win);
    }
    if (w0 >= wmax) return;                  // no window whole yet (w0 is UINT32_MAX when none holds its first layer)
    const int64_t hi = (int64_t) wmax - 1;
    if (hi <= hi_prev) return;               // nothing new since the last write: the file stays as it is
    const int64_t lost = hi_prev >= 0 && (int64_t) w0 > hi_prev + 1 ? (int64_t) w0 - hi_prev - 1 : 0;   // overwritten before a write
    const int64_t start = std::max<int64_t>(hi_prev2 + 1, (int64_t) w0);
    auto us = [&](int64_t t) { return (double) (t - g_tl_base) / 1000.0; };
    char buf[256];
    std::snprintf(buf, sizeof buf, "{\"v\":2,\"time\":%lld,\"base_ns\":%lld,\"now_us\":%.1f,\"first\":%lld,\"last\":%lld",
                  (long long) std::time(nullptr), (long long) g_tl_base, us(tl_ns()), (long long) start, (long long) hi);
    std::string js = buf;
    if (lost > 0) js += ",\"gap\":" + std::to_string((long long) lost);
    js += ",\"layers\":[";
    bool first = true;
    for (const L& x : ls) {
        if ((int64_t) x.win < start || (int64_t) x.win > hi) continue;
        std::snprintf(buf, sizeof buf, "%s[%u,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f]", first ? "" : ",", (unsigned) x.win,
                      x.layer, x.n_tok, x.misses, x.jobs, us(x.t[0]), us(x.t[1]), us(x.t[2]), us(x.t[3]), us(x.t[4]), us(x.t[5]), us(x.t[6]));
        js += buf;
        first = false;
    }
    js += "],\"reads\":[";
    first = true;
    const uint64_t rn = g_tl_read_next.load(std::memory_order_acquire);
    for (uint64_t i = std::max(rn > kTlReads ? rn - kTlReads : 0, from_read); i < rn; ++i) {
        const TlRead& e = g_tl_reads[i % kTlReads];
        if (e.seq.load(std::memory_order_acquire) != i + 1) continue;
        const int64_t t0 = e.t0, t1 = e.t1;
        const int32_t layer = e.layer, worker = e.worker;
        const uint32_t win = e.win;
        const uint8_t demand = e.demand;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e.seq.load(std::memory_order_relaxed) != i + 1 || (int64_t) win < start || (int64_t) win > hi) continue;
        std::snprintf(buf, sizeof buf, "%s[%d,%d,%d,%.1f,%.1f]", first ? "" : ",", worker, layer, (int) demand, us(t0), us(t1));
        js += buf;
        first = false;
    }
    js += "]}";
    const std::string tmp = std::string(out) + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << js;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, out, ec);
    hi_prev2 = hi_prev;
    hi_prev = hi;
}

void FileExpertSource::io_enqueue(int64_t layer, int64_t expert) {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (io_q_.size() >= 512) {   // the predictions run ahead of the reads: the oldest are the stalest
            io_q_.pop_front();
            io_pf_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        io_q_.push_back({(int32_t) layer, (int32_t) expert, t_decode_guess ? io_win_.load(std::memory_order_relaxed) : kNoWin,
                         io_cur_layer_.load(std::memory_order_relaxed)});
    }
    io_cv_.notify_one();
}

// STRATA_LA_TAIL_READ: the read-ahead queue's length now (the warm loop holds a rank >= lo guess back while it exceeds the worker count)
size_t FileExpertSource::io_queue_depth() {
    std::lock_guard<std::mutex> lk(io_mu_);
    return io_q_.size();
}

// STRATA_IO_DEMAND_FIRST (prefetch, below): a demand read the workers take before any guess.  A guess already queued for
// this blob is promoted (taken off the read-ahead queue), not read twice.  (19 Oct A/B: no gain - the decode waits the same
// read either way; kept opt-in.)
void FileExpertSource::io_enqueue_demand(int64_t layer, int64_t expert) {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        for (auto it = io_q_.begin(); it != io_q_.end(); ++it)
            if (it->first == (int32_t) layer && it->second == (int32_t) expert) { io_q_.erase(it); break; }
        io_dq_.emplace_back((int32_t) layer, (int32_t) expert);
    }
    io_cv_.notify_one();
}

// A read-ahead worker: takes a predicted (layer, expert), skips it when its pages are cached or it is already
// staged, and otherwise reads the whole blob into a staging buffer (copy_from_files preads what is not cached).
void FileExpertSource::io_worker() {
    for (;;) {
        int32_t layer = 0, expert = 0;   // (set by the pick below; initialised for -Wmaybe-uninitialized)
        bool demand = false;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            // a guess may start: one is queued and (STRATA_IO_PF_YIELD) the decode is not reading its own blobs right now
            auto guess_ok = [&] {
                if (io_q_.empty() || (io_yield_ && io_demand_active_.load(std::memory_order_relaxed) > 0)) return false;
                if (io_auto_ && io_guess_busy_ >= io_guess_cap_.load(std::memory_order_relaxed)) {   // STRATA_IO_PF_THREADS=auto: the cap holds it
                    io_guess_held_ = true;
                    return false;
                }
                return true;
            };
            bool picked = false;
            while (!picked) {
                io_cv_.wait(lk, [&] { return io_quit_ || !io_dq_.empty() || guess_ok(); });
                if (io_quit_) return;
                demand = !io_dq_.empty();     // STRATA_IO_DEMAND_FIRST: the decode's demand reads first, then the predictions
                if (demand) {
                    layer = io_dq_.front().first;
                    expert = io_dq_.front().second;
                    io_dq_.pop_front();
                    picked = true;
                } else if (io_edf_) {
                    // the decode's guess whose layer comes next; within that layer the freshest look-ahead's (dist 1 before dist 2),
                    // and within one look-ahead the first queued (it queues rank 0 before rank 1).  A decode guess for a layer already
                    // routed, or from an earlier window, can no longer arrive in time: dropped unread.  Untagged guesses (the prompt's) are never dropped and go after them, newest first as before.
                    const int32_t cur = io_cur_layer_.load(std::memory_order_relaxed);
                    const uint32_t win = io_win_.load(std::memory_order_relaxed);
                    const size_t before = io_q_.size();
                    io_q_.erase(std::remove_if(io_q_.begin(), io_q_.end(),
                                               [&](const IoReq& q) { return q.win != kNoWin && (q.win != win || q.first <= cur); }),
                                io_q_.end());
                    if (io_q_.size() != before) io_pf_stale_.fetch_add(before - io_q_.size(), std::memory_order_relaxed);
                    if (io_q_.empty()) continue;
                    size_t best = SIZE_MAX;
                    for (size_t i = 0; i < io_q_.size(); ++i) {
                        const IoReq& q = io_q_[i];
                        if (q.win == kNoWin) continue;
                        if (best == SIZE_MAX || q.first < io_q_[best].first || (q.first == io_q_[best].first && q.from > io_q_[best].from))
                            best = i;
                    }
                    if (best == SIZE_MAX) best = io_q_.size() - 1;   // only untagged guesses: the newest, as before
                    layer = io_q_[best].first;
                    expert = io_q_[best].second;
                    io_q_.erase(io_q_.begin() + (std::ptrdiff_t) best);
                    picked = true;
                } else {
                    layer = io_q_.back().first;   // the newest prediction first: it is the layer that comes next
                    expert = io_q_.back().second;
                    io_q_.pop_back();
                    picked = true;
                }
            }
            if (io_auto_ && !demand) ++io_guess_busy_;   // a guess in flight: given back by GuessSlot when its read ends
        }
        // STRATA_IO_PF_THREADS=auto: the guess's place is given back on every path out of this iteration
        struct GuessSlot {
            FileExpertSource* s;
            bool on;
            ~GuessSlot() {
                if (!on) return;
                {
                    std::lock_guard<std::mutex> lk(s->io_mu_);
                    --s->io_guess_busy_;
                }
                s->io_cv_.notify_all();
            }
        } guess_slot{this, io_auto_ && !demand};
        io_pf_jobs_.fetch_add(1, std::memory_order_relaxed);
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (demand && !io_fill_) {   // a demand read: the buffer prefetch() reserved for it (nothing when the decode read it first)
            size_t v = 0;
            uint8_t* dst = nullptr;
            {
                std::lock_guard<std::mutex> lk(stage_mu_);
                const auto it = stage_of_.find((int64_t) layer * n_expert_ + expert);
                if (it == stage_of_.end() || !stage_queued_[it->second]) continue;
                v = it->second;
                stage_queued_[v] = 0;
                dst = stage_buf_[v].get();
            }
            const int64_t tl0 = timeline_on() ? tl_ns() : 0;
            const bool ok = copy_from_files(layer, expert, dst);
            if (tl0 != 0) tl_read(layer, true, tl0);
            io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
            if (ok) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(stage_mu_);
                stage_busy_[v] = 0;
                if (!ok) {
                    stage_of_.erase(stage_key_[v]);
                    stage_key_[v] = -1;
                    stage_pf_[v] = 0;   // (the guess path below clears it too: a failed read is neither used nor unused)
                }
            }
            stage_cv_.notify_all();
            continue;
        }
        if (complement_ready_ && resident_blob(index) != nullptr) continue;
        if (!override_.empty() && override_[index] != nullptr) continue;
        // STRATA_LOOKAHEAD_PROMOTE (RAM overlay): a prediction the RAM tier could take is read into a promotion buffer, not a stage
        // buffer, and copied into a free place of the RAM tier here (the serve thread publishes it between windows; see publish_promotions)
        if (!demand && promote_wanted(layer, expert)) {
            promote_read(layer, expert);
            continue;
        }
        if (io_fill_) {   // read what is not cached into a scratch buffer: the pages stay in the page cache for the kernels
#if defined(__linux__)
            static thread_local std::vector<uint8_t> scratch;
            Span sp[3];
            const int ns = spans(layer, expert, sp);
            bool any = false;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || resident_sampled_n(sp[i].p, sp[i].n)) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = std::chrono::steady_clock::now();
                if (pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    any = true;
                }
            }
            if (any) io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
            else io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            if (any) la_sr_landed(layer, expert);   // STRATA_LA_STANDIN_READ: the pages are read into the page cache
#endif
            continue;
        }
        uint64_t total = 0;
        if (direct_.empty() && cached_bytes(layer, expert, total, false) >= total) {   // O_DIRECT: the page cache is not the source
            io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (stage_blob_ == 0) continue;
            const bool have = claim_stage((int64_t) layer * n_expert_ + expert, v, fill, /*ahead=*/true);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            stage_pf_[v] = 1;
            dst = stage_buf_[v].get();
        }
        const int64_t tl0 = timeline_on() ? tl_ns() : 0;
        const auto ra0 = std::chrono::steady_clock::now();
        const bool ok = copy_from_files(layer, expert, dst);
        if (tl0 != 0) tl_read(layer, false, tl0);
        if (ok) la_sr_landed(layer, expert);   // STRATA_LA_STANDIN_READ: the bytes are in RAM now
        if (ok) {   // STRATA_LA_CONFIDENT: what a read ahead costs (the wasted read's price)
            la_conf_ra_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ra0).count(),
                                     std::memory_order_relaxed);
            la_conf_ra_n_.fetch_add(1, std::memory_order_relaxed);
        }
        io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
        if (ok) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_busy_[v] = 0;
            if (!ok) {
                stage_of_.erase(stage_key_[v]);
                stage_key_[v] = -1;
                stage_pf_[v] = 0;
            }
        }
        stage_cv_.notify_all();
    }
}

// The decode's hand-out of a blob in the experts.bin file tier with io prefetch on: what a layer's prediction read
// ahead is staged; a blob whose pages are all cached is the mapping itself (no copy); the rest is read with one
// pread into a staging buffer, not faulted in by the kernels one small request at a time.
const uint8_t* FileExpertSource::io_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    if (io_fill_) {
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
        }
        return b;
    }
    bool have;
    {
        const auto tl = tnow();
        std::lock_guard<std::mutex> lk(stage_mu_);
        t_blob_lock_us_.fetch_add(us_since(tl), std::memory_order_relaxed);
        have = stage_of_.find(key) != stage_of_.end();
    }
    if (!have) {
        // prefetch() (every decode layer calls it first) staged what was not cached: what is not staged is cached
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            io_cached_.fetch_add(total, std::memory_order_relaxed);
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
            return b;
        }
    }
    return staged_blob(layer, expert);
}

bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (const char* v = std::getenv("STRATA_FILL_POOL")) fill_pool_on_ = std::atoi(v) != 0;
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = strata::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / (uint64_t) strata::kernels::cpu::BLOB) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * (uint64_t) strata::kernels::cpu::BLOB;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t bytes = (uint64_t) strata::kernels::cpu::BLOB;
        const uint64_t layer_bytes = (uint64_t) n_expert * bytes;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = bytes;
        }
    } else {
        if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
            layout.fmt.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const size_t i = (size_t) layer;
            const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
            if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
                bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            layer_offsets[i] = layout.offset[i];
            layer_blob_bytes[i] = bytes;
            at += layer_bytes;
        }
        if (at != want) {
            err = "FileExpertSource: the native expert layout has an inconsistent size";
            return false;
        }
    }
    const std::string path = pack_dir + "/experts.bin";
    if (layout.native && !gguf_.empty() && !std::filesystem::exists(path)) {
        // CS-T: no experts.bin - the model's GGUF shards, read in place
        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_gguf(err)) { close(); return false; }
        record_inputs(path, gguf_, layout, true);
        return true;
    }

#if defined(_WIN32)
    // UTF-8 -> UTF-16: the pack may live under a path with non-ASCII characters, and `CreateFileA` would
    // silently mangle it into a file-not-found.
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    // **`FILE_FLAG_RANDOM_ACCESS` WAS HERE AND IT COST 14x.**
    //
    // The design depends on the OS page cache holding the whole 34 GB expert set, because this machine has
    // 64 GB of DDR5 and `L9` measured the CPU path at 44.14 GB/s from DRAM.  `FILE_FLAG_RANDOM_ACCESS` tells
    // the cache manager the opposite: it disables read-ahead AND it lets the manager drop the pages again
    // quickly, on the assumption that a large randomly-accessed file will not be re-read.  Measured, on
    // `strata generate --max-new 24`: **1.93 GB/s** - disk speed, 344 ms/token, and it never warmed up over 25
    // tokens, because the pages were being evicted as fast as they were faulted in.
    //
    // The correct flag is NO flag.  The access pattern IS random (10 of 512 experts per layer, a different 10
    // each layer), but every byte read is read again on the next token, so retention is the whole game.
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "FileExpertSource: cannot open " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        err = "FileExpertSource: cannot size " + path;
        return false;
    }
    if ((uint64_t) sz.QuadPart != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) sz.QuadPart, (unsigned long long) want);
        CloseHandle(f);
        err = buf;
        return false;
    }
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) {
        CloseHandle(f);
        err = "FileExpertSource: CreateFileMapping failed on " + path;
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(m);
        CloseHandle(f);
        err = "FileExpertSource: MapViewOfFile failed on " + path;
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (st.st_size < 0 || (uint64_t) st.st_size != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) (st.st_size < 0 ? 0 : st.st_size),
                      (unsigned long long) want);
        ::close(fd);
        err = buf;
        return false;
    }
    void* view = mmap(nullptr, (size_t) want, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
    fd_ = fd;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);   // #286: open_direct opens it again with O_DIRECT
#endif
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    record_inputs(path, gguf_, layout, false);
    return true;
}

void FileExpertSource::close() {
    conv_fill_stop();   // STRATA_CONV_FILL: its thread reads into the RAM tier, so it stops before any of it is torn down
    stop_pagecache_warm();
    io_stop();
    for (size_t i = 0; i < complement_offsets_.size(); ++i) set_cheap(i, false);   // STRATA_ROUTE_RAM_FLOOR: no RAM tier after close
    stop_fill_pool();
    inputs_.clear();
    if (complement_arena_ != nullptr) {
        for (PinSeg& s : pin_segs_) pin_seg_unregister(s);   // STRATA_PIN_SEGS: unlocked before the arena is freed
        if (complement_pinned_ && !complement_registered_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_registered_) (void) cudaHostUnregister(complement_arena_);
            if (complement_locked_ > 0)
                strata::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            std::free(complement_arena_);
        }
    }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchange_storage_.clear();
    exchanges_ = 0;
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_bytes_ = 0;
    complement_offsets_.clear();
    complement_free_.clear();
    complement_parked_.clear();
    pin_segs_.clear();
    pin_segs_on_ = false;
    complement_pinned_ = false;
    complement_partial_ = false;
    complement_registered_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    if (!maps_.empty()) {
        for (Map& m : maps_) {
#if defined(_WIN32)
            if (m.base != nullptr && !m.closed) UnmapViewOfFile((LPCVOID) m.base);
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
#else
            if (m.base != nullptr && !m.closed) munmap((void*) m.base, (size_t) m.bytes);
            if (m.fd >= 0) ::close(m.fd);
#endif
        }
        maps_.clear();
        base_ = nullptr;   // one of the views above
        unmapped_ = false;
    }
    role_ptr_.clear();
    role_bytes_.clear();
    role_file_.clear();
    paths_.clear();
    for (void* h : direct_) close_direct(h);
    direct_.clear();
    for (void* h : pdirect_) close_direct(h);
    pdirect_.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        // the buffers' last copies end before they are freed (#1237)
        if (!stage_ev_.empty()) (void) cudaDeviceSynchronize();
        stage_free_events();
        stage_buf_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_queued_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
        stage_seq_ = 0;
        epoch_ = 0;
        last_layer_ = -1;
        stage_grew_ = false;
    }
    ram_reads_.store(0);
    warm_stamp_.reset();
    warm_hits_.store(0);
    warm_count_.store(0);
    file_read_bytes_.store(0);
    file_blob_bytes_.store(0);
    file_us_.store(0);
    io_cached_.store(0); io_uncached_.store(0); io_pread_bytes_.store(0); io_pread_us_.store(0); io_pread_n_.store(0);
    io_pf_jobs_.store(0); io_pf_blobs_.store(0); io_pf_skips_.store(0); io_pf_dropped_.store(0);
    io_pf_used_.store(0); io_pf_unused_.store(0); io_crit_us_.store(0); io_crit_n_.store(0);
    t_blob_us_.store(0); t_blob_lock_us_.store(0); t_blob_wait_us_.store(0); n_blob_.store(0);
    t_pf_probe_us_.store(0); t_pf_fill_us_.store(0); t_pf_thread_us_.store(0); n_pf_calls_.store(0);
#if defined(_WIN32)
    if (base_ != nullptr && !unmapped_) UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = false;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    mapping_ = nullptr;
    file_ = nullptr;
#else
    if (base_ != nullptr) munmap((void*) base_, (size_t) mapped_bytes_);
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}

// ================================ CS-T: THE GGUF SHARDS IN PLACE ================================
//
// A native pack without experts.bin: every file native_experts.txt names is mapped (MapViewOfFile / mmap, no
// flag - the same retention argument as experts.bin above), and an expert's blob [gate rows | up rows | down rows]
// is three slices of three tensors, possibly in two shards (UD-Q4_K_XL's layer 11).  Nothing is read at open; a
// blob is assembled when it is asked for (`blob`, into a small pool of buffers) or copied where it is needed
// (`copy_blob`: the RAM copy, the prompt path's pinned stager buffers).
bool FileExpertSource::open_gguf(std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!check_experts_gguf(gguf_, lay, err)) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf_.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf_.substr(0, cut + 1);
    std::map<std::string, size_t> index;
    role_ptr_.assign((size_t) (3 * n_layers_), nullptr);
    role_bytes_.assign((size_t) (3 * n_layers_), 0);
    role_file_.assign((size_t) (3 * n_layers_), 0);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf_;
            auto it = index.find(path);
            if (it == index.end()) {
                Map m;
#if defined(_WIN32)
                const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
                std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
                if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
                HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       FILE_ATTRIBUTE_NORMAL, nullptr);
                LARGE_INTEGER sz{};
                if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz)) {
                    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                HANDLE mh = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
                void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
                if (view == nullptr) {
                    if (mh != nullptr) CloseHandle(mh);
                    CloseHandle(f);
                    err = "FileExpertSource: cannot map " + path;
                    return false;
                }
                m.file = f;
                m.mapping = mh;
                m.bytes = (uint64_t) sz.QuadPart;
                m.base = (const uint8_t*) view;
#else
                const int fd = ::open(path.c_str(), O_RDONLY);
                struct stat st{};
                if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
                    if (fd >= 0) ::close(fd);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                void* view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: cannot map " + path; return false; }
                m.fd = fd;
                m.bytes = (uint64_t) st.st_size;
                m.base = (const uint8_t*) view;
#endif
                maps_.push_back(m);
                paths_.push_back(path);
                it = index.emplace(path, maps_.size() - 1).first;
            }
            const Map& m = maps_[it->second];
            role_file_[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i], bytes = per[r] * (uint64_t) n_expert_;
            if (at > m.bytes || bytes > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr_[i] = m.base + (size_t) at;
            role_bytes_[i] = per[r];
        }
    }
    base_ = maps_.front().base;       // "opened"; mapped_blob answers nullptr in this mode
    warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if (!direct_.empty()) {   // #286: from the drive; a failed read falls back to the mapping below
        const Fill f{0, layer, expert, dst};
        if (read_direct(&f, 1)) return true;
        direct_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    }
#if defined(__linux__)
    if (io_pf_ || io_stats_) {   // count what the page cache holds; with io prefetch, read what it does not with pread
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            const uint64_t res = resident_in(sp[i].p, sp[i].n);
            io_cached_.fetch_add(res, std::memory_order_relaxed);
            io_uncached_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            if (io_pf_ && res < sp[i].n && sp[i].fd >= 0) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = pread_full(sp[i].fd, dst + sp[i].at, sp[i].n, sp[i].off);
                io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                       std::memory_order_relaxed);
                io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                if (ok) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    continue;
                }
            }
            std::memcpy(dst + sp[i].at, sp[i].p, (size_t) sp[i].n);
        }
        if (ns > 0) return true;
    }
#endif
    if (!role_ptr_.empty()) {
        if (unmapped_) return false;   // drop_mapping closed the GGUF views: only the unbuffered reads remain
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            std::memcpy(dst + at, role_ptr_[i] + (size_t) ((uint64_t) expert * per), (size_t) per);
            at += per;
        }
        return true;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) layer_blob_bytes_[(size_t) layer]);
    return true;
}

// Pinned stage buffers (PR 1237): opt-in (STRATA_STAGE_PIN=1).  On by default they corrupted IQ3_S decode after a 4096-token
// prompt in the 0.1.41 release gate (48 tokens of id 0; off = identical to 0.1.40.4): with page-locked buffers the cache-fill
// copy is truly asynchronous, so a recycled stage buffer can be overwritten before its copy finishes.  Off until that is fixed.
#define STAGE_PIN_DEFAULT 0
constexpr uint64_t kStagePinFloor = 3ull << 30;   // RAM left available after a pinned stage buffer
void FileExpertSource::StageBufFree::operator()(uint8_t* p) const noexcept {
    if (pinned) (void) cudaFreeHost(p);
    else if (aligned) ::operator delete[](p, std::align_val_t(4096));
    else delete[] p;
}

namespace {
// STRATA_DIRECT_ZEROCOPY=1 (opt-in, Linux O_DIRECT): an expert whose file offset and size are multiples of the drive's O_DIRECT
// alignment is read straight into its (4 KiB-aligned) stage buffer, not into read_direct's bounce buffer and then copied
// (2.33 MB of memcpy per read on the decode's critical path, and RAM bandwidth for the read-ahead's).  The bytes are the same.
bool zero_copy_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_DIRECT_ZEROCOPY"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace

// A blob assembled from the three role slices.  The buffer of a (layer, expert) is reused for another only once
// its blob has not been asked for during `kStageAge` layers (begin_layer) or 256 assemblies, whichever comes
// first, and never while it is being filled: the pool computes a layer's misses before it starts the next, and a
// fill (the GPU cache at startup, an adaptive swap, a helper GPU) copies the blob right away.
//
// `claim_stage` finds or reserves the buffer of `key` (stage_mu_ held): true when the blob is already there (or
// being filled by another thread - the caller then waits), false when the caller must fill buffer `v`.
bool FileExpertSource::claim_stage(int64_t key, size_t& v, bool& fill, bool ahead) {
    constexpr uint64_t kStageSeq = 256;
    const uint64_t seq = ++stage_seq_;
    auto it = stage_of_.find(key);
    fill = false;
    if (it != stage_of_.end()) {
        v = it->second;
        stage_epoch_[v] = epoch_;
        stage_used_[v] = seq;
        if (!ahead && stage_pf_[v]) { stage_pf_[v] = 0; io_pf_used_.fetch_add(1, std::memory_order_relaxed); }   // a layer asked for what was read ahead
        return true;
    }
    v = stage_buf_.size();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < stage_buf_.size(); ++i)
        if (!stage_busy_[i] && (stage_epoch_[i] + kStageAge <= epoch_ || stage_used_[i] + kStageSeq <= seq) &&
            stage_used_[i] < oldest) {
            oldest = stage_used_[i];
            v = i;
        }
    if (v == stage_buf_.size()) {
        // Pinned, where the driver allows: a stage buffer is the source of the cache fill's cudaMemcpyAsync,
        // and a pageable source is staged through the driver's bounce buffer - an extra copy at a fraction of
        // the transfer rate, on the calling thread.  A failure falls back to pageable for this buffer.
        // STRATA_STAGE_PIN: 0 keeps them pageable (as before 0.1.41), 1 always tries to pin, unset (the default) pins while
        // the host has kStagePinFloor of RAM to spare beside this buffer (the pool grows to ~257 buffers, 0.4-0.6 GiB):
        // a low-RAM box keeps pageable ones instead of paying for the pinning (recommend, never force).
        static const int pin_mode = [] { const char* v = std::getenv("STRATA_STAGE_PIN"); return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0); }();
        bool want_pin = pin_mode != 0;
        if (pin_mode < 0) {
            uint64_t avail = 0;
            want_pin = STAGE_PIN_DEFAULT && available_memory_bytes(avail) && avail >= (uint64_t) stage_blob_ + kStagePinFloor;
        }
        void* p = nullptr;
        cudaError_t pin_err = cudaSuccess;
        if (want_pin) pin_err = cudaHostAlloc(&p, (size_t) stage_blob_, cudaHostAllocDefault);
        const bool pinned = want_pin && pin_err == cudaSuccess && p != nullptr;
        if (!pinned) (void) cudaGetLastError();   // the failed alloc's sticky error is ours, not the caller's
        const bool aligned = !pinned && zero_copy_on();   // STRATA_DIRECT_ZEROCOPY: O_DIRECT may read into it (as into any aligned destination)
        uint8_t* raw = pinned    ? (uint8_t*) p
                       : aligned ? (uint8_t*) ::operator new[]((size_t) stage_blob_, std::align_val_t(4096), std::nothrow)
                                 : new (std::nothrow) uint8_t[(size_t) stage_blob_];
        if (raw == nullptr) return false;
        stage_buf_.emplace_back(raw, StageBufFree{pinned, aligned});
        stage_idx_[raw] = stage_buf_.size() - 1;
        stage_ev_.push_back(nullptr);
        stage_ev_live_.push_back(0);
        if (pinned && !stage_pin_said_) {
            stage_pin_said_ = true;
            std::fprintf(stderr, "FileExpertSource: the stage buffers are pinned (cudaHostAlloc)\n");
        } else if (!pinned && want_pin && !stage_pin_failed_said_) {
            stage_pin_failed_said_ = true;
            std::fprintf(stderr, "FileExpertSource: cudaHostAlloc failed for a stage buffer (%s) - pageable it is\n",
                         cudaGetErrorString(pin_err));
        }
        stage_key_.push_back(-1);
        stage_epoch_.push_back(0);
        stage_used_.push_back(0);
        stage_busy_.push_back(0);
        stage_pf_.push_back(0);
        stage_queued_.push_back(0);
        if (stage_buf_.size() == 512 && !stage_grew_) {
            stage_grew_ = true;
            std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                         stage_buf_.size(), (double) stage_buf_.size() * (double) stage_blob_ / 1073741824.0);
        }
    } else {
        stage_of_.erase(stage_key_[v]);
        if (stage_pf_[v]) { stage_pf_[v] = 0; io_pf_unused_.fetch_add(1, std::memory_order_relaxed); }   // read ahead, never asked for
        // #1237: a page-locked buffer is read by the DMA after the copy call returned: it is refilled only once the
        // last copy queued out of it (note_async_read) has finished.  Rare: the pool is sized so that a buffer asked
        // for has long been consumed; a wait here means the stream is more than a pool behind.
        if (v < stage_ev_live_.size() && stage_ev_live_[v]) {
            stage_ev_live_[v] = 0;
            if (stage_ev_[v] != nullptr) {
                if (cudaEventQuery((cudaEvent_t) stage_ev_[v]) == cudaErrorNotReady) {
                    stage_fence_waits_.fetch_add(1, std::memory_order_relaxed);
                    (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[v]);
                }
                (void) cudaGetLastError();
            }
        }
    }
    stage_key_[v] = key;
    stage_epoch_[v] = epoch_;
    stage_used_[v] = seq;
    stage_busy_[v] = 1;
    stage_of_[key] = v;
    fill = true;
    return false;
}

// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
bool FileExpertSource::fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = copy_from_files(layer, expert, dst);
    publish_stage(v, layer, ok, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

void FileExpertSource::publish_stage(size_t v, int64_t layer, bool ok, double us) {
    file_us_.fetch_add((uint64_t) us, std::memory_order_relaxed);
    if (ok) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        file_blob_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        if (io_auto_) auto_read(us, layer_blob_bytes_[(size_t) layer]);   // STRATA_IO_PF_THREADS=auto: the decode's file reads set the guess cap
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_busy_[v] = 0;
        if (!ok) {
            stage_of_.erase(stage_key_[v]);
            stage_key_[v] = -1;
        }
    }
    stage_cv_.notify_all();
}

// STRATA_IO_PF_THREADS=auto: one of the decode's own file reads (publish_stage: fill_stage's reads on the decode thread or its fill
// helpers).  Every 64 reads the window's mean us per MB moves the guess cap.  The sums are atomics, so a read takes no lock; the
// 64th read takes io_mu_ for the look.  A read whose sums land between the look's reset and its count joins the next look.
void FileExpertSource::auto_read(double us, uint64_t bytes) {
    auto_us_.fetch_add((uint64_t) us, std::memory_order_relaxed);
    auto_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    if (auto_n_.fetch_add(1, std::memory_order_relaxed) + 1 < 64) return;
    std::lock_guard<std::mutex> lk(io_mu_);
    if (auto_n_.load(std::memory_order_relaxed) < 64) return;   // another thread took this window's look
    const uint64_t sum_us = auto_us_.exchange(0, std::memory_order_relaxed);
    const uint64_t sum_b = auto_bytes_.exchange(0, std::memory_order_relaxed);
    auto_n_.store(0, std::memory_order_relaxed);
    const bool held = io_guess_held_;
    io_guess_held_ = false;
    if (sum_b == 0) return;
    const double mean = (double) sum_us / ((double) sum_b / 1048576.0);   // us per MB
    // the floor follows the windows' lower edge: a faster window pulls it a tenth of the way down (6 Nov review: as the minimum seen,
    // one window of page-cache hits would set it far below any drive read, and every later window would push the cap to 1)
    if (auto_floor_ <= 0.0) auto_floor_ = mean;
    else if (mean < auto_floor_) auto_floor_ += 0.1 * (mean - auto_floor_);
    const int was = io_guess_cap_.load(std::memory_order_relaxed);
    int cap = was;
    if (mean > 1.5 * auto_floor_) cap = std::max(1, cap - 1);                 // the decode's reads wait on the drive: one guess less
    else if (mean < 1.2 * auto_floor_ && held) cap = std::min(8, cap + 1);   // they hardly do, and a guess waited: one more
    auto_floor_ *= 1.01;                                                      // re-learns: a floor no read has reached again rises
    if (cap != was) {
        io_guess_cap_.store(cap, std::memory_order_relaxed);
        io_guess_moves_.fetch_add(1, std::memory_order_relaxed);
        ++auto_moves_said_;
        if (cap < io_guess_cap_min_.load(std::memory_order_relaxed)) io_guess_cap_min_.store(cap, std::memory_order_relaxed);
        if (cap > io_guess_cap_max_.load(std::memory_order_relaxed)) io_guess_cap_max_.store(cap, std::memory_order_relaxed);
        if (cap > was) io_cv_.notify_all();   // room for the guesses that waited
    }
    // one line at most every 30 s while the cap moves
    const auto now = std::chrono::steady_clock::now();
    if (auto_moves_said_ > 0 && (auto_said_ == std::chrono::steady_clock::time_point{} || now - auto_said_ >= std::chrono::seconds(30))) {
        std::fprintf(stderr, "FileExpertSource: guess reads cap %d (%llu moves; demand reads %.0f us/MB, floor %.0f)\n", cap,
                     (unsigned long long) auto_moves_said_, mean, auto_floor_);
        auto_moves_said_ = 0;
        auto_said_ = now;
    }
}

void FileExpertSource::note_async_read(const uint8_t* blob, void* stream) {
    if (blob == nullptr) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    const auto it = stage_idx_.find(blob);
    if (it == stage_idx_.end()) return;                 // not a stage buffer: the mapping or the resident arena
    const size_t v = it->second;
    if (!stage_buf_[v].get_deleter().pinned) return;    // pageable: the driver copied it before the call returned
    if (stage_ev_[v] == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize((cudaStream_t) stream);   // no event: wait for the copy itself
            return;
        }
        stage_ev_[v] = ev;
    }
    if (cudaEventRecord((cudaEvent_t) stage_ev_[v], (cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize((cudaStream_t) stream);
        return;
    }
    stage_ev_live_[v] = 1;
}

void FileExpertSource::stage_free_events() {
    for (void*& e : stage_ev_)
        if (e != nullptr) { (void) cudaEventDestroy((cudaEvent_t) e); e = nullptr; }
    stage_ev_.clear();
    stage_ev_live_.clear();
    stage_idx_.clear();
}

const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto crit = [&] {
        if (!io_pf_) return;
        const uint64_t us = (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        io_crit_us_.fetch_add(us, std::memory_order_relaxed);
        la_conf_crit_us_.fetch_add(us, std::memory_order_relaxed);
        la_conf_dem_n_.fetch_add(1, std::memory_order_relaxed);   // the demand blob this wait was for
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    };
    {
        const auto tl = tnow();
        std::unique_lock<std::mutex> lk(stage_mu_);
        t_blob_lock_us_.fetch_add(us_since(tl), std::memory_order_relaxed);
        const bool have = claim_stage(key, v, fill);
        if (!have && !fill) return nullptr;
        dst = stage_buf_[v].get();
        if (have && stage_queued_[v]) {   // reserved for a demand read no worker has started yet: this thread reads it
            stage_queued_[v] = 0;
            lk.unlock();
            const bool ok = fill_stage(v, layer, expert, dst);
            crit();
            return ok ? dst : nullptr;
        }
        if (have) {
            // another thread (a prefetch, the adaptive tier) is filling it: wait for that
            const auto tw = tnow();
            stage_cv_.wait(lk, [&] { return !stage_busy_[v] || stage_key_[v] != key; });
            t_blob_wait_us_.fetch_add(us_since(tw), std::memory_order_relaxed);
            if (stage_key_[v] != key) {   // its fill failed: read it on this thread, once (a failed guess is no reason to fail a window)
                bool again = false;
                if (!claim_stage(key, v, again) && again) {
                    dst = stage_buf_[v].get();
                    lk.unlock();
                    const bool ok = fill_stage(v, layer, expert, dst);
                    crit();
                    return ok ? dst : nullptr;
                }
                return nullptr;
            }
            lk.unlock();
            crit();
            return dst;
        }
    }
    const bool ok = fill_stage(v, layer, expert, dst);
    crit();
    return ok ? dst : nullptr;
}

void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    if (all_in_ram_) return;   // every expert is in VRAM or RAM: nothing to read from the files
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // hand the layer's uncached blobs to the workers and go on: the kernels
        for (int64_t i = 0; i < n; ++i) {          // that reach one before it lands wait on its pages, the rest compute
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            if (cached_bytes(layer, e, total, false) >= total) continue;
            io_pf_demand_.fetch_add(1, std::memory_order_relaxed);
            if (io_demand_first_) io_enqueue_demand(layer, e);   // STRATA_IO_DEMAND_FIRST: the layer's own misses, ahead of the guesses (not purged as stale)
            else io_enqueue(layer, e);
        }
        return;
    }
    n_pf_calls_.fetch_add(1, std::memory_order_relaxed);
    std::vector<Fill> todo;
    // experts.bin with io prefetch: a blob whose pages are cached is handed out as the mapping (io_blob); only the
    // uncached ones are read here, together, on the fetch threads
    const bool only_uncached = io_pf_ && role_ptr_.empty() && (direct_.empty() || io_overlay_active());
    // STRATA_IO_DEMAND_FIRST: the uncached ones are reserved here and queued as demand reads for the workers (the decode
    // waits on them in staged_blob); nothing is read on this thread
    const bool demand = only_uncached && io_demand_first_;
    std::vector<int64_t> reserved;
    std::vector<char> cold;
    if (only_uncached) {
        const auto tp = tnow();
        cold.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            uint64_t total = 0;
            // O_DIRECT (the RAM overlay): every uncached-by-plan blob is cold - the page cache is not the source
            cold[(size_t) i] = !direct_.empty() || cached_bytes(layer, e, total, false) < total ? 1 : 0;
        }
        t_pf_probe_us_.fetch_add(us_since(tp), std::memory_order_relaxed);
    }
    // STRATA_IO_ARRIVAL: which of these blobs a guess still has queued (read before stage_mu_ is taken: the two locks never nest)
    std::vector<char> queued_guess;
    if (io_arrival_ && io_pf_) {
        queued_guess.assign((size_t) n, 0);
        std::lock_guard<std::mutex> lk(io_mu_);
        for (const IoReq& q : io_q_)
            if (q.first == (int32_t) layer)
                for (int64_t i = 0; i < n; ++i)
                    if (experts[i] == (int64_t) q.second) queued_guess[(size_t) i] = 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr)
                continue;                                     // in the RAM copy
            if (!override_.empty() && override_[index] != nullptr) continue;
            if (only_uncached && !cold[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) continue;
            if (!queued_guess.empty()) {   // what the read-ahead had done for this blob, before this claim changes it
                const auto it = stage_of_.find(layer * n_expert_ + e);
                int c;
                if (it != stage_of_.end())   // (a busy buffer that is no guess is a demand read of this blob already started)
                    c = stage_pf_[it->second] ? (stage_busy_[it->second] ? kArrInFlight : kArrLanded) : kArrStagedDemand;
                else if (queued_guess[(size_t) i])
                    c = kArrQueued;
                else {
                    const uint32_t s = warm_stamp_ ? warm_stamp_[index].load(std::memory_order_relaxed) : 0;
                    c = s != 0 && (uint64_t) s + 3 >= epoch_ + 1 ? kArrLost : kArrUnpredicted;
                }
                io_arr_[layer < 2 ? 0 : 1][c].fetch_add(1, std::memory_order_relaxed);
            }
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(layer * n_expert_ + e, v, fill) && fill) {
                if (demand) {
                    stage_queued_[v] = 1;                     // reserved; a worker reads it (or the decode, if it asks first)
                    reserved.push_back(e);
                    io_pf_demand_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    todo.push_back({v, layer, e, stage_buf_[v].get()});
                }
                if (warm_stamp_) {
                    const uint32_t s = warm_stamp_[index].load(std::memory_order_relaxed);
                    if (s != 0 && (uint64_t) s + 3 >= epoch_ + 1) warm_hits_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    for (const int64_t e : reserved) io_enqueue_demand(layer, e);
    t_pf_reads = (int32_t) (todo.size() + reserved.size());
    const auto tf = tnow();
    {
        // STRATA_IO_PF_YIELD: no guess starts while these are read (released however fill_many ends)
        struct DemandActive {
            FileExpertSource* s;
            bool on;
            ~DemandActive() {
                if (!on) return;
                s->io_demand_active_.fetch_sub(1, std::memory_order_relaxed);
                { std::lock_guard<std::mutex> lk(s->io_mu_); }   // a worker between its check and its wait sees the new count
                s->io_cv_.notify_all();
            }
        } active{this, io_yield_ && io_pf_ && !todo.empty()};
        if (active.on) io_demand_active_.fetch_add(1, std::memory_order_relaxed);
        fill_many(todo);
    }
    t_pf_fill_us_.fetch_add(us_since(tf), std::memory_order_relaxed);
    if (io_pf_ && !todo.empty()) {
        const uint64_t us = (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        io_crit_us_.fetch_add(us, std::memory_order_relaxed);
        la_conf_crit_us_.fetch_add(us, std::memory_order_relaxed);
        la_conf_dem_n_.fetch_add(todo.size(), std::memory_order_relaxed);   // the demand blobs this wait read
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
}

void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (direct_.empty() || pairs == nullptr || n <= 0) return;   // unbuffered only: the mapped fill stays as it was
    std::vector<Fill> todo;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
            const int64_t l = pairs[i].first, e = pairs[i].second;
            if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(l * n_expert_ + e, v, fill) && fill) todo.push_back({v, l, e, stage_buf_[v].get()});
        }
    }
    fill_many(todo);
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || unmapped_ || !direct_.empty() || !strata::platform::read_ahead_enabled()) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(l, e)) strata::platform::advise_willneed(b, layer_blob_bytes_[(size_t) l]);
            continue;
        }
        for (int r = 0; r < 3; ++r) {
            const size_t k = (size_t) (3 * l + r);
            strata::platform::advise_willneed(role_ptr_[k] + (size_t) ((uint64_t) e * role_bytes_[k]), role_bytes_[k]);
        }
    }
    return true;
}

void FileExpertSource::fill_many(const std::vector<Fill>& todo) {
    if (todo.empty()) return;
    if (!direct_.empty()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        };
        const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
        run_fill(nt, work);
        return;
    }
#if defined(_WIN32)
    // One PrefetchVirtualMemory call for every slice about to be copied: the memory manager reads them in large
    // requests, all queued at once, where the copies' page faults would read a few clusters each.  The copies below
    // then find the pages resident (or in flight).  STRATA_FETCH_PVM=0 is the A/B arm.
    {
        using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
        static const Pvm pvm = [] {
            const char* v = std::getenv("STRATA_FETCH_PVM");
            if (v != nullptr && std::atoi(v) == 0) return (Pvm) nullptr;
            return (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
        }();
        if (pvm != nullptr) {
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(todo.size() * 3);
            for (const Fill& f : todo)
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * f.layer + r);
                    ranges.push_back({(PVOID) (role_ptr_[i] + (size_t) ((uint64_t) f.e * role_bytes_[i])),
                                      (SIZE_T) role_bytes_[i]});
                }
            (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
        }
    }
#endif
    // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) fetch_threads_);
    run_fill(nt, work);
}

// `work` on this thread and on nt - 1 helpers, and back only when all of them are done.  The default starts the helpers
// for this call and joins them (STRATA_FILL_POOL unset: as before this change).  STRATA_FILL_POOL=1: the helpers are the
// persistent fill_th_ (created by the first call), and this call is one job for them (see FillJob).
void FileExpertSource::run_fill(size_t nt, const std::function<void()>& work) {
    if (nt <= 1) {
        work();
        return;
    }
    if (!fill_pool_on_) {
        std::vector<std::thread> th;
        const auto tc = tnow();
        for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
        t_pf_thread_us_.fetch_add(us_since(tc), std::memory_order_relaxed);
        work();
        const auto tj = tnow();
        for (auto& t : th) t.join();
        t_pf_thread_us_.fetch_add(us_since(tj), std::memory_order_relaxed);
        return;
    }
    FillJob job;
    job.fn = &work;
    {
        std::lock_guard<std::mutex> lk(fill_mu_);
        if (fill_th_.empty()) {   // the persistent helpers: fetch_threads_ - 1 of them, made by the first pooled call
            const size_t n = (size_t) std::max(1, fetch_threads_ - 1);
            for (size_t i = 0; i < n; ++i) fill_th_.emplace_back([this] { fill_worker(); });
        }
        job.want = std::min(nt - 1, fill_th_.size());
        if (job.want > 0) fill_q_.push_back(&job);
    }
    fill_cv_.notify_all();
    work();
    const auto tj = tnow();
    {
        std::unique_lock<std::mutex> lk(fill_mu_);
        const auto it = std::find(fill_q_.begin(), fill_q_.end(), &job);
        if (it != fill_q_.end()) fill_q_.erase(it);   // slots no helper took: none will come now
        fill_done_cv_.wait(lk, [&] { return job.finished == job.started; });   // the helpers that took one are still in it
    }
    t_pf_thread_us_.fetch_add(us_since(tj), std::memory_order_relaxed);
}

// A persistent helper of run_fill: takes the front job's next slot, runs it, and counts it finished.
void FileExpertSource::fill_worker() {
    for (;;) {
        FillJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(fill_mu_);
            fill_cv_.wait(lk, [&] { return fill_quit_ || !fill_q_.empty(); });
            if (fill_quit_) return;
            job = fill_q_.front();
            if (++job->started >= job->want) fill_q_.pop_front();   // every slot taken: the next job is at the front
        }
        (*job->fn)();
        {
            std::lock_guard<std::mutex> lk(fill_mu_);
            ++job->finished;
        }
        fill_done_cv_.notify_all();
    }
}

// Joins the helpers (close): no run_fill is in flight by then.
void FileExpertSource::stop_fill_pool() {
    {
        std::lock_guard<std::mutex> lk(fill_mu_);
        fill_quit_ = true;
    }
    fill_cv_.notify_all();
    for (std::thread& t : fill_th_)
        if (t.joinable()) t.join();
    fill_th_.clear();
    std::lock_guard<std::mutex> lk(fill_mu_);
    fill_quit_ = false;
    fill_q_.clear();
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::open_direct(std::string& why) {
#if defined(_WIN32)
    for (const std::string& path : paths_) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            why += "; cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) +
                   "), read through the file cache";
            for (void* d : direct_) CloseHandle((HANDLE) d);
            direct_.clear();
            return false;
        }
        direct_.push_back(h);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#elif defined(__linux__)
    // O_DIRECT: the reads bypass the page cache, as FILE_FLAG_NO_BUFFERING does (4 KiB-aligned windows, read_direct)
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why += "; cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + "), read through the file cache";
            for (void* d : direct_) close_direct(d);
            direct_.clear();
            return false;
        }
        direct_.push_back((void*) (intptr_t) fd);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#else
    (void) why;
    return false;
#endif
}

bool FileExpertSource::open_prompt_direct(std::string& why) {
#if defined(__linux__)
    if (base_ == nullptr || paths_.empty()) { why = "no expert files open"; return false; }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    if (!pdirect_.empty()) return true;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why = "cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + ")";
            for (void* d : pdirect_) close_direct(d);
            pdirect_.clear();
            return false;
        }
        pdirect_.push_back((void*) (intptr_t) fd);
    }
    return true;
#else
    why = "Linux only (NTFS serves unbuffered reads of a mapped file one at a time)";
    return false;
#endif
}

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) {
        why = !direct_.empty() ? "already unbuffered" : "no expert files open";
        return !direct_.empty();
    }
    // #577: the file tier reads the experts outside the RAM copy, not every byte of the shards (dense weights, the
    // PLE table), and the copy holds at most every expert - the budget asked for can be more than that
    const uint64_t experts = expert_bytes();
    const uint64_t arena = std::min(ram_bytes, experts);
    if (!file_tier_unbuffered(paths_, arena, experts - arena, why)) return false;
    return open_direct(why);
#else
    (void) ram_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::recheck_unbuffered(std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        return !direct_.empty();
    }
    if (base_ == nullptr || paths_.empty()) {
        why = "no expert files open";
        return false;
    }
    // the RAM overlay (the complement holds the room, the I/O pipeline runs - not the fill variant): the experts outside the
    // copy are read O_DIRECT whatever the file cache could keep, so every expert lives in one tier (VRAM, RAM or the drive)
    if (io_overlay_active() && !io_fill_ && (!direct_.empty() || open_direct(why))) {
        why = "RAM tier overlay: the experts outside the RAM copy are read O_DIRECT (no page-cache copy)";
        return true;
    }
    // #577: the RAM copy is built (and already out of the available RAM), so what the file cache would have to keep
    // is exactly the experts outside it - the GPU cache's (refilled after a prompt borrowed their slots) and the
    // ones neither holds
    const uint64_t experts = expert_bytes();
    const uint64_t read = experts > complement_bytes_ ? experts - complement_bytes_ : 0;
    std::string w;
    const bool ub = file_tier_unbuffered(paths_, 0, read, w);
    char head[96];
    std::snprintf(head, sizeof head, "re-checked with the RAM copy built (%.2f GiB): ",
                  (double) complement_bytes_ / 1073741824.0);
    why = head + w;
    if (ub == !direct_.empty()) return ub;
    if (ub) return open_direct(why);
    // through the file cache after all: the mapped reads take over (staged() stays true for the GGUF in place)
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    return false;
#else
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::drop_mapping(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (!role_ptr_.empty() || !maps_.empty()) {
        // the GGUF in place: nothing in the engine reads the shards through these views any more (the token embedding is
        // copied into pinned host memory at load, the dense weights and the head into VRAM, the PLE table has its own
        // reader), so every shard goes: with one mapped, NTFS runs the unbuffered reads of that file one at a time
        if (unmapped_) { why = "already closed"; return true; }
        for (Map& m : maps_) {
            if (m.closed) continue;
            if (m.base != nullptr && !UnmapViewOfFile((LPCVOID) m.base)) { why = "UnmapViewOfFile failed"; return false; }
            m.closed = true;   // m.base stays: the read offsets are taken from it
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
        unmapped_ = true;
        char note[160];
        std::snprintf(note, sizeof note, "%zu GGUF shard%s unmapped; every expert outside RAM and VRAM is read unbuffered",
                      maps_.size(), maps_.size() == 1 ? "" : "s");
        why = note;
        return true;
    }
    if (base_ == nullptr || unmapped_) { why = base_ == nullptr ? "not open" : "already closed"; return unmapped_; }
    if (!UnmapViewOfFile((LPCVOID) base_)) { why = "UnmapViewOfFile failed"; return false; }
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;
    // the cached handle too: only the unbuffered handles (direct_) read the file from here on
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    why = "every expert outside RAM and VRAM is read unbuffered";
    return true;
#else
    // Linux's page cache has no such lock: only the tests close the GGUF views (STRATA_TEST_UNMAP_GGUF=1), to run the
    // unmapped path the Windows file tier takes
    const char* t = std::getenv("STRATA_TEST_UNMAP_GGUF");
    if (t == nullptr || t[0] == '\0' || std::atoi(t) == 0 || role_ptr_.empty()) { why = "not Windows"; return false; }
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    for (Map& m : maps_) {
        if (m.closed) continue;
        if (m.base != nullptr && munmap((void*) m.base, (size_t) m.bytes) != 0) { why = "munmap failed"; return false; }
        m.closed = true;
        if (m.fd >= 0) ::close(m.fd);
        m.fd = -1;
    }
    unmapped_ = true;
    why = std::to_string(maps_.size()) + " GGUF shard(s) unmapped (STRATA_TEST_UNMAP_GGUF); every expert outside RAM and VRAM is read unbuffered";
    return true;
#endif
}

bool FileExpertSource::begin_startup_unbuffered(std::string& why) {
#if defined(_WIN32)
    if (const char* v = std::getenv("STRATA_STARTUP_UNBUFFERED"); v != nullptr && v[0] != '\0' && std::atoi(v) == 0) {
        why = "STRATA_STARTUP_UNBUFFERED=0";
        return false;
    }
    if (base_ == nullptr || unmapped_ || startup_ub_ || !role_ptr_.empty() || !maps_.empty() || paths_.size() != 1 ||
        layer_blob_bytes_.empty()) {
        why = "experts.bin only";
        return false;
    }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* m = mapped_blob(0, 0);   // the first blob as the mapping reads it, for the check below
    if (m == nullptr) { why = "the first blob is not mapped"; return false; }
    const std::vector<uint8_t> ref(m, m + (size_t) layer_blob_bytes_[0]);
    // NTFS runs the unbuffered reads of a file one at a time while it is mapped or open buffered (drop_mapping), so
    // the view, the section and the handle all go.  The first unbuffered open with no buffered handle left purges the
    // file's cached pages: 1.2-2.5 s after a mapped start had left IQ2_XS's 33 GiB experts.bin on the standby list,
    // 3 ms after an unbuffered start.  A buffered handle held open instead keeps the cache and serializes the reads
    UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    std::string fail;
    if (open_direct(fail)) {
        // the first blob both ways: a drive that does not read it unbuffered keeps the mapped copy
        std::vector<uint8_t> probe(ref.size());
        const Fill f{0, 0, 0, probe.data()};
        if (read_direct(&f, 1) && std::memcmp(probe.data(), ref.data(), ref.size()) == 0) {
            startup_ub_ = true;
            startup_blob_bytes_ = file_blob_bytes_.load();
            startup_us_ = file_us_.load();
            char note[96];
            std::snprintf(note, sizeof note, "the view closed until the RAM copy is built; %.0f ms",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            why = note;
            return true;
        }
        fail = "an unbuffered read of the first blob failed or differed from the mapping";
        for (void* d : direct_) close_direct(d);
        direct_.clear();
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_blob_ = 0;
    }
    std::string again;
    why = map_view(again) ? fail : fail + "; " + again;
    return false;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::end_startup_unbuffered(std::string& why) {
    if (!startup_ub_) return true;
    startup_ub_ = false;
    // the view first: closing the unbuffered handles beside a buffered one purges nothing
    if (!map_view(why)) {
        why += ": the file tier reads it unbuffered";
        return false;   // as after drop_mapping: every read goes through read_direct
    }
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    {   // the mapped tier hands out the mapping: the startup's stage buffers go
        std::lock_guard<std::mutex> lk(stage_mu_);
        // and with them their events and the address index (note_async_read looks buffers up by address: a freed one's entry would
        // index a buffer that is gone, and a later buffer would take a stale event slot); a copy still reading one is waited for
        for (size_t v = 0; v < stage_ev_.size(); ++v)
            if (v < stage_ev_live_.size() && stage_ev_live_[v] && stage_ev_[v] != nullptr) (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[v]);
        stage_free_events();
        stage_buf_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_queued_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
    }
    file_blob_bytes_.store(startup_blob_bytes_);
    file_us_.store(startup_us_);
    return true;
}

bool FileExpertSource::map_view(std::string& why) {
#if defined(_WIN32)
    // open's mapping of experts.bin, again
    const std::string& path = paths_.front();
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    LARGE_INTEGER sz{};
    const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == mapped_bytes_;
    HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (view == nullptr) {
        why = f != INVALID_HANDLE_VALUE && !same
                  ? std::string("experts.bin changed size since it was opened")
                  : "experts.bin could not be mapped again (error " + std::to_string((unsigned long long) GetLastError()) + ")";
        if (m != nullptr) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    unmapped_ = false;
    return true;
#else
    why = "Windows only";
    return false;
#endif
}

// read_direct totals (Linux branch): bytes the batches asked for (the blobs' windows) and bytes the requests read
// (the 4 KiB rounding and any gap bytes merged in).  Relaxed atomics, one add per batch.
static std::atomic<uint64_t> g_direct_requested{0}, g_direct_read{0};
uint64_t FileExpertSource::direct_requested_bytes() { return g_direct_requested.load(std::memory_order_relaxed); }
uint64_t FileExpertSource::direct_read_bytes() { return g_direct_read.load(std::memory_order_relaxed); }
// STRATA_PROMPT_DIRECT_CACHED: the prompt's blobs copied through the mapping because their pages were cached (prompt_copies)
static std::atomic<uint64_t> g_prompt_cached{0};
uint64_t FileExpertSource::prompt_cached_bytes() { return g_prompt_cached.load(std::memory_order_relaxed); }

bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {
#if defined(_WIN32)
    // NTFS runs the unbuffered reads of a file one at a time while the file is mapped or cached anywhere (the engine
    // maps the GGUF shards for the token embedding and the PLE table): measured on a PCIe 5 drive, 512 KiB reads at
    // queue depth 48 make 10.4 GB/s on a file nobody maps and 3.4 GB/s on a mapped one, 8 MiB reads 8.6 GB/s.  So
    // windows less than kGap apart (the same role of nearby experts) are merged into requests of up to kMerge bytes.
    constexpr uint64_t kSector = 4096, kGap = 1ull << 20, kMerge = 32ull << 20;
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { HANDLE h; uint64_t a0, size, pos; };
    // this thread's aligned buffer and events, kept for its next batch
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        std::vector<HANDLE> ev;
        std::vector<OVERLAPPED> ov;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<DWORD> got;
        ~Scratch() {
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
            for (HANDLE e : ev) CloseHandle(e);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = layer_blob_bytes_[(size_t) f.layer];
            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        if (sc.buf != nullptr) VirtualFree(sc.buf, 0, MEM_RELEASE);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        sc.buf = (uint8_t*) VirtualAlloc(nullptr, sc.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    while (sc.ev.size() < sc.req.size()) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (e == nullptr) return false;
        sc.ev.push_back(e);
    }
    sc.ov.assign(sc.req.size(), OVERLAPPED{});
    // every request in flight before the first wait: the drive sees the whole batch as one queue
    size_t issued = 0;
    bool ok = true;
    for (size_t q = 0; q < sc.req.size(); ++q) {
        const Req& r = sc.req[q];
        OVERLAPPED& o = sc.ov[q];
        o.Offset = (DWORD) r.a0;
        o.OffsetHigh = (DWORD) (r.a0 >> 32);
        o.hEvent = sc.ev[q];
        if (!ReadFile(r.h, sc.buf + r.pos, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
            ok = false;
            break;
        }
        ++issued;
    }
    std::vector<DWORD>& got = sc.got;
    got.assign(sc.req.size(), 0);
    for (size_t q = 0; q < issued; ++q)
        if (!GetOverlappedResult(sc.req[q].h, &sc.ov[q], &got[q], TRUE)) ok = false;
    if (!ok || issued < sc.req.size()) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if ((uint64_t) got[x.req] < x.in_req + x.skip + x.n) return false;
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#elif defined(__linux__)
    // Linux: O_DIRECT descriptors (open_direct) and the kernel's asynchronous reads - every window of the batch is
    // queued with one io_submit before the first wait, so the drive sees the batch as one queue, as the overlapped
    // ReadFiles above do.  No NTFS here: windows are merged only where they touch (the 4 KiB rounding of adjacent
    // slices, consecutive experts of a role), never across a gap that would be read for nothing.  Each thread has its
    // own context and aligned buffer, kept for its next batch, so concurrent batches never see each other's events.
    constexpr uint64_t kSector = 4096, kMerge = 32ull << 20;
    constexpr long kDepth = 256;   // requests in flight per thread; a larger batch is read in waves of this many
    // STRATA_DIRECT_MERGE_GAP_KIB=N: two windows are merged into one request only when the gap between them is at
    // most N KiB (the gap bytes are read too); unset or 0: only touching or overlapping windows merge (as before).
    static const uint64_t kGapBytes = [] {
        const char* v = std::getenv("STRATA_DIRECT_MERGE_GAP_KIB");
        return (v != nullptr && v[0] != '\0' && std::atol(v) > 0) ? (uint64_t) std::atol(v) * 1024 : 0ull;
    }();
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; bool zc; };
    struct Req { int fd; uint64_t a0, size, pos; uint8_t* into; };   // into: the destination itself (zero-copy), else the scratch
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        aio_context_t ctx = 0;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<int64_t> got;
        std::vector<iocb> cb;
        std::vector<iocb*> cbp;
        std::vector<io_event> ev;
        ~Scratch() {
            std::free(buf);
            if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
        }
    };
    thread_local Scratch sc;
    if (sc.ctx == 0 && syscall(SYS_io_setup, kDepth, &sc.ctx) != 0) {
        sc.ctx = 0;
        return false;   // no AIO (a seccomp profile, aio-max-nr): the caller falls back to the mapped copy
    }
    const std::vector<void*>& fds = direct_.empty() ? pdirect_ : direct_;
    // STRATA_DIRECT_ZEROCOPY: the alignment O_DIRECT needs here, found once (statx where the kernel reports it, else 4 KiB, which
    // every drive accepts; STRATA_DIRECT_ALIGN=N overrides)
    uint64_t zc_align = 0;
    if (zero_copy_on() && !fds.empty()) {
        uint32_t a = direct_align_.load(std::memory_order_relaxed);
        if (a == UINT32_MAX) a = 0;   // switched off: the drive refused an in-place read (below)
        else if (a == 0) {
            a = 4096;
            if (const char* v = std::getenv("STRATA_DIRECT_ALIGN"); v != nullptr && std::atoi(v) >= 512 && (std::atoi(v) & (std::atoi(v) - 1)) == 0)
                a = (uint32_t) std::atoi(v);
#if defined(STATX_DIOALIGN)
            else {
                struct statx sx;
                if (statx((int) (intptr_t) fds[0], "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) &&
                    sx.stx_dio_offset_align != 0)
                    a = std::max<uint32_t>(sx.stx_dio_offset_align, sx.stx_dio_mem_align);
            }
#endif
            direct_align_.store(a, std::memory_order_relaxed);
        }
        zc_align = a;
    }
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = layer_blob_bytes_[(size_t) f.layer];
            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            // zero-copy: offset, size and destination all aligned - the read lands in place (4 KiB stage buffers satisfy any
            // alignment up to 4 KiB; a larger one is checked like the rest)
            if (zc_align != 0 && off % zc_align == 0 && per % zc_align == 0 && (uintptr_t) f.dst % zc_align == 0) {
                sc.win.push_back({0, off, per, 0, per, 0, f.dst, 0, 0, true});
                continue;
            }
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0, false});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0, false});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0, total_zc = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (x.zc) {   // its own request, straight into the destination; nothing merges with it
            sc.req.push_back({(int) (intptr_t) fds[(size_t) x.file], x.a0, x.size, 0, x.dst});
            total_zc += x.size;
            last_file = -1;
            x.req = sc.req.size() - 1;
            x.in_req = 0;
            continue;
        }
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGapBytes && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(int) (intptr_t) fds[(size_t) x.file], x.a0, x.size, total, nullptr});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    {
        uint64_t asked = 0;
        for (const Window& x : sc.win) asked += x.n;
        g_direct_requested.fetch_add(asked, std::memory_order_relaxed);
        g_direct_read.fetch_add(total + total_zc, std::memory_order_relaxed);
    }
    if (total > sc.cap) {
        std::free(sc.buf);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        void* p = nullptr;
        sc.buf = posix_memalign(&p, (size_t) kSector, sc.cap) == 0 ? (uint8_t*) p : nullptr;
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    sc.got.assign(sc.req.size(), -1);
    sc.cb.resize(std::min<size_t>(sc.req.size(), (size_t) kDepth));
    sc.cbp.resize(sc.cb.size());
    sc.ev.resize(sc.cb.size());
    bool ok = true;
    for (size_t w0 = 0; ok && w0 < sc.req.size(); w0 += (size_t) kDepth) {
        const size_t wn = std::min<size_t>((size_t) kDepth, sc.req.size() - w0);
        for (size_t j = 0; j < wn; ++j) {
            const Req& r = sc.req[w0 + j];
            iocb& c = sc.cb[j];
            std::memset(&c, 0, sizeof c);
            c.aio_lio_opcode = IOCB_CMD_PREAD;
            c.aio_fildes = (uint32_t) r.fd;
            c.aio_buf = (uint64_t) (uintptr_t) (r.into != nullptr ? r.into : sc.buf + r.pos);
            c.aio_nbytes = r.size;
            c.aio_offset = (int64_t) r.a0;
            c.aio_data = (uint64_t) (w0 + j);
            sc.cbp[j] = &c;
        }
        // every request of the wave queued; a refused submit ends the batch once what was queued has completed
        // (the kernel still writes into the buffer until then)
        size_t queued = 0;
        while (queued < wn) {
            const long r = syscall(SYS_io_submit, sc.ctx, (long) (wn - queued), sc.cbp.data() + queued);
            if (r > 0) { queued += (size_t) r; continue; }
            if (r < 0 && errno == EINTR) continue;
            ok = false;
            break;
        }
        for (size_t done = 0; done < queued;) {
            const long r = syscall(SYS_io_getevents, sc.ctx, 1L, (long) (queued - done), sc.ev.data(), nullptr);
            if (r < 0) {
                if (errno == EINTR) continue;
                // the context is in an unknown state: drop it (io_destroy waits for what is still in flight)
                (void) syscall(SYS_io_destroy, sc.ctx);
                sc.ctx = 0;
                return false;
            }
            for (long j = 0; j < r; ++j) {
                const io_event& e = sc.ev[(size_t) j];
                sc.got[(size_t) e.data] = e.res;
                if (e.res < 0) ok = false;
                // STRATA_DIRECT_ZEROCOPY: the drive refused an in-place read (an alignment it does not take, or memory it cannot
                // pin): off from now on, said once - else every batch would fail and fall back to the mapped copy
                if ((e.res == -EINVAL || e.res == -EFAULT) && sc.req[(size_t) e.data].into != nullptr &&
                    direct_align_.exchange(UINT32_MAX, std::memory_order_relaxed) != UINT32_MAX)
                    std::fprintf(stderr, "FileExpertSource: STRATA_DIRECT_ZEROCOPY off - the drive refused an in-place read (%s); "
                                         "reads go through the bounce buffer as before\n", std::strerror((int) -e.res));
            }
            done += (size_t) r;
        }
    }
    if (!ok) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        if (x.zc) continue;   // read in place
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#else
    (void) fills; (void) n;
    return false;
#endif
}

void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n, const int* pos) {
    (void) pos;   // nothing reads the guess positions since the read-ahead gate learner was removed (24 Nov 2026)
    if (all_in_ram_) return;   // every expert is in VRAM or RAM: nothing to warm from the files
    if ((role_ptr_.empty() && !io_pf_) || n <= 0 || layer < 0 || layer >= n_layers_) return;
    uint32_t stamp;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stamp = (uint32_t) epoch_ + 1;
    }
#if defined(_WIN32)
    using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const Pvm pvm = (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
#endif
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;                                                    // in the RAM copy
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        warm_count_.fetch_add(1, std::memory_order_relaxed);
        if (io_pf_ && (direct_.empty() || io_overlay_active())) {   // read it ahead on the I/O threads (pread, or O_DIRECT under the RAM overlay)
            if (io_ahead_) io_enqueue(layer, e);
            continue;
        }
        if (role_ptr_.empty() || unmapped_) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_bytes_[i]);
#if defined(_WIN32)
            ranges.push_back({(PVOID) p, (SIZE_T) role_bytes_[i]});
#else
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            (void) madvise((void*) a, (size_t) ((uintptr_t) p + role_bytes_[i] - a), MADV_WILLNEED);
#endif
        }
    }
#if defined(_WIN32)
    if (pvm != nullptr && !ranges.empty()) (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#endif
}

// STRATA_LA_CONFIDENT (la_conf_* in the header).  A cell (distance, rank) is read ahead while its measured use rate pays:
// p * D >= (1 - p) * W, with p the cell's use rate, W the measured price of a read ahead (wall time per read) and D the measured
// demand stall per demanded blob (the time a used read ahead saves).  No other threshold.  Until a cell has resolved a candidate,
// and until both prices are measured, the cell is read ahead as it was before the rule.
namespace {
// the memory of a cell's counts: halved once it has resolved this many candidates (the use rate follows the learner within about this many)
constexpr uint64_t kConfMemory = 4096;
}  // namespace

void FileExpertSource::la_conf_setup(int n_dists, int n_ranks) {
    const int cells = n_dists * n_ranks;
    // at most 64 cells: one bit each in the per-expert tag (la_conf_tag_)
    if (la_conf_cells_ > 0 || n_dists <= 0 || n_ranks <= 0 || cells > 64 || n_layers_ <= 0 || n_expert_ <= 0) return;
    la_conf_dists_ = n_dists;
    la_conf_ranks_ = n_ranks;
    la_conf_tag_.reset(new std::atomic<uint64_t>[(size_t) n_layers_ * (size_t) n_expert_]());
    la_conf_seen_.reset(new std::atomic<uint64_t>[(size_t) cells]());
    la_conf_used_.reset(new std::atomic<uint64_t>[(size_t) cells]());
    if (lookahead_promote_vram_on()) {
        la_claim_cell_.reset(new std::atomic<uint8_t>[(size_t) n_layers_ * (size_t) n_expert_]());
        la_vram_flag_.reset(new std::atomic<uint8_t>[(size_t) n_layers_ * (size_t) n_expert_]());
    }
    la_conf_cells_ = cells;   // last: la_conf_ready() turns true with the arrays in place
}

bool lookahead_promote_vram_on() {
    // default on since 13 Dec (=0 off): Qwen4 on a 16 GB / 8 GB PC decoded faster with it (2^40 35-40 -> 47-50 tok/s, cache
    // hits ~88% -> ~94%, answers exact); Qwen3.8 on a 12 GB card the same speed and answers (few promotions, nearly all hit).
    // It acts only when an expert sits in RAM and a swap round has a slot, so a model that fits the card pays nothing.
    static const bool on = [] { const char* v = std::getenv("STRATA_LOOKAHEAD_PROMOTE_VRAM"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

// STRATA_LOOKAHEAD_PROMOTE_VRAM: a guess's cell is kept per (layer, expert) (the last guess wins; the cell is the one the rule measures)
void FileExpertSource::la_claim_note(int64_t layer, int64_t expert, int cell) {
    if (!la_claim_cell_ || !la_conf_ready() || cell < 0 || cell >= la_conf_cells_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    la_claim_cell_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].store((uint8_t) (cell + 1), std::memory_order_relaxed);
}

// The claim of one candidate (see the header).  Racy reads of the counters (heuristic, as the rest of the rule).
float FileExpertSource::la_vram_claim(int64_t layer, int64_t expert, double copy_us, double cpu_us, float decay, int standin_floor, VramClaim* why) const {
    if (why != nullptr) *why = VramClaim::none;
    if (!la_claim_cell_ || !la_conf_ready() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return 0.0f;
    const int cell = (int) la_claim_cell_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].load(std::memory_order_relaxed) - 1;
    if (cell < 0 || cell >= la_conf_cells_) return 0.0f;
    // the cell is (distance index, rank): a rank at or past the stand-in floor is served by a stand-in, so the expert is never routed to from VRAM
    if (standin_floor >= 0 && cell % la_conf_ranks_ >= standin_floor) { if (why != nullptr) *why = VramClaim::standin_rank; return 0.0f; }
    if (!in_ram_tier(layer, expert)) { if (why != nullptr) *why = VramClaim::not_in_ram; return 0.0f; }
    const uint64_t s = la_conf_seen_[(size_t) cell].load(std::memory_order_relaxed);
    if (s == 0 || !(copy_us > 0.0)) { if (why != nullptr) *why = VramClaim::unmeasured; return 0.0f; }
    // a used one saves its decode cost: the host compute of a RAM-tier expert when measured (the expert is in RAM, so no read stalls it), else the demand stall per blob
    double D = cpu_us;
    if (!(D > 0.0)) {
        const uint64_t ran = la_conf_ra_n_.load(std::memory_order_relaxed), dn = la_conf_dem_n_.load(std::memory_order_relaxed);
        if (ran == 0 || dn == 0) { if (why != nullptr) *why = VramClaim::unmeasured; return 0.0f; }
        D = (double) la_conf_crit_us_.load(std::memory_order_relaxed) / (double) dn;   // the demand stall per blob (us)
    }
    const double p = (double) la_conf_used_[(size_t) cell].load(std::memory_order_relaxed) / (double) s;   // the cell's use rate
    if (!(p * D >= (1.0 - p) * copy_us)) { if (why != nullptr) *why = VramClaim::not_paid; return 0.0f; }
    if (why != nullptr) *why = VramClaim::claimed;
    const double keep = 1.0 - (double) decay;   // the usage of an expert used with probability p, at the round's decay: p / (1 - decay)
    return keep > 0.0 ? (float) (p / keep) : 0.0f;
}

void FileExpertSource::la_claim_clear() {
    if (!la_claim_cell_) return;
    const size_t n = (size_t) n_layers_ * (size_t) n_expert_;
    for (size_t i = 0; i < n; ++i) la_claim_cell_[i].store(0, std::memory_order_relaxed);
}

// STRATA_LOOKAHEAD_PROMOTE_VRAM: the promotion's window (see the header).  The flag is per (layer, expert): one window per placement, so the first
// VRAM hit in it counts once, and an eviction counts only a window that had no hit.
void FileExpertSource::la_vram_hit_(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    if (la_vram_flag_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].exchange(0, std::memory_order_relaxed) != 0)
        la_vram_hits_.fetch_add(1, std::memory_order_relaxed);
}

void FileExpertSource::la_vram_mark(int64_t layer, int64_t expert) {
    if (!la_vram_flag_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    la_vram_flag_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].store(1, std::memory_order_relaxed);
}

void FileExpertSource::la_vram_evicted(int64_t layer, int64_t expert) {
    if (!la_vram_flag_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    if (la_vram_flag_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].exchange(0, std::memory_order_relaxed) != 0)
        la_vram_unused_.fetch_add(1, std::memory_order_relaxed);
}

void FileExpertSource::la_vram_close() {
    if (!la_vram_flag_) return;
    const size_t n = (size_t) n_layers_ * (size_t) n_expert_;
    for (size_t i = 0; i < n; ++i) la_vram_flag_[i].store(0, std::memory_order_relaxed);
}

void FileExpertSource::la_conf_note(int64_t layer, int64_t expert, int cell) {
    if (!la_conf_ready() || cell < 0 || cell >= la_conf_cells_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    la_conf_tag_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].fetch_or(uint64_t(1) << cell, std::memory_order_relaxed);
}

void FileExpertSource::la_conf_resolve(int64_t layer, const int32_t* ids, int64_t n) {
    if (!la_conf_ready() || layer < 0 || layer >= n_layers_) return;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool any = false;
    for (int64_t e = 0; e < n_expert_ && !any; ++e) any = la_conf_tag_[base + (size_t) e].load(std::memory_order_relaxed) != 0;
    if (!any) return;
    static thread_local std::vector<uint8_t> routed;
    routed.assign((size_t) n_expert_, 0);
    for (int64_t i = 0; ids != nullptr && i < n; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert_) routed[(size_t) ids[i]] = 1;
    for (int64_t e = 0; e < n_expert_; ++e) {
        const uint64_t m = la_conf_tag_[base + (size_t) e].exchange(0, std::memory_order_relaxed);
        if (m == 0) continue;
        for (int c = 0; c < la_conf_cells_; ++c) {
            if (((m >> c) & 1) == 0) continue;
            const uint64_t s = la_conf_seen_[(size_t) c].fetch_add(1, std::memory_order_relaxed) + 1;
            if (routed[(size_t) e]) la_conf_used_[(size_t) c].fetch_add(1, std::memory_order_relaxed);
            if (s >= kConfMemory) {
                la_conf_seen_[(size_t) c].store(s / 2, std::memory_order_relaxed);
                la_conf_used_[(size_t) c].store(la_conf_used_[(size_t) c].load(std::memory_order_relaxed) / 2, std::memory_order_relaxed);
            }
        }
    }
}

bool FileExpertSource::la_conf_open(int cell) {
    if (!la_conf_ready() || cell < 0 || cell >= la_conf_cells_) return true;
    const uint64_t s = la_conf_seen_[(size_t) cell].load(std::memory_order_relaxed);
    const uint64_t ran = la_conf_ra_n_.load(std::memory_order_relaxed), dn = la_conf_dem_n_.load(std::memory_order_relaxed);
    if (s == 0 || ran == 0 || dn == 0) return true;   // not measured yet: as before the rule
    const double u = (double) la_conf_used_[(size_t) cell].load(std::memory_order_relaxed), w = (double) s - u;
    const double W = (double) la_conf_ra_us_.load(std::memory_order_relaxed) / (double) ran;   // a wasted read ahead (us)
    const double D = (double) la_conf_crit_us_.load(std::memory_order_relaxed) / (double) dn;  // a used one: the demand stall it saves (us)
    const bool open = u * D >= w * W;
    if (!open) la_conf_gated_.fetch_add(1, std::memory_order_relaxed);
    return open;
}

// STRATA_LA_NEED: la_conf_open's answer, the same arithmetic, without the gated counter (the window's decision asks before the reads do)
bool FileExpertSource::la_conf_would_open(int cell) {
    if (!la_conf_ready() || cell < 0 || cell >= la_conf_cells_) return true;
    const uint64_t s = la_conf_seen_[(size_t) cell].load(std::memory_order_relaxed);
    const uint64_t ran = la_conf_ra_n_.load(std::memory_order_relaxed), dn = la_conf_dem_n_.load(std::memory_order_relaxed);
    if (s == 0 || ran == 0 || dn == 0) return true;
    const double u = (double) la_conf_used_[(size_t) cell].load(std::memory_order_relaxed), w = (double) s - u;
    const double W = (double) la_conf_ra_us_.load(std::memory_order_relaxed) / (double) ran;
    const double D = (double) la_conf_crit_us_.load(std::memory_order_relaxed) / (double) dn;
    return u * D >= w * W;
}

std::string FileExpertSource::la_conf_state() const {
    if (!la_conf_ready()) return "off";
    static const int kDistOf[3] = {1, 2, 4};   // the warm dispatch's distances (cell = distance index x rank)
    const double ran = (double) la_conf_ra_n_.load(std::memory_order_relaxed), dn = (double) la_conf_dem_n_.load(std::memory_order_relaxed);
    const double W = ran > 0 ? (double) la_conf_ra_us_.load(std::memory_order_relaxed) / ran : 0.0;
    const double D = dn > 0 ? (double) la_conf_crit_us_.load(std::memory_order_relaxed) / dn : 0.0;
    std::string out;
    char buf[160];
    std::snprintf(buf, sizeof buf, "read-ahead %.0f us, demand stall %.0f us per blob; ", W, D);
    out += buf;
    for (int di = 0; di < la_conf_dists_; ++di)
        for (int r = 0; r < la_conf_ranks_; ++r) {
            const int c = di * la_conf_ranks_ + r;
            const uint64_t s = la_conf_seen_[(size_t) c].load(std::memory_order_relaxed);
            const double p = s > 0 ? (double) la_conf_used_[(size_t) c].load(std::memory_order_relaxed) / (double) s : 0.0;
            const bool open = s == 0 || ran == 0 || dn == 0 || p * D >= (1.0 - p) * W;
            std::snprintf(buf, sizeof buf, "d%d r%d use %.2f (%llu) %s; ", kDistOf[di], r, p, (unsigned long long) s, open ? "read" : "skip");
            out += buf;
        }
    return out;
}

double FileExpertSource::la_conf_rate(int cell) const {
    if (!la_conf_ready() || cell < 0 || cell >= la_conf_cells_) return 0.0;
    const double s = (double) la_conf_seen_[(size_t) cell].load(std::memory_order_relaxed);
    return s > 0.0 ? (double) la_conf_used_[(size_t) cell].load(std::memory_order_relaxed) / s : 0.0;
}

// STRATA_LA_STANDIN_READ (la_sr_* in the header): the tag of a guess queued from spare capacity.  The table is allocated at the first mark,
// so a run that queues nothing allocates nothing.  Marks and resolves come from the one decode dispatch thread.
bool FileExpertSource::la_sr_tagged(int64_t layer, int64_t expert) const {
    if (!la_sr_tag_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    return la_sr_tag_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].load(std::memory_order_relaxed) != 0;
}

void FileExpertSource::la_sr_mark(int64_t layer, int64_t expert) {
    std::call_once(la_sr_once_, [this] {
        if (n_layers_ > 0 && n_expert_ > 0) {
            la_sr_n_ = (size_t) n_layers_ * (size_t) n_expert_;
            la_sr_tag_.reset(new std::atomic<uint8_t>[la_sr_n_]());
        }
    });
    if (!la_sr_tag_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    la_sr_tag_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].store(1, std::memory_order_relaxed);
}

void FileExpertSource::la_sr_resolve(int64_t layer) {
    if (!la_sr_tag_ || layer < 0 || layer >= n_layers_) return;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool any = false;
    for (int64_t e = 0; e < n_expert_ && !any; ++e) any = la_sr_tag_[base + (size_t) e].load(std::memory_order_relaxed) != 0;
    if (!any) return;
    // the layer's router has launched and its dispatch has read the picks: the landed marks of its candidates are done with
    uint8_t* landed = strata::kernels::route_landed_host();
    for (int64_t e = 0; e < n_expert_; ++e) {
        if (la_sr_tag_[base + (size_t) e].exchange(0, std::memory_order_relaxed) == 0) continue;
        if (landed != nullptr && base + (size_t) e < la_sr_n_) landed[base + (size_t) e] = 0;
    }
}

// STRATA_LA_STANDIN_READ: a stand-in-rank read-ahead that has landed in RAM (its tag is still set: the layer has not resolved) marks the
// expert in the router's landed table, so the router keeps its pick exact (route_resident_warp).  Called by the I/O worker when the read ends.
void FileExpertSource::la_sr_landed(int64_t layer, int64_t expert) {
    uint8_t* landed = strata::kernels::route_landed_host();
    if (landed == nullptr || !la_sr_tagged(layer, expert)) return;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (idx >= strata::kernels::route_landed_size()) {   // the router's table is smaller than this model's: never write past it
        la_sr_bounds_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    landed[idx] = 1;
}

static inline int la_pc64(uint64_t x) {   // (portable: no compiler builtin)
    int n = 0;
    for (; x != 0; x &= x - 1) ++n;
    return n;
}

RouterLookahead::~RouterLookahead() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void RouterLookahead::set_foresight(ForesightSwap* fs) {
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fs != nullptr || !busy_) { fs_ = fs; return; }
        }
        // detaching: a prediction in progress finishes first (the swap space is about to go away)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool load_la_model_host(const char* path, int64_t n_layers, int64_t n_embd, int64_t n_expert, int64_t k, uint64_t model_fp,
                        std::vector<std::vector<uint16_t>>& w, std::vector<std::vector<float>>& b, std::string& msg) {
    // the same header rules as kernels::route_pred_model_load (native_router.cu): LAM1 = the 512 x 10 model's only, no identity; LAM2 =
    // layers, experts, hidden size, top-k, then the identity (low, high words) that must be model_fp
    constexpr uint32_t kLamV1Magic = 0x314D414Cu;   // "LAM1"
    constexpr uint32_t kLamV2Magic = 0x324D414Cu;   // "LAM2"
    constexpr int64_t kLamV1Experts = 512, kLamV1TopK = 10;   // the only shape a LAM1 file describes
    w.clear();
    b.clear();
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) { msg = std::string("cannot open ") + path; return false; }
    uint32_t hdr[7] = {0, 0, 0, 0, 0, 0, 0};
    bool hdr_ok = std::fread(hdr, 4 * sizeof(uint32_t), 1, f) == 1 && (hdr[0] == kLamV1Magic || hdr[0] == kLamV2Magic);
    if (hdr_ok && hdr[0] == kLamV2Magic) hdr_ok = std::fread(hdr + 4, 3 * sizeof(uint32_t), 1, f) == 1;
    std::string refuse;
    if (!hdr_ok) {
        refuse = "not an LAM1 or LAM2 file";
    } else {
        const bool shape_ok = (int64_t) hdr[1] == n_layers && (int64_t) hdr[2] == n_expert && (int64_t) hdr[3] == n_embd;
        if (hdr[0] == kLamV1Magic) {
            if (!shape_ok || n_expert != kLamV1Experts || k != kLamV1TopK)
                refuse = "a LAM1 file (512 experts, top-10, no model identity) for this model";
        } else {
            const uint64_t fp_file = (uint64_t) hdr[5] | ((uint64_t) hdr[6] << 32);
            char a[24], bb[24];
            std::snprintf(a, sizeof a, "%016llx", (unsigned long long) fp_file);
            std::snprintf(bb, sizeof bb, "%016llx", (unsigned long long) model_fp);
            if (model_fp == 0) refuse = "the model's identity is not set yet (a LAM2 file is keyed to it)";
            else if (fp_file != model_fp) refuse = std::string("a LAM2 file of another model (identity ") + a + ", this model " + bb + ")";
            else if (!shape_ok || (int64_t) hdr[4] != k)
                refuse = "a LAM2 file for " + std::to_string(hdr[2]) + " experts, top-" + std::to_string(hdr[4]);
        }
    }
    if (!refuse.empty()) {
        std::fclose(f);
        msg = refuse + ": not loaded";
        return false;
    }
    const size_t per_w = (size_t) n_expert * (size_t) n_embd;
    const size_t per_b = (size_t) n_expert;
    w.resize((size_t) n_layers);
    b.resize((size_t) n_layers);
    bool ok = true;
    int64_t n = 0;
    for (int64_t l = 0; l < n_layers && ok; ++l) {
        uint8_t present = 0;
        ok = std::fread(&present, 1, 1, f) == 1;
        if (!ok || present == 0) continue;
        w[(size_t) l].resize(per_w);
        b[(size_t) l].resize(per_b);
        ok = std::fread(w[(size_t) l].data(), sizeof(uint16_t), per_w, f) == per_w &&
             std::fread(b[(size_t) l].data(), sizeof(float), per_b, f) == per_b;
        n += ok ? 1 : 0;
    }
    std::fclose(f);
    if (!ok) {
        w.clear();
        b.clear();
        msg = "the file is cut short";
        return false;
    }
    msg = std::to_string(n) + " layers, " + std::to_string((uint64_t) n * (per_w * 2 + per_b * 4) >> 20) + " MiB of RAM";
    return true;
}

void RouterLookahead::set_model(std::vector<std::vector<uint16_t>> w, std::vector<std::vector<float>> b) {
    model_w_ = std::move(w);
    model_b_ = std::move(b);
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd % 8 != 0) { err = "RouterLookahead: n_embd is not a multiple of 8"; return false; }
    for (const auto& r : routers)
        if (r.size() != (size_t) (n_embd * n_expert)) { err = "RouterLookahead: a router of another shape"; return false; }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    x_.assign((size_t) (8 * n_embd), 0.f);
    for (int j = 0; j < 2; ++j) {
        pred_[j].assign(routers_.size() * (size_t) n_expert, 0);
        pred_valid_[j].assign(routers_.size(), 0);
    }
    // set_model's predictors are n_expert x n_embd per layer (load_la_model_host checked the file's shape): a predictor of another
    // shape keeps the routers
    bool model_shape = model_w_.size() == routers_.size() && model_b_.size() == routers_.size();
    for (size_t l = 0; model_shape && l < model_w_.size(); ++l)
        if (!model_w_[l].empty() && (model_w_[l].size() != (size_t) (n_embd * n_expert) || model_b_[l].size() != (size_t) n_expert))
            model_shape = false;
    if (!model_w_.empty() && !model_shape) {
        model_w_.clear();
        model_b_.clear();
    }
    thread_ = std::thread([this] {
        strata::aux_cpus::pin_current_thread();
        run();
    });
    return true;
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res, int tail_skip_from) {
    if (layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (busy_ || pending_) { skipped_.fetch_add(1, std::memory_order_relaxed); return; }
        n_tok_ = std::min<int64_t>(n_tok, max_tok_);
        std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
        layer_ = layer + 1;
        host_res_ = host_res;
        skip_from_ = tail_skip_from;
        sub_gen_ = gen_.load(std::memory_order_relaxed);
        pending_ = true;
    }
    cv_.notify_one();
}

void RouterLookahead::clear_predictions() {
    for (int j = 0; j < 2; ++j) std::fill(pred_valid_[j].begin(), pred_valid_[j].end(), (uint8_t) 0);
}
bool RouterLookahead::has_prediction(int j, int64_t layer) const {
    return j >= 0 && j < 2 && layer >= 0 && (size_t) layer < pred_valid_[j].size() && pred_valid_[j][(size_t) layer] != 0;
}
bool RouterLookahead::predicted_at(int j, int64_t layer, int64_t e) const {
    return has_prediction(j, layer) && e >= 0 && e < n_expert_ && pred_[j][(size_t) layer * (size_t) n_expert_ + (size_t) e] != 0;
}

void RouterLookahead::set_max_tokens(int n) {
    // the thread reads x_ without the lock while busy_: wait for its job to end before x_ may move (24 Oct review)
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !busy_; });
    max_tok_ = n < 8 ? 8 : n > 512 ? 512 : n;
    x_.assign((size_t) max_tok_ * (size_t) n_embd_, 0.f);
}

void RouterLookahead::enable_stats(int64_t n_layers) {
    words_ = (n_expert_ + 63) / 64;
    pmask_.reset(new std::atomic<uint64_t>[(size_t) (n_layers * 3 * words_)]);
    pstamp_.reset(new std::atomic<uint64_t>[(size_t) n_layers]);
    for (int64_t i = 0; i < n_layers * 3 * words_; ++i) pmask_[(size_t) i].store(0, std::memory_order_relaxed);
    for (int64_t i = 0; i < n_layers; ++i) pstamp_[(size_t) i].store(0, std::memory_order_relaxed);
    pvote_.reset(new std::atomic<int32_t>[(size_t) (n_layers * kVoteN)]);
    for (int64_t i = 0; i < n_layers * kVoteN; ++i) pvote_[(size_t) i].store(0, std::memory_order_relaxed);
    stats_on_ = true;
}

// the dispatch thread: score the prediction made for `layer` against the experts it routes outside the GPU cache
void RouterLookahead::stats_score(int64_t layer, const int32_t* ids, int64_t n, const int32_t* host_res, int pcie_num) {
    if (!stats_on_ || layer < 1 || layer >= (int64_t) routers_.size()) return;
    ++st_layers_;
    if (pstamp_[(size_t) layer].load(std::memory_order_acquire) != gen_.load(std::memory_order_relaxed) + 1) {
        ++st_nopred_;
        return;
    }
    std::vector<uint64_t> act((size_t) words_, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
        act[(size_t) (e >> 6)] |= 1ull << (e & 63);
    }
    uint64_t na = 0;
    for (int64_t w = 0; w < words_; ++w) na += (uint64_t) la_pc64(act[(size_t) w]);
    st_actual_ += na;
    {   // the vote-ranked top M (the experts most tokens predict) against the misses, and against the PCIe share
        static const int vm[3] = {4, 8, 12};
        int32_t vt[kVoteN];
        int nv = 0;
        for (int i = 0; i < kVoteN; ++i) {
            const int32_t v = pvote_[(size_t) (layer * kVoteN + i)].load(std::memory_order_relaxed);
            if (v == 0) break;
            vt[nv++] = v - 1;
        }
        // the misses in routing order (first appearance), the PCIe share = the last (n_miss * pcie_num / 256) of them
        std::vector<int32_t> order_miss;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert_) continue;
            if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
            if (std::find(order_miss.begin(), order_miss.end(), e) == order_miss.end()) order_miss.push_back(e);
        }
        const int m = ((int) order_miss.size() * pcie_num) >> 8;
        st_pch_ += (uint64_t) m;
        for (int s = 0; s < 3; ++s) {
            const int top = std::min(vm[s], nv);
            st_vpred_[s] += (uint64_t) top;
            for (int j = 0; j < top; ++j) {
                if ((act[(size_t) (vt[j] >> 6)] >> (vt[j] & 63)) & 1ull) ++st_vhit_[s];
                const auto it = std::find(order_miss.begin(), order_miss.end(), vt[j]);
                if (it != order_miss.end() && (int) (it - order_miss.begin()) >= (int) order_miss.size() - m) ++st_pcov_[s];
            }
        }
    }
    for (int s = 0; s < 3; ++s) {
        uint64_t hit = 0, np = 0;
        for (int64_t w = 0; w < words_; ++w) {
            const uint64_t pm = pmask_[(size_t) ((layer * 3 + s) * words_ + w)].load(std::memory_order_relaxed);
            hit += (uint64_t) la_pc64(pm & act[(size_t) w]);
            np += (uint64_t) la_pc64(pm);
        }
        st_hit_[s] += hit;
        st_pred_[s] += np;
    }
    if (layer == (int64_t) routers_.size() - 1 && (++st_windows_ % 100) == 0) {
        const uint64_t scored = st_layers_ - st_nopred_;
        std::fprintf(stderr, "strata lookahead stats: %llu windows, %llu layers scored, %llu without a prediction (%.1f%%); "
                     "%.2f actual non-resident experts/layer;",
                     (unsigned long long) st_windows_, (unsigned long long) scored, (unsigned long long) st_nopred_,
                     st_layers_ ? 100.0 * (double) st_nopred_ / (double) st_layers_ : 0.0,
                     scored ? (double) st_actual_ / (double) scored : 0.0);
        std::fprintf(stderr, " predictor thread %.2f ms/window;",
                     (double) busy_us_.load(std::memory_order_relaxed) / 1000.0 / (double) st_windows_);
        static const int add[3] = {0, 4, 10};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " k=%d: recall %.3f precision %.3f (%.2f predicted/layer);", k_ + add[s],
                         st_actual_ ? (double) st_hit_[s] / (double) st_actual_ : 0.0,
                         st_pred_[s] ? (double) st_hit_[s] / (double) st_pred_[s] : 0.0,
                         scored ? (double) st_pred_[s] / (double) scored : 0.0);
        static const int vm[3] = {4, 8, 12};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " votes top%d: %.2f/layer, covers %.3f of the misses (precision %.3f), %.3f of the PCIe share (%.2f/layer);",
                         vm[s], scored ? (double) st_vpred_[s] / (double) scored : 0.0,
                         st_actual_ ? (double) st_vhit_[s] / (double) st_actual_ : 0.0,
                         st_vpred_[s] ? (double) st_vhit_[s] / (double) st_vpred_[s] : 0.0,
                         st_pch_ ? (double) st_pcov_[s] / (double) st_pch_ : 0.0,
                         scored ? (double) st_pch_ / (double) scored : 0.0);
        std::fprintf(stderr, "\n");
    }
}

void RouterLookahead::run() {
    std::vector<float> logits((size_t) (8 * n_expert_));
    std::vector<int32_t> order((size_t) n_expert_);
    std::vector<int64_t> want;
    for (;;) {
        int64_t layer, nt;
        const int32_t* host_res;
        int skip_from;
        ForesightSwap* fs;
        uint64_t sgen;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || pending_; });
            if (quit_) return;
            pending_ = false;
            busy_ = true;
            layer = layer_;
            nt = n_tok_;
            host_res = host_res_;
            skip_from = skip_from_;
            fs = fs_;
            if (logits.size() < (size_t) max_tok_ * (size_t) n_expert_) logits.resize((size_t) max_tok_ * (size_t) n_expert_);
            sgen = sub_gen_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer0 = layer;
        for (int dj = 0; dj < depth_ && layer0 + dj < (int64_t) routers_.size(); ++dj) {
        layer = layer0 + dj;
        want.clear();
        // The router dot is AVX2 (kq_avx2.cpp); a CPU without AVX2 (the experimental older-CPU builds) takes the AVX1
        // one (kq_avx1.cpp) or, without AVX, the same sums in plain C++.  From the Strata_Dirigo fork (rwkeyes): an
        // AVX-only Xeon E5-2687W died here (vpmovzxwd) on its first request.  An estimate only (which experts to
        // prefetch); the order of the additions differs between the three, the output does not depend on it.
        // (the multi-token dots take at most 8 tokens a call: more tokens, as the prompt path sends, go in runs of 8)
        // STRATA_LA_MODEL (set_model): the next layer's guess from its trained predictor and bias, on this input as it was trained
        const bool use_model = dj == 0 && !model_w_.empty() && !model_w_[(size_t) layer].empty();
        const uint16_t* rw = use_model ? model_w_[(size_t) layer].data() : routers_[(size_t) layer].data();
        if (strata::kernels::cpu::cpu_avx2_ok()) {
            for (int64_t t0 = 0; t0 < nt; t0 += 8)
                strata::kernels::cpu::bf16_rows_dot_multi(rw, (int) n_expert_, (int) n_embd_,
                                                          x_.data() + (size_t) t0 * (size_t) n_embd_, (int) std::min<int64_t>(8, nt - t0),
                                                          logits.data() + (size_t) t0 * (size_t) n_expert_);
        } else if (strata::kernels::cpu::cpu_avx1_ok()) {
            for (int64_t t0 = 0; t0 < nt; t0 += 8)
                strata::kernels::cpu::bf16_rows_dot_multi_avx1(rw, (int) n_expert_, (int) n_embd_,
                                                               x_.data() + (size_t) t0 * (size_t) n_embd_, (int) std::min<int64_t>(8, nt - t0),
                                                               logits.data() + (size_t) t0 * (size_t) n_expert_);
        } else {
            // a mul and an add, not std::fma: without an FMA instruction that is a libm call per element (74x
            // slower on a Xeon E5-2665, measured by the fork)
            for (int64_t r = 0; r < n_expert_; ++r) {
                const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                for (int64_t t = 0; t < nt; ++t) {
                    const float* xr = x_.data() + (size_t) t * (size_t) n_embd_;
                    float acc = 0.0f;
                    for (int64_t c = 0; c < n_embd_; ++c) {
                        const uint32_t bits = (uint32_t) wr[c] << 16;
                        float wf;
                        std::memcpy(&wf, &bits, sizeof wf);
                        acc += wf * xr[c];
                    }
                    logits[(size_t) t * (size_t) n_expert_ + (size_t) r] = acc;
                }
            }
        }
        if (use_model) {
            const float* bias = model_b_[(size_t) layer].data();
            for (int64_t t = 0; t < nt; ++t)
                for (int64_t e = 0; e < n_expert_; ++e) logits[(size_t) (t * n_expert_ + e)] += bias[e];
        }
        const int kmax = stats_on_ ? (int) std::min<int64_t>(k_ + 10, n_expert_) : k_;
        const int ks[3] = {k_, (int) std::min<int64_t>(k_ + 4, n_expert_), kmax};
        std::vector<uint64_t> sm;
        if (stats_on_) sm.assign((size_t) (3 * words_), 0);
        for (int64_t t = 0; t < nt; ++t) {
            const float* lt = logits.data() + (size_t) (t * n_expert_);
            for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
            std::partial_sort(order.begin(), order.begin() + kmax, order.end(),
                              [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
            for (int j = 0; j < kmax; ++j) {
                const int64_t e = order[(size_t) j];
                if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;   // on the GPU
                // STRATA_LA_TAIL_SKIP (decode): rank j >= the floor lo that no card holds is not read ahead (the stand-in serves it).
                // The rank is this guess's place in its own sort (j); skip_from comes from the window's tail budget (la_tail_skip_from)
                if (skip_from >= 0 && j >= skip_from && j < k_) {
                    la_tail_skipped.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (j < k_ && std::find(want.begin(), want.end(), e) == want.end()) want.push_back(e);
                if (stats_on_ && dj == 0)
                    for (int s = 0; s < 3; ++s)
                        if (j < ks[s]) sm[(size_t) (s * words_ + (e >> 6))] |= 1ull << (e & 63);
            }
        }
        if (dj < 2) {   // for the measurement: what this prediction held (the prompt thread reads it after the layer's routing)
            uint8_t* row = pred_[dj].data() + (size_t) layer * (size_t) n_expert_;
            std::fill(row, row + n_expert_, (uint8_t) 0);
            for (const int64_t e : want) row[e] = 1;
            pred_valid_[dj][(size_t) layer] = 1;
        }
        if (stats_on_ && dj == 0) {
            // votes: how many tokens put each non-resident expert in their top k_
            std::vector<std::pair<int, int32_t>> votes;   // (sum of 64 - rank, expert)
            for (int64_t t = 0; t < nt; ++t) {
                const float* lt = logits.data() + (size_t) (t * n_expert_);
                for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
                std::partial_sort(order.begin(), order.begin() + k_, order.end(),
                                  [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
                for (int j = 0; j < k_; ++j) {
                    const int32_t e = order[(size_t) j];
                    if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
                    auto it = std::find_if(votes.begin(), votes.end(), [&](const auto& v) { return v.second == e; });
                    if (it == votes.end()) votes.emplace_back(64 - j, e);
                    else it->first += 64 - j;
                }
            }
            std::sort(votes.begin(), votes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < kVoteN; ++i)
                pvote_[(size_t) (layer * kVoteN + i)].store(i < (int) votes.size() ? votes[(size_t) i].second + 1 : 0,
                                                            std::memory_order_relaxed);
            for (int64_t i = 0; i < 3 * words_; ++i)
                pmask_[(size_t) (layer * 3 * words_ + i)].store(sm[(size_t) i], std::memory_order_relaxed);
            pstamp_[(size_t) layer].store(sgen + 1, std::memory_order_release);
        }
        src_->warm(layer, want.data(), (int64_t) want.size());
        // the next layer only: a deeper guess is too often wrong to spend a copy on - except for the look-ahead ring (STRATA_RING),
        // whose copies must land before the layer is routed: the next layer's slots are mostly refused there (its router may run any
        // moment), so the layer after it is the one the ring fills
        if (fs != nullptr && (dj == 0 || fs->ring))
            for (const int64_t e : want) fs->predict(src_, layer, (int32_t) e);
        predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
        }
        busy_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
        cv_.notify_all();   // set_max_tokens waits for the job to end before it resizes x_
    }
}

void FileExpertSource::route_layer(int64_t layer) {
    // a layer at or below the last one starts the next decode window (the guesses an earlier window queued are then stale)
    const int32_t prev = io_cur_layer_.exchange((int32_t) layer, std::memory_order_relaxed);
    if ((int32_t) layer < prev) io_win_.fetch_add(1, std::memory_order_relaxed);   // the same layer again: its second group (--spec-split)
}

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) {
    (void) ids;
    (void) k;
    if (!staged()) return;
    // STRATA_IO_DEMAND_FIRST: a queued read-ahead for this layer or an earlier one is stale - its routing is decided now, so it is
    // removed unread (the decode's own misses are the demand reads).  The later layers' read-aheads stay queued.  io_mu_ is released
    // before stage_mu_ is taken.
    if (io_demand_first_ && io_pf_) {
        std::lock_guard<std::mutex> lk(io_mu_);
        const size_t before = io_q_.size();
        io_q_.erase(std::remove_if(io_q_.begin(), io_q_.end(),
                                   [&](const IoReq& p) { return p.first <= (int32_t) layer; }),
                    io_q_.end());
        if (io_q_.size() != before) io_pf_stale_.fetch_add(before - io_q_.size(), std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (layer != last_layer_) {
        ++epoch_;
        last_layer_ = layer;
    }
}

bool FileExpertSource::transient(int64_t layer, int64_t expert) const {
    // the io-prefetch staging of the experts.bin tier is the decode's: the prompt path keeps reading the mapping
    // (its own read-ahead hints), so this answers as it did without io prefetch
    if ((role_ptr_.empty() && direct_.empty()) || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr)
        return false;
    return override_.empty() || override_[index] == nullptr;
}

bool FileExpertSource::prompt_copies(int64_t layer, int64_t expert, bool count) const {
    if (transient(layer, expert)) return true;
    // STRATA_PROMPT_DIRECT: the prompt's blobs go through copy_blobs' O_DIRECT reader (pdirect_), not the mapping's
    // page faults - a prompt then no longer pushes ~55 GB per chunk through the page cache (19 Oct: with only the
    // reader opened, the stager kept memcpy-ing from the mapping: the same 21k faults and bytes as buffered).
    // Only for a run that set prompt_direct_active (STRATA_PROMPT_DIRECT_MIN_TOKENS): a shorter prompt stays buffered.
    if (!prompt_direct_active_.load(std::memory_order_relaxed) || pdirect_.empty() || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr) return false;
    if (!(override_.empty() || override_[index] == nullptr)) return false;
#if defined(__linux__)
    // STRATA_PROMPT_DIRECT_CACHED (on by default; =0 off): a blob whose pages are all in the page cache is copied through the
    // mapping (no drive read, no O_DIRECT bypass of the cache).  One mincore per span; a failed or partial answer keeps the
    // O_DIRECT read.  With the page-cache warm, 19 Oct: 45k prompt 73.7 -> 58.7 / 59.1 s, 41-44 GB of its reads from RAM.
    static const bool cached_first = [] {
        const char* v = std::getenv("STRATA_PROMPT_DIRECT_CACHED");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    if (cached_first) {
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        bool all = ns > 0;
        for (int i = 0; all && i < ns; ++i) all = sp[i].n > 0 && resident_in(sp[i].p, sp[i].n) >= sp[i].n;
        if (all) {
            if (count) g_prompt_cached.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            return false;
        }
    }
#endif
    return true;
}

double FileExpertSource::cached_share(int64_t samples) const {
#if defined(__linux__)
    if (role_ptr_.empty() || unmapped_ || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a), np = (len + pg - 1) / pg;
            vec.assign(np, 0);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
#else
    (void) samples;
    return -1.0;   // no cheap residency query for a file mapping here: the caller keeps its SSD assumption
#endif
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (complement_ready_) {
        const uint8_t* held =
            resident_blob(index);
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

// pp-opt: the prompt path streams a chunk's experts in file order, so a stager thread's run of jobs is mostly
// neighbouring blobs of experts.bin.  One read_direct batch merges them into requests of up to 32 MiB (kMerge) where
// copy_blob made one ~2 MB request each - and NTFS serves the unbuffered reads of a mapped file one at a time, so the
// request size is what sets the rate (see read_direct).  The blobs the RAM copy holds are copied as before.
// STRATA_PROMPT_LOOKAHEAD_IO=1 (opt-in, measured before it becomes a default): the prompt's copies take a blob the I/O
// read-ahead already staged (warm -> io_enqueue) instead of reading the drive again, so the drive's reads overlap the compute.
// Read once.  On by default since 20 Oct (two rounds: 8.5k prompt 18.1 -> 16.9 s, the staging wait 7.0 -> 4.4 s; 45k
// 67.1 -> 67.8 s, the drive already saturated there); STRATA_PROMPT_LOOKAHEAD_IO=0: copy_blobs as before.
static bool prompt_lookahead_io() {
    static const bool on = [] { const char* e = std::getenv("STRATA_PROMPT_LOOKAHEAD_IO"); return !(e != nullptr && e[0] == '0'); }();
    return on;
}

// take_read_ahead: true and `dst` filled only when stage_of_ holds (layer, expert) and its buffer is filled, i.e. not
// stage_busy_ (claim_stage sets it at a reservation, the demand reservation stage_queued_ keeps it, and publish_stage or the
// read-ahead worker clears it once the blob is in).  A busy buffer or a miss returns false with nothing read or reserved.
// Under stage_mu_ the buffer is marked busy for the copy, so claim_stage cannot recycle it meanwhile; then it is released.
bool FileExpertSource::take_read_ahead(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst == nullptr || stage_blob_ == 0 || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const int64_t key = layer * n_expert_ + expert;
    size_t v = 0;
    const uint8_t* src = nullptr;   // the buffer's address, taken under the lock: the pool (stage_buf_) can grow, and the vector move, once it is released
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        const auto it = stage_of_.find(key);
        if (it == stage_of_.end()) return false;
        v = it->second;
        if (stage_busy_[v] || stage_key_[v] != key) return false;   // still being read or queued: not taken, nothing reserved
        src = stage_buf_[v].get();
        stage_busy_[v] = 1;                                         // held for this copy (a victim is never a busy buffer)
        stage_epoch_[v] = epoch_;
        stage_used_[v] = ++stage_seq_;
        if (stage_pf_[v]) { stage_pf_[v] = 0; io_pf_used_.fetch_add(1, std::memory_order_relaxed); }   // a layer asked for what was read ahead
    }
    std::memcpy(dst, src, (size_t) layer_blob_bytes_[(size_t) layer]);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_busy_[v] = 0;
    }
    stage_cv_.notify_all();
    return true;
}

bool FileExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if ((direct_.empty() && pdirect_.empty()) || n <= 1) {
        if (prompt_lookahead_io() && n == 1) {   // one blob: the read-ahead's stage buffer first; a miss takes the base path as before
            if (take_read_ahead(layers[0], experts[0], dst[0])) {
                prompt_ra_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            if (!direct_.empty() || !pdirect_.empty()) prompt_ra_miss_.fetch_add(1, std::memory_order_relaxed);
        }
        return ExpertSource::copy_blobs(layers, experts, dst, n);
    }
    thread_local std::vector<Fill> fills;
    fills.clear();
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i], e = experts[i];
        if (base_ == nullptr || dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
        const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ &&
            (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) {
            if (!copy_blob(l, e, dst[i])) return false;
            continue;
        }
        if (prompt_lookahead_io()) {
            if (take_read_ahead(l, e, dst[i])) {   // staged by the read-ahead: no drive read for this blob
                prompt_ra_hits_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            prompt_ra_miss_.fetch_add(1, std::memory_order_relaxed);
        }
        fills.push_back({0, l, e, dst[i]});
        bytes += layer_blob_bytes_[(size_t) l];
    }
    if (fills.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!read_direct(fills.data(), fills.size()))
        for (const Fill& f : fills)   // a failed batch: each blob on its own (copy_from_files falls back to the mapping)
            if (!copy_from_files(f.layer, f.e, f.dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (!role_ptr_.empty()) return nullptr;   // the GGUF in place: no contiguous blob in any file
    if (unmapped_) return nullptr;            // pp-opt: drop_mapping closed the view; read_direct reads them
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

uint64_t FileExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_FILE_RELEASE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || base_ == nullptr || unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return 0;
    static const uint64_t page = [] {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return (uint64_t) info.dwPageSize;
    }();
    // These read-only file views are not CUDA-registered. blob() may instead return pinned RAM or an exchange
    // buffer, so resolve the file spans directly. A shared boundary page stays for the neighboring expert.
    auto trim = [&](const uint8_t* p, uint64_t bytes) -> uint64_t {
        const uint64_t misalignment = (uintptr_t) p % page;
        const uint64_t skip = misalignment == 0 ? 0 : page - misalignment;
        if (bytes <= skip) return 0;
        const uint64_t whole = (bytes - skip) / page * page;
        if (whole == 0) return 0;
        SetLastError(ERROR_SUCCESS);
        if (!VirtualUnlock((LPVOID) (p + (size_t) skip), (SIZE_T) whole)) {
            const DWORD error = GetLastError();
            // VirtualUnlock trims an unlocked range and reports FALSE / ERROR_NOT_LOCKED for that success.
            if (error != ERROR_NOT_LOCKED) {
                std::fprintf(stderr, "FileExpertSource: cannot trim mapped pages for layer %lld expert %lld "
                                     "(%llu bytes, Windows error %lu)\n",
                             (long long) layer, (long long) expert, (unsigned long long) whole,
                             (unsigned long) error);
                std::fflush(stderr);
                return 0;
            }
        }
        return whole;   // bytes advised, not a measurement of physical RAM reclaimed
    };
    if (role_ptr_.empty()) {
        const uint8_t* p = mapped_blob(layer, expert);
        return p == nullptr ? 0 : trim(p, layer_blob_bytes_[(size_t) layer]);
    }
    uint64_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        bytes += trim(role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]), role_bytes_[i]);
    }
    return bytes;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

void FileExpertSource::start_pagecache_warm(const std::vector<std::pair<int32_t, int32_t>>& order, uint64_t budget_bytes) {
    stop_pagecache_warm();
    // the list and budget of this warm, kept for rewarm() (after each request)
    if (&order != &warm_last_order_) warm_last_order_ = order;
    warm_last_budget_ = budget_bytes;
#if defined(__linux__)
    // The blobs as (file, offset, bytes) ranges, taken now from the mapping: the thread then touches no source state.
    struct WarmRange { uint64_t off, n; int file; };
    std::vector<WarmRange> ranges;
    uint64_t bytes = 0;
    size_t experts = 0;
    for (const auto& pr : order) {
        if (bytes >= budget_bytes) break;
        Span sp[3];
        const int ns = spans(pr.first, pr.second, sp);
        if (ns <= 0) continue;
        for (int r = 0; r < ns; ++r) {
            const int file = role_ptr_.empty() ? 0 : role_file_[(size_t) (3 * pr.first + r)];
            ranges.push_back({sp[r].off, sp[r].n, file});
            bytes += sp[r].n;
        }
        ++experts;
    }
    if (ranges.empty()) return;
    const uint64_t run_no = ++warm_runs_;
    std::vector<std::string> paths = paths_;
    PageWarm* w = &warm_;
    {
        std::lock_guard<std::mutex> lk(w->mu);
        w->quit = false;
    }
    warm_thread_ = std::thread([w, paths, ranges, experts, bytes, run_no]() {
        sched_param none{};
        (void) sched_setscheduler(0, SCHED_IDLE, &none);   // this thread only (pid 0): runs when nothing else wants the CPU
        std::vector<int> fds;
        for (const std::string& p : paths) fds.push_back(::open(p.c_str(), O_RDONLY | O_CLOEXEC));
        const auto t0 = std::chrono::steady_clock::now();
        constexpr uint64_t kChunk = 64ull << 20;   // one pause per 64 MiB asked for
        // a request in progress holds the drive: wait until it ends (set_request_active(false) wakes this); false = stop
        auto wait_idle = [w]() -> bool {
            std::unique_lock<std::mutex> lk(w->mu);
            while (w->busy.load() && !w->quit)
                w->cv.wait_for(lk, std::chrono::milliseconds(50), [w] { return w->quit || !w->busy.load(); });
            return !w->quit;
        };
        uint64_t since_pause = 0;
        bool stopped = !wait_idle();   // a warm started while a request runs waits for it
        for (const WarmRange& r : ranges) {
            if (stopped) break;
            {
                std::lock_guard<std::mutex> lk(w->mu);
                if (w->quit) { stopped = true; break; }
            }
            const int fd = r.file >= 0 && (size_t) r.file < fds.size() ? fds[(size_t) r.file] : -1;
            if (fd >= 0) (void) posix_fadvise(fd, (off_t) r.off, (off_t) r.n, POSIX_FADV_WILLNEED);
            since_pause += r.n;
            if (since_pause < kChunk) continue;
            since_pause = 0;
            {
                std::unique_lock<std::mutex> lk(w->mu);
                w->cv.wait_for(lk, std::chrono::milliseconds(20), [w] { return w->quit; });
                if (w->quit) { stopped = true; break; }
            }
            if (!wait_idle()) { stopped = true; break; }
        }
        for (int fd : fds)
            if (fd >= 0) ::close(fd);
        if (!stopped && run_no == 1)   // the log line is said once; later runs (rewarm) are silent
            std::fprintf(stderr, "FileExpertSource: page cache warmed with %zu experts (%.2f GiB) in %.1f s\n", experts,
                         (double) bytes / 1073741824.0,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    });
#else
    (void) order; (void) budget_bytes;
#endif
}

void FileExpertSource::stop_pagecache_warm() {
    {
        std::lock_guard<std::mutex> lk(warm_.mu);
        warm_.quit = true;
    }
    warm_.cv.notify_all();
    if (warm_thread_.joinable()) warm_thread_.join();
}

void FileExpertSource::set_request_active(bool on) {
    warm_.busy.store(on);
    if (!on) warm_.cv.notify_all();
}

void FileExpertSource::rewarm() {
    const std::vector<std::pair<int32_t, int32_t>> last = warm_last_order_;   // a copy: start_pagecache_warm rewrites the member
    const uint64_t budget = warm_last_budget_;
    if (last.empty() || budget == 0) return;
    start_pagecache_warm(last, budget);
}

void FileExpertSource::rewarm(const std::function<bool(int32_t, int32_t)>& held_now) {
    const std::vector<std::pair<int32_t, int32_t>> full = warm_last_order_;   // the startup list, kept whole
    const uint64_t budget = warm_last_budget_;
    if (full.empty() || budget == 0) return;
    std::vector<std::pair<int32_t, int32_t>> order;
    order.reserve(full.size());
    for (const auto& pr : full)
        if (!held_now || !held_now(pr.first, pr.second)) order.push_back(pr);   // not on a GPU now, not in the RAM copy now
    if (order.empty()) return;
    start_pagecache_warm(order, budget);   // rewrites warm_last_order_ with the filtered list: the startup list goes back below
    warm_last_order_ = full;
}

// The kernel's "high" free-memory watermarks summed over the zones (/proc/zoneinfo, pages): below them kswapd and then direct
// reclaim start, so the warm leaves them free.  0 when the file cannot be read.
static uint64_t kernel_high_watermark_bytes() {
    std::ifstream zi("/proc/zoneinfo");
    std::string word;
    uint64_t pages = 0;
    while (zi >> word) {
        if (word != "high") continue;
        uint64_t v = 0;
        if (zi >> v) pages += v;
    }
    return pages * 4096ull;
}

// STRATA_PAGECACHE_WARM_GIB (unset or "auto" = what is free on this machine; "third" = a third of the RAM within the same
// limit; a number = that many GiB; 0 = off): the page-cache warm's budget in bytes, sized when the warm starts from
// /proc/meminfo.  Nothing here is a constant tuned on one box: what stays free is `reserve` (the engine's own allocations to
// come - generate.cpp passes the prompt path's pinned buffers for the longest prompt --max-context allows) plus the kernel's
// high watermarks (below them reclaim starts).  STRATA_PAGECACHE_WARM_HEADROOM_GIB, when set, replaces that sum.  `note`
// receives the sizing for the log line ("" for a fixed count).  19 Oct, 31 GB box: auto measured 15.7 / 16.2 s on an 8.5k prompt
// against 14.8 s for a 10 GiB warm; the default is auto by the user's choice (the warm follows each machine's free memory).
namespace {
// The room both auto sizings use (declared in expert_source.hpp as host_ram_room_bytes): what the RAM may hold beyond
// `reserve` and the kernel's watermarks.  false: no /proc/meminfo (not Linux).
struct HostRamRoom {
    uint64_t total = 0, room = 0, keep = 0, cap = 0;
    std::string source;
};
bool host_ram_room(uint64_t reserve, HostRamRoom& out) {
    std::ifstream info("/proc/meminfo");
    std::stringstream text;
    text << info.rdbuf();
    uint64_t total = detail::meminfo_bytes(text.str(), "MemTotal");
    uint64_t avail = detail::meminfo_bytes(text.str(), "MemAvailable");
    // The engine's memory limit: the cgroup's (memory.max, minus its usage) when that is lower than MemAvailable.
    const auto mem = sample_host_memory();
    if (total == 0) {
        // No /proc/meminfo (Windows): sample_host_memory's own probe (GlobalMemoryStatusEx: the smaller of free
        // physical RAM and the commit limit, #1607; its `limit` carries total physical RAM) sizes --resident-budget-gib
        // auto the same way - the RAM tier itself runs on Windows (VirtualLock pinning).  The page-cache warm below
        // stays Linux only anyway.  false when that probe fails too.
        if (!mem || mem->available == 0) return false;
        total = mem->limit;
        avail = mem->available;
    }
    const uint64_t room = mem && mem->available > 0 ? std::min<uint64_t>(avail, mem->available) : avail;
    uint64_t keep = reserve + kernel_high_watermark_bytes();
    if (const char* h = std::getenv("STRATA_PAGECACHE_WARM_HEADROOM_GIB"))
        keep = std::atof(h) > 0 ? (uint64_t) (std::atof(h) * 1073741824.0) : (uint64_t) 0;
    out.total = total;
    out.room = room;
    out.keep = keep;
    out.cap = room > keep ? room - keep : (uint64_t) 0;
    out.source = mem ? memory_source_name(mem->source) : "meminfo";
    return true;
}
}  // namespace

uint64_t host_ram_room_bytes(uint64_t reserve, std::string* note) {
    if (note != nullptr) note->clear();
    HostRamRoom r;
    if (!host_ram_room(reserve, r)) return 0;
    if (note != nullptr) {
        char buf[200];
        std::snprintf(buf, sizeof buf, " (%.2f GiB of %.2f GiB available (%s), %.2f GiB kept free)", (double) r.cap / 1073741824.0,
                      (double) r.room / 1073741824.0, r.source.c_str(), (double) r.keep / 1073741824.0);
        *note = buf;
    }
    return r.cap;
}

// The page-cache warm's budget (see the comment above host_ram_room): auto = the room; third = a third of the RAM, within it.
static uint64_t pagecache_warm_bytes(uint64_t reserve, std::string* note = nullptr) {
    const char* v = std::getenv("STRATA_PAGECACHE_WARM_GIB");
    if (note != nullptr) note->clear();
    const bool is_auto = v == nullptr || std::strcmp(v, "auto") == 0;
    const bool is_third = v != nullptr && std::strcmp(v, "third") == 0;
    if (!is_auto && !is_third) {
        const double g = std::atof(v);
        return g > 0 ? (uint64_t) (g * 1073741824.0) : (uint64_t) 0;
    }
    HostRamRoom r;
    if (!host_ram_room(reserve, r)) return 0;
    const uint64_t bytes = is_third ? std::min<uint64_t>(r.total / 3, r.cap) : r.cap;
    if (note != nullptr) {
        char buf[260];
        char prompt[64] = "";
        if (reserve > 0) std::snprintf(prompt, sizeof prompt, " and %.2f GiB for the prompt path", (double) reserve / 1073741824.0);
        std::snprintf(buf, sizeof buf, " (%s: %.2f GiB of %.2f GiB available (%s), %.2f GiB kept free (the kernel's reclaim "
                      "watermarks%s))", is_third ? "third" : "auto", (double) bytes / 1073741824.0,
                      (double) r.room / 1073741824.0, r.source.c_str(), (double) r.keep / 1073741824.0,
                      prompt);
        *note = buf;
    }
    return bytes;
}

void FileExpertSource::start_files_pagecache_warm(const ExpertCache& cache,
                                                  const std::vector<std::pair<int32_t, int32_t>>& rank) {
    // Files mode (no RAM budget, no RAM copy): the file cache IS the expert tier, so the warm asks for the ranked experts
    // that no GPU cache holds, hottest first - the same order pin_cache_complement collects for a budget.
    std::string auto_note;
    const uint64_t budget = pagecache_warm_bytes(warm_reserve_, &auto_note);
    if (budget == 0 || base_ == nullptr || !cache.valid() || rank.empty()) return;
#if !defined(__linux__)
    (void) cache;   // the warm is Linux only (start_pagecache_warm): no log line for a warm that does not run
    return;
#endif
    std::vector<std::pair<int32_t, int32_t>> order;
    std::vector<char> seen((size_t) n_layers_ * (size_t) n_expert_, 0);
    for (const auto& pr : rank) {
        if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
        const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
        if (seen[i]) continue;
        seen[i] = 1;
        if (cache.slot_of(pr.first, pr.second) != kNotResident) continue;   // on a GPU
        order.push_back(pr);
    }
    if (order.empty()) return;
    std::fprintf(stderr, "FileExpertSource: page-cache warm, files mode (no RAM budget): up to %.2f GiB of the %zu ranked "
                         "experts no GPU cache holds, hottest first (STRATA_PAGECACHE_WARM_GIB)%s\n",
                 (double) budget / 1073741824.0, order.size(), auto_note.c_str());
    start_pagecache_warm(order, budget);
}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = layer_blob_bytes_[(size_t) layer];
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
#if defined(_WIN32)
    // #467: the GPU cache's pre-fill touched its experts through the mapping (~19 GiB on a 24 GB card), and Windows
    // counts those file pages in this process's working set, not as available: a 32 GB PC read 0.44 GiB here
    // (20.7 GiB before the start).  Trimmed, they move to the standby list (still cached, counted as available).
    // Resident mode only: nothing else calls this function.  Locked/pinned pages stay; the rest fault back softly.
    {
        uint64_t before = 0, after = 0;
        const bool read_before = available_memory_bytes(before);
        (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        if (read_before && available_memory_bytes(after))
            std::fprintf(stderr, "FileExpertSource: available RAM %.2f GiB, %.2f GiB after the mapped experts left the "
                                 "process working set (#467)\n",
                         (double) before / 1073741824.0, (double) after / 1073741824.0);
    }
#endif
    const bool what_fits = budget_bytes == kResidentWhatFits;   // #467: the soft mode's second try
    int64_t budget_lent = 0, budget_lendable = 0;   // the lend region's slots kept by a budget (below), and its size
    uint64_t budget_physical = 0;   // #403: reuse the memory snapshot a budget was sized from
    uint64_t budget_commit = std::numeric_limits<uint64_t>::max();
    // STRATA_PAGECACHE_WARM_GIB (unset or auto: what the engine's memory limit (cgroup or RAM, the smaller) leaves free beyond the prompt path's pinned buffers and the kernel's watermarks; =0 off): the ranked experts the budget leaves on the files, hottest first
    // (warm_order), warmed into the page cache by a SCHED_IDLE thread - the fixed tier's hot set, but reclaimable.
    // (A budget of 0 holds every expert: nothing to warm.)
    std::string warm_note;   // how the warm's size was computed (unset or "auto"), for its start line
    uint64_t warm_bytes = pagecache_warm_bytes(warm_reserve_, &warm_note);   // re-sized after an auto RAM tier is built
    std::vector<std::pair<int32_t, int32_t>> warm_order;
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; Windows commit capacity also limits the allocation (#730).
        uint64_t physical = 0;
        if (!available_memory_bytes(physical, &budget_commit)) {
            err = "FileExpertSource: cannot determine available memory for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t available = std::min(physical, budget_commit);
        const char* limit = budget_commit < physical ? "commit" : "RAM";
        const uint64_t clamped = detail::clamp_resident_budget(budget_bytes, physical, budget_commit, headroom_bytes);
        if (budget_bytes > clamped) {
            // #403: 256 MiB under the room, so the engine's own allocations after this reading still leave the
            // headroom (a budget clamped to exactly the room failed the safety check below on a reading a few MB
            // lower).  An unclamped budget is unchanged.
            if (what_fits)
                std::fprintf(stderr, "FileExpertSource: room for the complement: %.2f GiB (%.2f GiB available %s "
                                     "minus %.0f GiB headroom and a 0.25 GiB margin)\n",
                             (double) clamped / 1073741824.0, (double) available / 1073741824.0, limit,
                             (double) headroom_bytes / 1073741824.0);
            else
                std::fprintf(stderr, "FileExpertSource: --resident-budget-gib %.2f exceeds available %s "
                                     "(%.2f GiB minus %.0f GiB headroom and a 0.25 GiB margin): %.2f GiB\n",
                             (double) budget_bytes / 1073741824.0, limit, (double) available / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0, (double) clamped / 1073741824.0);
            budget_bytes = clamped;
        }
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        std::vector<char> warm_seen(warm_bytes > 0 ? offsets.size() : 0, 0);
        uint64_t at = 0;
        int64_t held = 0;
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                if (warm_bytes > 0 && !warm_seen[i]) {   // a candidate for the warm, if the tier does not end up holding it
                    warm_seen[i] = 1;
                    warm_order.push_back(pr);
                }
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                if (b > budget_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if (what_fits && held == 0) {   // #467: nothing to keep - the caller's plain mmap fallback, not an empty copy
            err = "FileExpertSource: available memory cannot hold any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        {   // the storage profile: does the RAM tier hold every expert the GPU cache does not?
            int64_t non_gpu = 0;
            for (uint64_t off : offsets) non_gpu += off != kNoComplement;
            all_in_ram_ = non_gpu > 0 && held >= non_gpu;
            std::fprintf(stderr, "FileExpertSource: storage: %lld experts in the GPU cache, %lld in RAM, %lld only in the files%s\n",
                         (long long) ((int64_t) offsets.size() - non_gpu), (long long) held, (long long) (non_gpu - held),
                         all_in_ram_ ? " - every expert is in VRAM or RAM: no read from the files is ever needed" : "");
        }
        // The prompt path's lend region under a budget.  Until now a budget turned the loan off (`lend_from_slot = -1`
        // below), so every lent slot's expert was read from the pack during every prompt chunk and again when the slot
        // was refilled after the prompt - even with room left in the budget.  Measured on an RX 6900 XT 16 GB with
        // --resident-budget-gib 71 and UD-Q4_K_XL: the copy kept all 63.47 GiB of the experts outside the cache, 7.5
        // GiB of the budget stayed unused, and every agent turn read 0.5-2.6 GB of the 1,231 lent slots' experts (3.6
        // GiB) from the GGUF (a fresh 17K-token prompt 24 GB).  As the unbudgeted path does, take the lend region's
        // experts from the last slot down (the order the borrowing takes them) while they fit in what the budget has
        // left; the ones past it keep the file fallback, and `rank` keeps its precedence (the hottest experts first).
        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;   // the pairs in the lend region, highest slot first
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pair_slot[a] > pair_slot[b]; });
            const uint64_t at0 = at;
            for (size_t i : order) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                if (b > budget_bytes - at) break;   // a contiguous tail of the region: a short prompt lends only the last few
                if (ranked[idx] != kNoComplement) continue;
                ranked[idx] = at;
                at += b;
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots keep their experts "
                                 "in RAM too (%.2f GiB of the budget's remaining %.2f GiB)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) (budget_bytes - at0) / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
        // the warm keeps only what the tier does not hold after all (the lend region above may have taken some)
        warm_order.erase(std::remove_if(warm_order.begin(), warm_order.end(),
                                        [&](const std::pair<int32_t, int32_t>& pr) {
                                            return offsets[(size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second] != kNoComplement;
                                        }),
                         warm_order.end());
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // #403: with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own
        // allocations, the file cache) failed a budget the first one had clamped.  (A budget turns `lend` off.)
        uint64_t physical = budget_physical;
        uint64_t commit = budget_commit;
        if (physical == 0 && !available_memory_bytes(physical, &commit)) {
            err = "FileExpertSource: cannot determine available memory for the resident-memory safety check";
            return false;
        }
        const uint64_t available = std::min(physical, commit);
        budget = available > headroom_bytes ? available - headroom_bytes : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available %s (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, commit < physical ? "commit" : "RAM",
                          (double) available / 1073741824.0, (double) headroom_bytes / 1073741824.0);
            err = message;
#if defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += detail::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit are kept here too (from the last slot down: a short prompt lends
    // only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = detail::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    // A layer split: generate hands the copy every stage's lend region (`stage_lend_regions`, set before the
    // call).  The prompt path borrows the tail slots of EVERY part's cache, and with `additional_gpu_pairs`
    // non-empty the single lend region above is off - so without this the borrowed experts sat in neither
    // VRAM nor RAM during a prompt and came back through page faults from the mapped shards: measured
    // 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF, --prefill auto,
    // one 73K-token prompt) 3.7 GiB read from the NVMe for the one prompt (arena mode reads 1.1 GiB), and one
    // 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena: 0.37 s).  The regions walk each
    // stage's highest slots first, as the borrowing does; the whole copy - complement and regions
    // together - stays within one budget, and experts past it keep the file fallback they had.
    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_lend_regions_.empty()) {
        if (budget == std::numeric_limits<uint64_t>::max()) {   // #403: the one reading, taken now
            uint64_t physical = budget_physical, commit = budget_commit;
            if (physical == 0 && !available_memory_bytes(physical, &commit)) {
                err = "FileExpertSource: cannot determine available memory for the stage lend regions";
                return false;
            }
            const uint64_t available = std::min(physical, commit);
            budget = available > headroom_bytes ? available - headroom_bytes : 0;
        }
        uint64_t cap = budget;   // an explicit --resident-budget-gib caps the whole copy, regions included
        if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
        const uint64_t before = bytes;
        stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap,
                                                       stage_lend_regions_, err);
        if (stage_lent < 0) return false;
        stage_lent_bytes = bytes - before;
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    bool paced = false;         ///< #1250: the pages are taken in steps and page-locked afterwards
    uint64_t locked = 0;
    uint64_t partial_pin = 0;   ///< CS-T: a registered prefix of a locked arena
    uint64_t lock_off = 0;      ///< where the working-set lock starts (after the registered prefix)
    uint64_t pace_reserve = 0;  ///< the RAM left above every paced step (STRATA_PIN_RESERVE_GIB); set below when bytes > 0
    // STRATA_PIN_SEGS (read once; on by default, =0 off): a pageable arena is allocated page-aligned, and its blobs are
    // page-locked in segments.  Unset or blank: on.
    static const bool pin_segs_env = [] {
        const char* v = std::getenv("STRATA_PIN_SEGS");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    std::string note;
    auto release = [&]() {
        if (arena == nullptr) return;
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (partial_pin > 0) (void) cudaHostUnregister(arena);
            if (locked > 0) strata::platform::unlock_resident((uint8_t*) arena + lock_off, locked);
            std::free(arena);
        }
        arena = nullptr;
    };
#if defined(__linux__)
    // #1250: the cached pages of the model files this source maps (the engine read them itself), given back
    auto drop_file_cache = [&]() {
        auto drop = [](const uint8_t* at, uint64_t len, int fd) {
            if (at != nullptr && len > 0) (void) madvise((void*) at, (size_t) len, MADV_DONTNEED);
            if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        };
        if (maps_.empty()) drop(base_, mapped_bytes_, fd_);
        else for (const Map& m : maps_) drop(m.closed ? nullptr : m.base, m.bytes, m.fd);
    };
#endif
    if (bytes > 0) {
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        log_complement_memory("before complement allocation", bytes);
        std::fflush(stderr);
        // #1250: the driver takes page-locked pages in one go and cannot wait for the kernel to reclaim file cache: with
        // the cache of the model files the engine read itself in the way (MemFree low, MemAvailable high) a host was
        // OOM-killed here.  First give those pages back (the engine's own mappings); when what is really free still
        // does not cover the complement, register it in steps, each only while the RAM left stays above the reserve.
        // STRATA_PIN_GUARD=0 pages-locks in one go as before, =2 always registers in steps (a test); STRATA_PIN_RESERVE_GIB
        // is the RAM that must stay above every step (default: the resident headroom, at least 2 GiB)
        pace_reserve = [&] {
            const char* v = std::getenv("STRATA_PIN_RESERVE_GIB");
            return v != nullptr && std::atof(v) > 0 ? (uint64_t) (std::atof(v) * 1073741824.0)
                                                     : std::max<uint64_t>(headroom_bytes, 2ull << 30);
        }();
#if defined(__linux__)
        if (pin) {
            static const int guard = [] {
                const char* v = std::getenv("STRATA_PIN_GUARD");
                return v == nullptr ? 1 : std::atoi(v);
            }();
            uint64_t free_now = 0;
            if (guard == 2) {
                paced = true;
                std::fprintf(stderr, "FileExpertSource: STRATA_PIN_GUARD=2: page-locking the complement in steps\n");
            } else if (guard != 0 && free_memory_bytes(free_now) &&
                       detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve)) {
                drop_file_cache();
                const uint64_t before = free_now;
                if (free_memory_bytes(free_now))
                    std::fprintf(stderr, "FileExpertSource: %.2f GiB really free for a %.2f GiB page-locked complement; "
                                         "the model files' cached pages were released: %.2f GiB free\n",
                                 (double) before / 1073741824.0, (double) bytes / 1073741824.0,
                                 (double) free_now / 1073741824.0);
                paced = detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve);
                if (paced)
                    std::fprintf(stderr, "FileExpertSource: the rest comes from reclaimed cache of other files: "
                                         "page-locking it in steps, as far as the RAM allows (#1250)\n");
            }
        }
#endif
        if (pin && !paced) {
            const cudaError_t allocated = cudaHostAlloc(&arena, (size_t) bytes,
                                                         cudaHostAllocMapped | cudaHostAllocPortable);
            if (allocated == cudaSuccess) {
                void* alias = nullptr;
                const cudaError_t aliased = cudaHostGetDevicePointer(&alias, arena, 0);
                if (aliased == cudaSuccess && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = "page-locked and mapped";
                } else {
                    note = std::string("no device alias (") + cudaGetErrorString(aliased) + ")";
                    (void) cudaGetLastError();
                    (void) cudaFreeHost(arena);
                    arena = nullptr;
                }
            } else {
                // Refused (the driver's page-locked limit): the same bytes in ordinary memory, locked in the working
                // set instead, as the arena does - resident either way, only copied by the CPU instead of by DMA.
                note = std::string("page-locking refused (") + cudaGetErrorString(allocated) + ")";
                (void) cudaGetLastError();
                arena = nullptr;
            }
        }
        if (arena == nullptr) {
            if (!note.empty()) {
                std::fprintf(stderr, "FileExpertSource: %s; trying pageable memory\n", note.c_str());
                log_complement_memory("before pageable allocation", bytes);
                std::fflush(stderr);
            }
            errno = 0;
            if (paced) {   // page-aligned: the steps are registered on page boundaries
#if !defined(_WIN32)
                void* aligned = nullptr;
                const uint64_t page = 4096;
                if (posix_memalign(&aligned, (size_t) page, (size_t) ((bytes + page - 1) / page * page)) == 0) arena = aligned;
#endif
            } else {
#if !defined(_WIN32)
                // STRATA_PIN_SEGS: page-aligned, so its segments are registered on page boundaries (pin_segs_build)
                void* aligned = nullptr;
                if (pin_segs_env && posix_memalign(&aligned, 4096, (size_t) ((bytes + 4095) / 4096 * 4096)) == 0) arena = aligned;
                else
#endif
                arena = std::malloc((size_t) bytes);
            }
            if (arena == nullptr) {
                const int allocation_errno = errno;
                err = "FileExpertSource: pageable resident complement allocation failed (malloc errno " +
                      std::to_string(allocation_errno) + ": " + std::strerror(allocation_errno) + ")";
                if (!note.empty()) err += "; " + note;
                log_complement_memory("after pageable allocation failure", bytes);
                return false;
            }
            if (pin) {
                // CS-T, a RAM budget: its bytes are in profile order, hottest first, so the driver is asked to
                // register the largest prefix it takes (from the cap down in 2 GiB steps).  Those experts can be
                // read by the GPU over PCIe (--pcie-frac) and copied by DMA; only the rest is locked in the working
                // set (the registered prefix is page-locked by the driver already - locking it twice made the next
                // device allocation fail).
                // opt-in (STRATA_PARTIAL_PIN=1): on the RTX 5070 PC the GPU's PCIe share of the misses measured no
                // faster than the CPU computing them (7.30 / 7.44 tok/s with 24 / 16 GiB registered against 7.05-7.74
                // unpinned at a 40 GiB budget), and registering adds startup time and driver memory pressure
                static const bool partial_on = [] {
                    const char* v = std::getenv("STRATA_PARTIAL_PIN");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                // at most STRATA_PARTIAL_PIN_GIB (default 24): registering 30 GiB of a 40 GiB arena left the driver
                // unable to page-lock the prompt path's small buffers afterwards (RTX 5070, WDDM)
                static const uint64_t pin_cap = [] {
                    const char* v = std::getenv("STRATA_PARTIAL_PIN_GIB");
                    return (uint64_t) ((v != nullptr && std::atof(v) > 0 ? std::atof(v) : 24.0) * 1073741824.0);
                }();
                if (paced) {
                    // #1250: the pages are taken in 1 GiB steps by ordinary page faults (which reclaim file cache as
                    // they need to), each only while the RAM available (the cgroup's room included) stays above the
                    // reserve; then the pages that are there are page-locked in ONE registration (nothing is
                    // allocated then, the driver only pins them), so a blob never straddles two registrations.  The
                    // hottest experts come first in the arena: they are the pinned ones; the rest is locked pageable
                    // memory, as when the driver refuses the page-locking.
                    constexpr uint64_t kStep = 1ull << 30, kPage = 4096;
                    uint64_t got = 0;
                    const char* stop = nullptr;
                    while (got < bytes) {
                        const uint64_t step = std::min<uint64_t>(kStep, bytes - got);
                        uint64_t avail_now = 0;
                        if (!available_memory_bytes(avail_now) || !detail::pin_step_fits(avail_now, step, pace_reserve)) {
                            stop = "the RAM left would fall under the reserve";
                            break;
                        }
                        for (uint64_t at = got; at < got + step; at += kPage) ((volatile uint8_t*) arena)[at] = 0;
                        got += step;
                    }
                    // cut at an expert boundary: a blob that runs past the registered range would be refused by a
                    // cudaMemcpyAsync as not page-locked
                    uint64_t w = got;
                    for (size_t i = 0; i < offsets.size() && w < bytes; ++i) {
                        if (offsets[i] == kNoComplement) continue;
                        const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                        if (offsets[i] < got && offsets[i] + b > got) { w = offsets[i]; break; }
                    }
                    if (w > 0) {
                        if (cudaHostRegister(arena, (size_t) w, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                            cudaSuccess) {
                            void* alias = nullptr;
                            if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                device = (const uint8_t*) alias;
                                partial_pin = w;
                            } else {
                                (void) cudaGetLastError();
                                (void) cudaHostUnregister(arena);
                                if (stop == nullptr) stop = "no device alias";
                            }
                        } else {
                            (void) cudaGetLastError();
                            if (stop == nullptr) stop = "the driver refused to page-lock it";
                        }
                    }
                    lock_off = partial_pin;
                    char msg[240];
                    if (stop != nullptr)
                        std::snprintf(msg, sizeof msg, "WARNING: only %.2f of %.2f GiB could be page-locked (%s); the rest is "
                                      "resident but pageable, so its copies to the GPU go through the CPU (#1250)",
                                      (double) partial_pin / 1073741824.0, (double) bytes / 1073741824.0, stop);
                    else
                        std::snprintf(msg, sizeof msg, "%.2f GiB page-locked after taking the pages in steps",
                                      (double) partial_pin / 1073741824.0);
                    note += std::string(note.empty() ? "" : "; ") + msg;
                    if (stop != nullptr) std::fprintf(stderr, "FileExpertSource: %s\n", msg);
                } else if (budget_bytes > 0 && partial_on) {
                    const uint64_t step = 2ull << 30;
                    for (uint64_t want = std::min(bytes, pin_cap); want >= step; want = want > step ? want - step : 0) {
                        // cut at an expert boundary: a blob that started inside the registered range and ran past it
                        // would be taken as page-locked by a cudaMemcpyAsync and refused ("adaptive refill failed")
                        uint64_t w = want;
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (offsets[i] == kNoComplement) continue;
                            const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                            if (offsets[i] < want && offsets[i] + b > want) { w = offsets[i]; break; }
                        }
                        if (w == 0) break;
                        if (cudaHostRegister(arena, (size_t) w, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                            cudaSuccess) {
                            void* alias = nullptr;
                            if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                device = (const uint8_t*) alias;
                                partial_pin = w;
                            } else {
                                (void) cudaGetLastError();
                                (void) cudaHostUnregister(arena);
                            }
                            break;
                        }
                        (void) cudaGetLastError();
                        if (want <= step) break;
                    }
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "%.2f GiB of it registered for the GPU (the hottest)",
                                  (double) partial_pin / 1073741824.0);
                    note += std::string("; ") + msg;
                }
                if (!paced) lock_off = partial_pin;
                // (paced: lock_off was set above)
                const strata::platform::LockResult lr =
                    lock_off < bytes ? strata::platform::lock_resident((uint8_t*) arena + lock_off, bytes - lock_off)
                                     : strata::platform::LockResult{true, 0, ""};
                locked = lr.locked_bytes;
                note += (note.empty() ? "" : "; ") + lr.note;
            }
        }
        host = (const uint8_t*) arena;
    }

    // Copied layer by layer on a few threads: the page faults of the mapped file are the cost, and they overlap.
#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    std::atomic<int64_t> next_layer{0}, layers_done{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    auto worker = [&]() {
        for (;;) {
            const int64_t layer = next_layer.fetch_add(1);
            if (layer >= n_layers_ || failed.load()) return;
            const uint64_t blob_bytes = layer_blob_bytes_[(size_t) layer];
            std::vector<Fill> batch;   // #286, unbuffered: 32 blobs' reads in flight at once, merged where near
            auto flush = [&]() {
                if (batch.empty()) return true;
                bool ok = read_direct(batch.data(), batch.size());
                for (size_t i = 0; !ok && i < batch.size(); ++i)
                    if (!copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                copied.fetch_add(blob_bytes * (uint64_t) batch.size());
                batch.clear();
                return true;
            };
            if (direct_.empty()) {   // mapped reads: ask for the layer's blobs before copying them
                std::vector<std::pair<int32_t, int32_t>> ahead;
                for (int64_t expert = 0; expert < n_expert_; ++expert)
                    if (offsets[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != kNoComplement)
                        ahead.emplace_back((int32_t) layer, (int32_t) expert);
                (void) advise_pairs(ahead.data(), (int64_t) ahead.size());
            }
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t offset = offsets[index];
                if (offset == kNoComplement) continue;
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                uint8_t* dst = (uint8_t*) host + (size_t) offset;
                if (!direct_.empty()) {
                    batch.push_back({0, layer, expert, dst});
                    if (batch.size() == 32 && !flush()) {
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                if (!copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                copied.fetch_add(blob_bytes);
            }
            if (!flush()) {
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
#if !defined(_WIN32)
            if (role_ptr_.empty()) {   // experts.bin; the GGUF in place leaves its pages to the OS
            const uint64_t layer_offset = layer_offsets_[(size_t) layer];
            const uint64_t layer_bytes = blob_bytes * (uint64_t) n_expert_;
            const uint64_t layer_end = layer_offset + layer_bytes;
            const uint64_t page = (uint64_t) page_size;
            const uint64_t advice_start = layer_offset - layer_offset % page;
            const uint64_t end_remainder = layer_end % page;
            const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
            const uint64_t advice_end = extra > mapped_bytes_ - layer_end ? mapped_bytes_ : layer_end + extra;
            if (advice_end > advice_start &&
                madvise((void*) (base_ + (size_t) advice_start), (size_t) (advice_end - advice_start), MADV_DONTNEED) != 0) {
                fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                return;
            }
#if !defined(__APPLE__)   // macOS has no posix_fadvise; the madvise above already released the mapping
            if (posix_fadvise(fd_, (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                return;
            }
#endif
            }
#endif
            const int64_t done = layers_done.fetch_add(1) + 1;
            if (done % 8 == 0 || done == n_layers_)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers_, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers_));
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    std::fflush(stderr);
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }
#if defined(_WIN32)
    // The mapped pages this process touched (the GPU cache's fill and this copy) leave its working set for the
    // standby list: VirtualUnlock on pages that are not locked does exactly that (it then reports ERROR_NOT_LOCKED).
    // Not with the view closed (begin_startup_unbuffered): its range may hold other memory by now.
    if (maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
    for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
    if (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr && host != nullptr && bytes > 0) {
        // tests: the copy's checksum (FNV-1a of each 1 GiB piece on its own thread, then of those), any reader
        constexpr uint64_t kPiece = 1ull << 30;
        const size_t pieces = (size_t) ((bytes + kPiece - 1) / kPiece);
        std::vector<uint64_t> ph(pieces, 0);
        std::atomic<size_t> next_piece{0};
        auto hash_work = [&] {
            for (size_t i; (i = next_piece.fetch_add(1)) < pieces;)
                ph[i] = fnv1a64(host + (size_t) (i * kPiece), std::min<uint64_t>(kPiece, bytes - i * kPiece));
        };
        std::vector<std::thread> hth;
        for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
        hash_work();
        for (auto& t : hth) t.join();
        uint64_t h = fnv1a64((const uint8_t*) offsets.data(), (uint64_t) (offsets.size() * sizeof(uint64_t)));
        h = fnv1a64((const uint8_t*) ph.data(), (uint64_t) (ph.size() * sizeof(uint64_t)), h);
        std::fprintf(stderr, "FileExpertSource: cache complement checksum %016llx (%.2f GiB, its offsets included)\n",
                     (unsigned long long) h, (double) bytes / 1073741824.0);
    }

    complement_arena_ = arena;
    complement_host_ = host;
    complement_device_ = device;
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = (pinned_ok || partial_pin > 0) && bytes > 0;
    complement_pin_limit_ = pinned_ok ? bytes : partial_pin;
    complement_registered_ = !pinned_ok && partial_pin > 0;
    // a paced registration that covers the whole arena is as good as a cudaHostAlloc'd one
    complement_partial_ = complement_registered_ && !(paced && partial_pin >= bytes);
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
    complement_lent_slots_ = lend ? n_slots - keep_from : budget_lent;   // a budget keeps its own tail of the region
    complement_lent_slots_ += stage_lent;   // and the split stages' regions: pairs the copy kept of them
    // STRATA_ROUTE_RAM_FLOOR: the table must exist before the complement is ready (the verifier may allocate it only later), so it is
    // allocated here too; allocation is idempotent
    if (strata::kernels::route_ram_floor_on()) strata::kernels::route_cheap_alloc((size_t) n_layers_ * (size_t) n_expert_);
    refresh_cheap();
    // STRATA_PIN_SEGS: only the pageable RAM tier (no pinned, registered or paced arena); the pages stay where they are
    if (pin_segs_env && !pin && !pinned_ok && partial_pin == 0 && bytes > 0) {
        // STRATA_PIN_RESERVE_AUTO (on by default; =0 returns to the headroom rule's reserve; an explicit STRATA_PIN_RESERVE_GIB wins): the RAM that must be left to page-lock a segment is what registering ONE segment can need - the pages
        // already hold their experts, so locking takes no RAM of its own, only what the kernel moves to make them lockable, at most the segment (1 GiB) - plus the kernel's own reserve
        // (vm.min_free_kbytes, read from the system), not the headroom rule's 2 GiB.  Measured 21 Nov (31 GB host, tier sized to leave a few GiB): the pin is a knife-edge at 2 GiB - a start whose
        // available RAM landed just under it left the whole tier pageable (the PCIe lane dead, CPU-served entries per token 100 against 35 pinned) while its neighbour pinned all 16.6 GiB.
        uint64_t seg_reserve = pace_reserve;
        static const bool pin_auto = [] { const char* v = std::getenv("STRATA_PIN_RESERVE_AUTO"); return v == nullptr || v[0] == '\0' || std::atoi(v) != 0; }();
        if (pin_auto && std::getenv("STRATA_PIN_RESERVE_GIB") == nullptr) {
            uint64_t min_free = 0;
            {
                std::ifstream mf("/proc/sys/vm/min_free_kbytes");
                unsigned long long kb = 0;
                if (mf >> kb) min_free = (uint64_t) kb * 1024ull;
            }
            seg_reserve = std::min<uint64_t>(pace_reserve, (1ull << 30) + min_free);
            std::fprintf(stderr, "FileExpertSource: STRATA_PIN_RESERVE_AUTO: the pin's reserve is one segment (1 GiB) plus the kernel's min_free (%.2f GiB) = %.2f GiB, not the headroom rule's %.2f GiB\n",
                         (double) min_free / 1073741824.0, (double) seg_reserve / 1073741824.0, (double) pace_reserve / 1073741824.0);
        }
        pin_segs_build(bytes, seg_reserve);
    }
    complement_ready_ = true;
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s\n",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;   // 0: no lend region at all
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) (lend ? n_slots - keep_from : budget_lent), (long long) lendable_all,
                     (lend ? n_slots - keep_from : budget_lent) < lendable_all
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && (lend ? n_slots - keep_from : budget_lent) < lendable_all) {
        // #1389: below full coverage the uncovered experts are read from the pack during a long prompt (a 74K prompt
        // routes through nearly all experts, so the misses repeat). The reporter measured 18% uncovered = -26% prompt
        // speed on a gfx1100; short prompts barely touch them. A warning, not a refusal.
        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) (lend ? n_slots - keep_from : budget_lent);
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts from the pack "
                             "during a long prompt; expect a slower prompt read on 50K+ token prompts (one measurement: 18%% uncovered "
                             "cost 26%%). %s and restart; the line above should read N of N.\n", missing, lendable,
                     100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM or lower STRATA_RESIDENT_HEADROOM_GIB (now the RAM left free at start)"
                          : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep "
                             "their experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    // the warm never asks for an expert the copy holds: a split's stage regions were added after the budget's filter above
    warm_order.erase(std::remove_if(warm_order.begin(), warm_order.end(),
                                    [&](const std::pair<int32_t, int32_t>& pr) {
                                        return complement_offsets_[(size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second] !=
                                               kNoComplement;
                                    }),
                     warm_order.end());
    if (budget_auto_ && !warm_order.empty()) {
        // --resident-budget-gib auto: the warm was sized before the complement took its bytes, so it gets what is left now
        warm_note.clear();
        warm_bytes = pagecache_warm_bytes(warm_reserve_, &warm_note);
        if (warm_bytes == 0) warm_order.clear();
    }
    if (!warm_order.empty()) {
        if (!warm_note.empty())
            std::fprintf(stderr, "FileExpertSource: page-cache warm starts, up to %.2f GiB%s\n",
                         (double) warm_bytes / 1073741824.0, warm_note.c_str());
        start_pagecache_warm(warm_order, warm_bytes);
    }
    return true;
}

// STRATA_ROUTE_RAM_FLOOR: the router's copy of the RAM tier.  An expert is in the tier exactly when it has a place (complement_offsets_; the
// exchange ownership table once STRATA_EXCHANGE_ROTATE has moved it).  The router reads each byte at every decode launch (a non-resident rank 0-1
// pick in the tier stays exact: no SSD fetch, 26% of decode time on 20 Oct), so every change of the tier writes its byte here.
bool FileExpertSource::ram_tier(size_t i) const {
    if (exchange_storage_.active()) return exchange_storage_.resident(i).host != nullptr;
    return i < complement_offsets_.size() && complement_offsets_[i] != kNoComplement;
}
void FileExpertSource::set_cheap(size_t i, bool v) {
    uint8_t* t = strata::kernels::route_cheap_host();
    if (t != nullptr) t[i] = v ? 1 : 0;   // the table is n_layers * n_expert, as complement_offsets_
}
void FileExpertSource::refresh_cheap() {
    if (strata::kernels::route_cheap_host() == nullptr) return;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) set_cheap(i, ram_tier(i));
}

const uint8_t* FileExpertSource::resident_blob(size_t index) const {
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host;
    return detail::cache_complement_blob_or_fallback(index, complement_offsets_, complement_host_, nullptr);
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return resident_blob(index) != nullptr;
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err, int64_t bounce) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    if (exchange_storage_.active()) {
        err = "FileExpertSource: reserve maximum exchange capacity before enabling rotation";
        return false; // the original exchange allocation can now contain live resident experts
    }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    if ((uint64_t)n > std::numeric_limits<size_t>::max() / blob) {
        err = "FileExpertSource: exchange allocation size overflow"; return false;
    }
    const char* rotate_env = std::getenv("STRATA_EXCHANGE_ROTATE");
    const bool requested = rotate_env && std::strcmp(rotate_env, "1") == 0;
    // layers of several block sizes (a GGUF's mixed i-quants): spares of every size, see ExchangeStorage
    bounce = std::max<int64_t>(0, std::min(bounce, n));
    const uint64_t rotate_total = detail::ExchangeStorage::exchange_bytes_needed(layer_blob_bytes_, (size_t) n, (size_t) bounce);
    const bool eligible = requested && rotate_total != 0 && rotate_total <= std::numeric_limits<size_t>::max() &&
                          complement_pinned_ && !complement_partial_ &&
                          complement_host_ && complement_device_ && complement_bytes_ > 0;
    const size_t total = eligible ? (size_t) rotate_total : (size_t) n * (size_t) blob;
    void* p = nullptr;
    if (cudaHostAlloc(&p, total, eligible ? cudaHostAllocMapped : cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    if (requested) {
        std::string reason = "requires a fully mapped/pinned RAM complement";
        void* device = nullptr;
        if (eligible && xstage_pinned_ && cudaHostGetDevicePointer(&device, p, 0) == cudaSuccess && device) {
            try {
                std::vector<uint64_t> sizes(complement_offsets_.size(), 0);
                for (size_t i = 0; i < sizes.size(); ++i) {
                    const size_t layer = n_expert_ > 0 ? i / (size_t) n_expert_ : 0;
                    sizes[i] = layer < layer_blob_bytes_.size() ? layer_blob_bytes_[layer] : 0;
                }
                if (exchange_storage_.initialize_sized(complement_offsets_, sizes, (uint8_t*)complement_host_, complement_device_,
                        complement_bytes_, xstage_, (const uint8_t*)device, (uint64_t)total, (size_t)n, (size_t)bounce, reason)) {
                    refresh_cheap();   // STRATA_ROUTE_RAM_FLOOR: from here the ownership table is the tier
                    std::fprintf(stderr, "FileExpertSource: exchange buffer rotation enabled: %lld buffers in %zu block sizes "
                                         "(largest %llu bytes, %.2f GiB page-locked); no host commit memcpy\n",
                                 (long long)n, exchange_storage_.block_sizes(), (unsigned long long)blob,
                                 (double)total / 1073741824.0);
                }
            } catch (const std::bad_alloc&) { reason = "buffer metadata allocation failed"; }
        } else if (eligible) {
            (void) cudaGetLastError();
            reason = "exchange buffers could not be pinned and mapped";
        }
        if (!exchange_storage_.active())
            std::fprintf(stderr, "FileExpertSource: exchange rotation unavailable; retaining copy path: %s\n", reason.c_str());
    }
    return true;
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q, int64_t layer) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    if (exchange_storage_.active())
        return layer >= 0 && layer < n_layers_ ? exchange_storage_.spare((size_t)q, (size_t)layer_blob_bytes_[(size_t)layer]).host
                                             : exchange_storage_.spare((size_t)q).host;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (out < 0 || out >= n_expert_ || !has_resident(layer, in) || has_resident(layer, out) ||
        exchange_buffer(q, layer) == nullptr) return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    override_[i_out] = exchange_buffer(q, layer);
    staged_.push_back({i_in, i_out, q, layer_blob_bytes_[(size_t) layer]});
    return true;
}

bool FileExpertSource::soft_commit_exchanges() {
    if (staged_.empty()) return true;
    if (exchange_storage_.active() || !xstage_pinned_ || xstage_ == nullptr || !complement_pinned_ || complement_device_ == nullptr)
        return false;
    if (xstage_dev_ == nullptr) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, xstage_, 0) != cudaSuccess || d == nullptr) { (void) cudaGetLastError(); return false; }
        xstage_dev_ = (const uint8_t*) d;
    }
    if (soft_in_.empty()) soft_in_.assign((size_t) blobs_, SIZE_MAX);
    for (const Exchange& x : staged_) soft_in_[x.out] = x.in;
    return true;
}

void FileExpertSource::fs_hold_staged(bool hold) {
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs == nullptr || n_expert_ <= 0) return;
    for (const Exchange& x : staged_)
        for (const size_t i : {x.in, x.out}) {
            const int64_t layer = (int64_t) (i / (size_t) n_expert_);
            const int32_t expert = (int32_t) (i % (size_t) n_expert_);
            if (hold) fs->hold(layer, expert);
            else fs->unhold(layer, expert);
        }
}

int64_t FileExpertSource::commit_exchanges() {
    int64_t n = 0;
    fs_hold_staged(true);   // #2134: both experts' bytes move (in's place takes out's bytes, out leaves its buffer)
    for (const Exchange& x : staged_)
        if (!soft_in_.empty()) soft_in_[x.out] = SIZE_MAX;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {
            if (!exchange_storage_.commit(x.in, x.out, (size_t)x.q, src, (size_t)x.bytes)) {
                // Admitting the GPU swap after a failed RAM ownership update would lose an expert.
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            sync_cheap(x.in);   // STRATA_ROUTE_RAM_FLOOR: ownership moved
            sync_cheap(x.out);
            override_[x.out] = nullptr;
            continue;
        }
        const uint64_t at = complement_offsets_[x.in];
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr) {
            std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) x.bytes);
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) {
                ++n;
                sync_cheap(x.in);
                sync_cheap(x.out);
            }
        }
        override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

bool FileExpertSource::replace_resident(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = layer_blob_bytes_[(size_t) layer];
    if (at == kNoComplement || complement_offsets_[i_in] != kNoComplement || at > complement_bytes_ ||
        bytes > complement_bytes_ - at) return false;
    // read beside the copy first: a failed read leaves `out` where it was
    if (ram_adapt_buf_.size() < (size_t) bytes) ram_adapt_buf_.resize((size_t) bytes);
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, in, ram_adapt_buf_.data())) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    // #2134: a Foresight slot may be copying out of `out`'s place right now; it is dropped (never served) before the place is rewritten
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) out);
    std::memcpy((uint8_t*) complement_host_ + (size_t) at, ram_adapt_buf_.data(), (size_t) bytes);
    const bool moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
    if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    sync_cheap(i_in);   // STRATA_ROUTE_RAM_FLOOR
    sync_cheap(i_out);
    if (!moved) return false;
    // `out`'s place now holds `in`: a stale promo flag on `out` would count a later demand read as a promotion hit
    if (promo_flag_ != nullptr) promo_flag_[i_out].store(0, std::memory_order_relaxed);
    ++ram_adapts_;
    return true;
}

void FileExpertSource::ram_places(int64_t& held, int64_t& free_places) const {
    held = 0;
    free_places = 0;
    for (const uint64_t at : complement_offsets_)
        if (at != kNoComplement) ++held;
    std::lock_guard<std::mutex> lk(tier_mu_);
    for (const std::vector<uint64_t>& v : complement_free_) free_places += (int64_t) v.size();
}

void FileExpertSource::commit_copies() {
    fs_hold_staged(true);   // #2134: held until commit_flip has pointed `out` at its new place
    if (exchange_storage_.active()) return;   // STRATA_EXCHANGE_ROTATE: ownership moves in commit_flip, nothing to copy
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_.empty() ? nullptr : override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr)
            std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) x.bytes);
    }
}

int64_t FileExpertSource::commit_flip() {
    int64_t n = 0;
    fs_hold_staged(true);   // (already held by commit_copies; idempotent)
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {   // STRATA_EXCHANGE_ROTATE: the same ownership transfer as commit_exchanges
            if (!exchange_storage_.commit(x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            sync_cheap(x.in);   // STRATA_ROUTE_RAM_FLOOR: ownership moved
            sync_cheap(x.out);
            override_[x.out] = nullptr;
            continue;
        }
        const uint64_t at = complement_offsets_[x.in];
        // the same test as commit_copies: an exchange whose bytes were copied is the one that flips
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr && detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) {
            ++n;
            sync_cheap(x.in);
            sync_cheap(x.out);
        }
        override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

int64_t FileExpertSource::coldest_resident_expert(int64_t layer, const std::vector<float>& usage,
                                                 const std::vector<char>& busy) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || layer >= n_layers_) return -1;
    int64_t best = -1;
    float best_u = 0.0f;
    bool best_m = false;
    for (int64_t e = 0; e < n_expert_; ++e) {
        const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) continue;   // not RAM-held
        if (!override_.empty() && override_[i] != nullptr) continue;                                  // read from an exchange buffer
        if (i < busy.size() && busy[i]) continue;                                                     // on the GPU, or a swap's `in`
        bool staged_in = false;
        for (const Exchange& x : staged_) staged_in = staged_in || x.in == i;
        if (staged_in) continue;
        float u = i < usage.size() ? usage[i] : 0.0f;
        if (keep_bias_ != nullptr && i < keep_bias_->size()) u *= (*keep_bias_)[i];   // STRATA_STANDIN_BALANCE: the eviction factor
        // STRATA_MASK: a masked expert is the victim before any unmasked one; within a kind, the least usage x factor goes
        const bool m = masked_low(i);
        if (best < 0 || (m && !best_m) || (m == best_m && u < best_u)) {
            best = e;
            best_u = u;
            best_m = m;
        }
    }
    return best;
}

bool FileExpertSource::take_resident_place(int64_t layer, int64_t out, const std::vector<float>& usage,
                                           const std::vector<char>& busy, const uint8_t* bytes) {
    // the victim goes only to a hotter expert: its usage must be below `out`'s (usage is flat-indexed)
    float limit = std::numeric_limits<float>::infinity();
    if (layer >= 0 && layer < n_layers_ && out >= 0 && out < n_expert_) {
        const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
        if (i_out < usage.size()) limit = usage[i_out];
    }
    return place_expert(layer, out, usage, busy, bytes, /*allow_victim=*/true, limit, nullptr);
}

bool FileExpertSource::place_expert(int64_t layer, int64_t out, const std::vector<float>& usage, const std::vector<char>& busy,
                                    const uint8_t* bytes, bool allow_victim, float victim_limit, int64_t* victim_out) {
    if (victim_out != nullptr) *victim_out = -1;
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() || bytes == nullptr ||
        layer < 0 || layer >= n_layers_ || out < 0 || out >= n_expert_) return false;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_out >= complement_offsets_.size() || complement_offsets_[i_out] != kNoComplement) return false;   // already held
    // a place release_resident_place gave up in this layer is free: it takes the expert with no victim given up
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        if ((size_t) layer < complement_free_.size() && !complement_free_[(size_t) layer].empty()) {
            const uint64_t at = complement_free_[(size_t) layer].back(), n = layer_blob_bytes_[(size_t) layer];
            if (at <= complement_bytes_ && n <= complement_bytes_ - at) {
                std::memcpy((uint8_t*) complement_host_ + (size_t) at, bytes, (size_t) n);
                complement_free_[(size_t) layer].pop_back();
                complement_offsets_[i_out] = at;
                sync_cheap(i_out);   // STRATA_ROUTE_RAM_FLOOR
                return true;
            }
        }
    }
    if (!allow_victim) return false;
    const int64_t victim = coldest_resident_expert(layer, usage, busy);
    if (victim < 0) return false;
    const size_t i_v = (size_t) layer * (size_t) n_expert_ + (size_t) victim;
    if (i_v < usage.size() && usage[i_v] >= victim_limit) return false;
    const uint64_t at = complement_offsets_[i_v], n = layer_blob_bytes_[(size_t) layer];
    if (at > complement_bytes_ || n > complement_bytes_ - at) return false;   // every check before the copy overwrites the victim
    // #2134: a Foresight slot may be copying out of the victim's place right now; it is dropped before the place is rewritten
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) victim);
    std::memcpy((uint8_t*) complement_host_ + (size_t) at, bytes, (size_t) n);
    const bool moved = detail::exchange_cache_complement(complement_offsets_, i_v, i_out);
    if (fs != nullptr) fs->unhold(layer, (int32_t) victim);
    sync_cheap(i_v);   // STRATA_ROUTE_RAM_FLOOR
    sync_cheap(i_out);
    if (moved && victim_out != nullptr) *victim_out = victim;
    // the victim's place now holds `out`: a stale promo flag on the victim would count a later demand read as a promotion hit
    if (moved && promo_flag_ != nullptr) promo_flag_[i_v].store(0, std::memory_order_relaxed);
    return moved;
}

// ---- STRATA_LOOKAHEAD_PROMOTE ----------------------------------------------------------------------------------------------
// Queued promotions are bounded: a burst of predictions past this many drops the newest (the next window's predictions
// replace them).  The buffers come back through promo_spare_ and are reused.
static constexpr size_t kPromoQueueMax = 32;

// STRATA_PCIE_STATS=1 (opt-in): the promotion funnel, printed with the PCIe share's line - where a file-tier miss's chance of a RAM place is lost
static std::atomic<uint64_t> pf_released{0}, pf_published{0};                              // places given up for starved layers, promotions published
static std::atomic<uint64_t> pf_rk_read[3], pf_rk_skip[3];   // STRATA_PCIE_STATS: the plan's missed experts by best rank (0-2, 3-6, 7-9): read / skipped
static std::atomic<uint64_t> pf_jb_us[4], pf_jb_n[4];   // the CPU lane's `jobs` phase (c2 -> c3) per layer call, bucketed by that call's file-tier misses (0, 1, 2, 3+)
static bool pf_funnel_on() { static const bool on = [] { const char* v = std::getenv("STRATA_PCIE_STATS"); return v != nullptr && v[0] == '1'; }(); return on; }

void FileExpertSource::set_lookahead_promote(bool on, const std::vector<float>* usage) {
    if (on && promo_flag_ == nullptr && n_layers_ > 0 && n_expert_ > 0) {   // allocated before any io worker can see promo_on_
        const size_t n = (size_t) (n_layers_ * n_expert_);
        promo_busy_.assign(n, 0);
        promo_flag_.reset(new std::atomic<uint8_t>[n]());
        promo_starved_.reset(new std::atomic<int>[(size_t) n_layers_]());
    }
    promo_usage_.store(usage, std::memory_order_release);
    promo_on_.store(on && promo_flag_ != nullptr, std::memory_order_release);
}

bool FileExpertSource::promotions_pending() const {
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        if (!promo_q_.empty()) return true;
    }
    if (promo_starved_ == nullptr) return false;
    for (int64_t l = 0; l < n_layers_; ++l)
        if (promo_starved_[(size_t) l].load(std::memory_order_relaxed) > 0) return true;
    return false;
}

bool FileExpertSource::promote_wanted(int64_t layer, int64_t expert) const {
    if (!promo_on_.load(std::memory_order_acquire) || !io_overlay_active() || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return false;
    {   // a place of the layer that release_resident_place gave up
        std::lock_guard<std::mutex> lk(tier_mu_);
        if ((size_t) layer < complement_free_.size() && !complement_free_[(size_t) layer].empty()) return true;
    }
    // else a victim: a RAM-held expert of the layer, not read from an exchange buffer, with usage below 1.0 (decayed to
    // near-unused: the adaptive tier's usage decays x0.7 per window).  Racy reads of the offsets and the usage (heuristic).
    const std::vector<float>* u = promo_usage_.load(std::memory_order_acquire);
    if (u == nullptr || u->empty()) return false;
    for (int64_t e = 0; e < n_expert_; ++e) {
        const size_t j = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (j >= complement_offsets_.size() || complement_offsets_[j] == kNoComplement) continue;
        if (!override_.empty() && override_[j] != nullptr) continue;
        if (j < u->size() && (*u)[j] < 1.0f) return true;
    }
    return false;
}

void FileExpertSource::promote_read(int64_t layer, int64_t expert) {
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t n = layer_blob_bytes_[(size_t) layer];
    std::vector<uint8_t> buf;
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        if (promo_busy_[i] || promo_q_.size() >= kPromoQueueMax) return;   // queued or being read, or the queue is full
        promo_busy_[i] = 1;
        if (!promo_spare_.empty()) {
            buf = std::move(promo_spare_.back());
            promo_spare_.pop_back();
        }
    }
    // a free place of the layer, taken here (complement_free_ is under tier_mu_: no other thread can take the same place).
    // Nothing is published, so no reader can name it.  An exchange rotation owns the copy: no promotions then.
    if (exchange_storage_.active() || complement_host_ == nullptr) {
        std::lock_guard<std::mutex> lk(promo_mu_);
        promo_busy_[i] = 0;
        promo_spare_.push_back(std::move(buf));
        return;
    }
    uint64_t at = 0;
    bool have = false, paused = false;
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        // give_back_ram releases places and then madvise's them: a place taken in between would be zeroed under the copy
        paused = promo_pause_.load();
        if (!paused && (size_t) layer < complement_free_.size() && !complement_free_[(size_t) layer].empty()) {
            const uint64_t a = complement_free_[(size_t) layer].back();
            if (a <= complement_bytes_ && n <= complement_bytes_ - a) {
                at = a;
                have = true;
                complement_free_[(size_t) layer].pop_back();
            }
        }
    }
    if (!have) {   // wanted, no place: counted for publish_promotions to make one, and nothing is read now
        // not while give_back_ram is releasing places: that is no shortage, and a starved count would make publish_promotions
        // release the tier's coldest experts one window later, undoing the give-back
        if (!paused) {
            promo_skips_.fetch_add(1, std::memory_order_relaxed);
            promo_starved_[(size_t) layer].fetch_add(1, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(promo_mu_);
        promo_busy_[i] = 0;
        promo_spare_.push_back(std::move(buf));
        return;
    }
    // read straight into the place (taken above; nothing names it until publish_promotions): copy_from_files reads O_DIRECT into
    // its own aligned staging buffer and copies out, so the place needs no alignment.  The place is written before the entry
    // is queued under promo_mu_ (publish_promotions takes the queue under the same mutex, so it orders this write)
    const bool ok = copy_from_files(layer, expert, (uint8_t*) complement_host_ + (size_t) at);
    io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
    if (ok) {
        file_read_bytes_.fetch_add(n, std::memory_order_relaxed);
    } else {
        std::lock_guard<std::mutex> lk(tier_mu_);   // the read failed: the place is free again
        complement_free_[(size_t) layer].push_back(at);
    }
    std::lock_guard<std::mutex> lk(promo_mu_);
    if (ok) promo_q_.push_back(Promo{layer, expert, at});   // promo_busy_ stays set until publish_promotions takes it
    else promo_busy_[i] = 0;
    promo_spare_.push_back(std::move(buf));
}

// ---- STRATA_CONV_FILL ------------------------------------------------------------------------------------------------------
// The conversation's experts (generate.cpp) go into the RAM tier before its decode starts: one background thread walks the
// candidates in order and calls promote_read on each, the io workers' own promotion.  promote_read takes a free place (or
// counts the layer as starved, and publish_promotions releases up to 4 cold experts of that layer per window); nothing else
// is evicted here.  promo_mu_ and tier_mu_ guard its state, the same as for the io workers.
bool FileExpertSource::in_ram_tier(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    return ram_tier((size_t) (layer * n_expert_ + expert));
}

bool FileExpertSource::promo_queue_full() const {
    std::lock_guard<std::mutex> lk(promo_mu_);
    return promo_q_.size() >= kPromoQueueMax;
}

void FileExpertSource::conv_fill_stop() {
    conv_stop_.store(true, std::memory_order_release);
    if (conv_th_.joinable()) conv_th_.join();
}

void FileExpertSource::conv_fill(std::vector<std::pair<int64_t, int64_t>> list) {
    conv_fill_stop();
    conv_stop_.store(false, std::memory_order_release);
    conv_fill_queued_.store((int64_t) list.size());
    conv_fill_done_.store(0);
    if (list.empty() || !promo_on_.load(std::memory_order_acquire)) return;
    conv_th_ = std::thread([this, list = std::move(list)]() { conv_fill_run(list); });
}

void FileExpertSource::conv_fill_run(std::vector<std::pair<int64_t, int64_t>> list) {
    constexpr int kConvRetriesMax = 2000;
    int64_t done = 0;
    for (const auto& [layer, expert] : list) {
        if (conv_stop_.load(std::memory_order_acquire)) break;
        bool give_up = false;
        for (int retries = 0; promo_queue_full(); ++retries) {   // the queue is full: the same candidate again, later
            if (retries >= kConvRetriesMax || conv_stop_.load(std::memory_order_acquire)) { give_up = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (give_up) break;
        if (!promote_wanted(layer, expert)) continue;
        promote_read(layer, expert);
        // a place was taken and the entry queued: promo_busy_ stays set until publish_promotions takes it (a failed or starved
        // read clears it)
        const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        bool queued = false;
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            queued = i < promo_busy_.size() && promo_busy_[i] != 0;
        }
        if (queued) ++done;
    }
    conv_fill_done_.store(done);
    std::fprintf(stderr, "strata serve: conversation fill: %lld of %lld candidates promoted into the RAM tier\n",
                 (long long) done, (long long) conv_fill_queued_.load());
}

// SAFETY (serve thread, between windows): a pool job and the PCIe lane take RAM-tier pointers only inside a decode window, and
// this runs between windows, so no reader is left in a place given back here.  The io thread writes a free place only inside
// a window, and complement_offsets_ names a place only after this publishes it, so no reader can see a place being written.
// The publish is one offset write (the same convention as the exchanges: a plain write on the serve thread, ordered for the
// next window's readers by the window's start); no copy happens on this thread.
uint64_t FileExpertSource::publish_promotions(const std::vector<float>& usage, const std::vector<char>& busy) {
    std::deque<Promo> q;
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        q.swap(promo_q_);
    }
    uint64_t published = 0;
    for (const Promo& p : q) {
        const size_t i = (size_t) p.layer * (size_t) n_expert_ + (size_t) p.expert;
        const bool on_gpu = i < busy.size() && busy[i];   // an expert the GPU holds needs no RAM place
        const bool can = !on_gpu && complement_ready_ && !exchange_storage_.active() && staged_.empty() &&
                         i < complement_offsets_.size() && complement_offsets_[i] == kNoComplement &&
                         (override_.empty() || override_[i] == nullptr);
        if (can) {
            complement_offsets_[i] = p.at;
            sync_cheap(i);   // STRATA_ROUTE_RAM_FLOOR
            {   // back in the tier: no longer one of the experts give_back_ram took (restore_ram_tier's list)
                std::lock_guard<std::mutex> lk(tier_mu_);
                if (i < gave_back_.size()) gave_back_[i] = 0;
            }
            ++published;
            if (pf_funnel_on()) pf_published.fetch_add(1, std::memory_order_relaxed);
            promo_n_.fetch_add(1, std::memory_order_relaxed);
            promo_flag_[i].store(1, std::memory_order_relaxed);
        } else {   // no longer wanted (GPU-held, or RAM-held meanwhile): the place is free again
            std::lock_guard<std::mutex> lk(tier_mu_);
            complement_free_[(size_t) p.layer].push_back(p.at);
        }
        std::lock_guard<std::mutex> lk(promo_mu_);
        promo_busy_[i] = 0;
    }
    // refill: a layer that wanted a place and had none gives up up to 4 of its coldest RAM-held experts (usage below 1.0, not
    // on the GPU, not a promotion not yet used).  release_resident_place only moves the place to complement_free_: no copy.
    if (promo_starved_ != nullptr) {
        for (int64_t l = 0; l < n_layers_; ++l) {
            const int starved = promo_starved_[(size_t) l].exchange(0, std::memory_order_relaxed);
            if (starved <= 0 || usage.empty()) continue;
            // key: (0 masked / 1 not, usage x factor): STRATA_MASK's experts give their places up first
            std::vector<std::pair<std::pair<int, float>, int64_t>> cold;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t j = (size_t) l * (size_t) n_expert_ + (size_t) e;
                if (j >= complement_offsets_.size() || complement_offsets_[j] == kNoComplement) continue;
                if (j < busy.size() && busy[j]) continue;
                if (!override_.empty() && override_[j] != nullptr) continue;
                if (promo_flag_[j].load(std::memory_order_relaxed) != 0) continue;   // a promotion not yet used
                if (j >= usage.size() || usage[j] >= 1.0f) continue;
                const float u = (keep_bias_ != nullptr && j < keep_bias_->size() ? usage[j] * (*keep_bias_)[j] : usage[j]);
                cold.push_back({{masked_low(j) ? 0 : 1, u}, e});
            }
            std::sort(cold.begin(), cold.end());
            int left = std::min(starved, 4);
            for (const auto& [key, e] : cold) {
                (void) key;
                if (left <= 0) break;
                if (!release_resident_place(l, e)) break;   // staged state: nothing more may be given up now
                if (pf_funnel_on()) pf_released.fetch_add(1, std::memory_order_relaxed);
                --left;
            }
        }
    }
    return published;
}

// The transparent huge page size (hpage_pmd_size), read once; 2 MiB when the file is absent or unusable.
static uintptr_t huge_page_bytes() {
    static const uintptr_t v = [] {
        uintptr_t h = (uintptr_t) 2 << 20;
        std::ifstream f("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
        unsigned long long x = 0;
        if (f && (f >> x) && x > 0 && (x & (x - 1)) == 0) h = (uintptr_t) x;
        return h;
    }();
    return v;
}

uint64_t FileExpertSource::give_back_ram(uint64_t bytes, const std::vector<float>& usage) {
#if defined(__linux__)
    last_union_freed_bytes_ = 0;
    if (bytes == 0 || !can_give_back() || n_expert_ <= 0 || n_layers_ <= 0)
        return 0;   // a page-locked arena cannot be madvise'd: its pages are the driver's
    const long page_size = sysconf(_SC_PAGESIZE);
    const uint64_t page = page_size > 0 ? (uint64_t) page_size : 4096;
    // every RAM-held place, coldest first (equal usage: the lower index first)
    std::vector<std::pair<float, size_t>> held, held_promo;
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) continue;
            if (!override_.empty() && override_[i] != nullptr) continue;   // read from an exchange buffer
            const float u = i < usage.size() ? usage[i] : 0.0f;
            // a promotion just read from the drive (promo_flag_ set, not yet routed) is given up after every other place
            if (promo_flag_ != nullptr && promo_flag_[i].load(std::memory_order_relaxed) != 0) held_promo.emplace_back(u, i);
            else held.emplace_back(u, i);
        }
    std::sort(held.begin(), held.end());
    std::sort(held_promo.begin(), held_promo.end());
    // STRATA_PIN_SEGS: the places of unlocked segments (or of none) first, so a give-back unlocks as few segments as it can;
    // each group keeps its order, and the promotions stay last within it
    if (pin_segs_on_) {
        auto unlocked = [&](const std::pair<float, size_t>& p) {
            const PinSeg* s = seg_of(complement_offsets_[p.second], layer_blob_bytes_[p.second / (size_t) n_expert_]);
            return s == nullptr || !s->reg;
        };
        // the locked places (in each group) by segment: the segments' total usage coldest first, then each segment's places
        // coldest first, so the loop drains one segment before it unlocks the next
        auto by_segment = [&](std::vector<std::pair<float, size_t>>& v) {
            const auto split = std::stable_partition(v.begin(), v.end(), unlocked);
            std::vector<double> seg_use(pin_segs_.size(), 0.0);
            for (auto it = split; it != v.end(); ++it) {
                const int s = pin_seg_index(complement_offsets_[it->second], layer_blob_bytes_[it->second / (size_t) n_expert_]);
                if (s >= 0) seg_use[(size_t) s] += (double) it->first;
            }
            std::stable_sort(split, v.end(), [&](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                const int sa = pin_seg_index(complement_offsets_[a.second], layer_blob_bytes_[a.second / (size_t) n_expert_]);
                const int sb = pin_seg_index(complement_offsets_[b.second], layer_blob_bytes_[b.second / (size_t) n_expert_]);
                if (sa != sb) {
                    if (seg_use[(size_t) sa] != seg_use[(size_t) sb]) return seg_use[(size_t) sa] < seg_use[(size_t) sb];
                    return sa < sb;
                }
                return a.first < b.first;
            });
        };
        by_segment(held);
        by_segment(held_promo);
    }
    held.insert(held.end(), held_promo.begin(), held_promo.end());
    // the promotions take no free place while places are released and madvise'd here (the io thread checks this under
    // tier_mu_ when it takes one): a place it took between the release and the madvise would be zeroed under its copy
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        promo_pause_.store(true);
    }
    struct Unpause { std::atomic<bool>& p; ~Unpause() { p.store(false); } } unpause{promo_pause_};
    uint64_t given = 0;
    bool synced = false;   // STRATA_PIN_SEGS: the one device sync of this call (before the first unlock)
    for (const auto& [u, i] : held) {
        (void) u;
        if (given >= bytes) break;
        const int64_t layer = (int64_t) (i / (size_t) n_expert_), expert = (int64_t) (i % (size_t) n_expert_);
        const uint64_t at = complement_offsets_[i], n = layer_blob_bytes_[(size_t) layer];
        if (!release_resident_place(layer, expert)) break;   // staged state: nothing more may be given up now
        // STRATA_PIN_SEGS: a place in a page-locked segment is madvise'd only once the segment is unlocked (no DMA from the
        // tier in flight: the serve thread between windows, so the device sync is taken once, here)
        const int seg_i = pin_segs_on_ ? pin_seg_index(at, n) : -1;
        if (seg_i >= 0 && pin_segs_[(size_t) seg_i].reg) {
            if (!synced) {
                (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
                synced = true;
            }
            pin_seg_unregister(pin_segs_[(size_t) seg_i]);
            std::fprintf(stderr, "FileExpertSource: STRATA_PIN_SEGS: segment %d unlocked to give RAM back\n", seg_i);
        }
        // the place's whole pages only: a page shared with a neighbouring place stays mapped
        const uintptr_t lo = (uintptr_t) (complement_host_ + at), hi = lo + (uintptr_t) n;
        const uintptr_t a = (lo + (uintptr_t) page - 1) & ~((uintptr_t) page - 1), b = hi & ~((uintptr_t) page - 1);
        // only a place whose whole pages were given back is PARKED: one whose madvise failed stays free (it still holds its RAM)
        if (b <= a || madvise((void*) a, (size_t) (b - a), MADV_DONTNEED) != 0) continue;
        given += (uint64_t) (b - a);
        // the place is PARKED, not free: place_expert and the look-ahead promotions took freed places straight back, so
        // the tier refilled the RAM just given back within the request (20 Oct: a 0.71 GiB give-back left available
        // RAM unchanged).  Parked only once its madvise succeeded (above).  It is searched from the back
        // (release_resident_place just pushed it there; no assumption that it is the last element).
        {
            std::lock_guard<std::mutex> lk(tier_mu_);
            if (complement_free_.size() < (size_t) n_layers_) complement_free_.resize((size_t) n_layers_);
            if (complement_parked_.size() < (size_t) n_layers_) complement_parked_.resize((size_t) n_layers_);
            std::vector<uint64_t>& fr = complement_free_[(size_t) layer];
            for (size_t k = fr.size(); k-- > 0;) {
                if (fr[k] != at) continue;
                fr.erase(fr.begin() + (std::ptrdiff_t) k);
                complement_parked_[(size_t) layer].push_back(at);
                if (seg_i >= 0) ++pin_segs_[(size_t) seg_i].parked;   // STRATA_PIN_SEGS: unpark_ram counts them back
                // the expert's contents went with the pages: restore_ram_tier reads it back (until it is published again)
                if (gave_back_.size() != (size_t) (n_layers_ * n_expert_)) gave_back_.assign((size_t) (n_layers_ * n_expert_), 0);
                gave_back_[i] = 1;
                break;
            }
        }
    }
    // the union of every PARKED place's byte range (all layers), merged where they overlap or touch.  A place is not
    // huge-page sized: on a THP host a 2 MiB page it only partly covers is queued for a deferred split by the madvise
    // above and stays charged.  A whole huge page inside the union holds parked bytes only, so it is given back whole;
    // the 4 KiB remainder at each end of a merged range is given back as well.  Only parked ranges are read here, under
    // tier_mu_; promo_pause_ (set above) keeps the io thread from taking a place meanwhile.
    std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        for (size_t l = 0; l < complement_parked_.size() && l < layer_blob_bytes_.size(); ++l)
            for (const uint64_t at : complement_parked_[l]) {
                const uintptr_t lo = (uintptr_t) (complement_host_ + at);
                spans.emplace_back(lo, lo + (uintptr_t) layer_blob_bytes_[l]);
            }
    }
    std::sort(spans.begin(), spans.end());
    const uintptr_t huge = huge_page_bytes();
    for (size_t k = 0; k < spans.size();) {
        const uintptr_t lo = spans[k].first;
        uintptr_t hi = spans[k].second;
        size_t m = k + 1;
        for (; m < spans.size() && spans[m].first <= hi; ++m) hi = std::max(hi, spans[m].second);
        k = m;
        const uintptr_t a4 = (lo + page - 1) & ~(page - 1), b4 = hi & ~(page - 1);
        const uintptr_t a2 = (lo + huge - 1) & ~(huge - 1), b2 = hi & ~(huge - 1);
        if (a2 < b2) {
            if (a4 < a2) (void) madvise((void*) a4, (size_t) (a2 - a4), MADV_DONTNEED);
            if (madvise((void*) a2, (size_t) (b2 - a2), MADV_DONTNEED) == 0) last_union_freed_bytes_ += (uint64_t) (b2 - a2);
            if (b2 < b4) (void) madvise((void*) b2, (size_t) (b4 - b2), MADV_DONTNEED);
        } else if (b4 > a4) {
            (void) madvise((void*) a4, (size_t) (b4 - a4), MADV_DONTNEED);
        }
    }
    if (pin_segs_on_) {
        int locked = 0;
        for (const PinSeg& s : pin_segs_) locked += s.reg ? 1 : 0;
        std::fprintf(stderr, "FileExpertSource: STRATA_PIN_SEGS: %d of %zu segments page-locked after the give-back\n",
                     locked, pin_segs_.size());
    }
    return given;
#else
    (void) bytes;
    (void) usage;
    return 0;
#endif
}

uint64_t FileExpertSource::unpark_ram(uint64_t bytes) {
#if defined(__linux__)
    // parked places back to the free lists, one place per layer per round (layer 0 first), so no layer is emptied
    // first; a place moves back whole, its blob size counted, and the loop stops once `bytes` is reached or every
    // list is empty
    uint64_t moved = 0;
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        if (bytes != 0 && !complement_parked_.empty()) {
            if (complement_free_.size() < (size_t) n_layers_) complement_free_.resize((size_t) n_layers_);
            for (bool any = true; any && moved < bytes;) {
                any = false;
                for (int64_t l = 0; l < n_layers_ && moved < bytes; ++l) {
                    if ((size_t) l >= complement_parked_.size() || complement_parked_[(size_t) l].empty()) continue;
                    const uint64_t at = complement_parked_[(size_t) l].back();
                    complement_free_[(size_t) l].push_back(at);
                    complement_parked_[(size_t) l].pop_back();
                    if (pin_segs_on_) {   // STRATA_PIN_SEGS: one parked place fewer in its segment
                        const int s = pin_seg_index(at, layer_blob_bytes_[(size_t) l]);
                        if (s >= 0 && pin_segs_[(size_t) s].parked > 0) --pin_segs_[(size_t) s].parked;
                    }
                    moved += layer_blob_bytes_[(size_t) l];
                    any = true;
                }
            }
        }
    }
    // STRATA_PIN_SEGS: a segment with no place parked is page-locked again.  A page written while cudaHostRegister runs on it
    // is corrupted (pinned.hpp), and an io worker's promotion writes into a free place it took: so no new place is taken
    // while the segments are registered (promo_pause_), and none may be busy (promo_busy_ is set from the take until the
    // publish).  Otherwise the segments wait for the next call; a registration the driver refuses leaves it pageable.
    if (pin_segs_on_) {
        bool want = false;
        for (const PinSeg& s : pin_segs_) want = want || (!s.reg && s.parked == 0);
        if (want) {
            {
                std::lock_guard<std::mutex> lk(tier_mu_);
                promo_pause_.store(true);
            }
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(promo_mu_);
                for (const char b : promo_busy_) busy = busy || b != 0;
            }
            if (!busy) {
                for (size_t k = 0; k < pin_segs_.size(); ++k) {
                    PinSeg& s = pin_segs_[k];
                    if (s.reg || s.parked != 0 || !pin_seg_register(s)) continue;
                    std::fprintf(stderr, "FileExpertSource: STRATA_PIN_SEGS: segment %zu page-locked again\n", k);
                }
            }
            promo_pause_.store(false);
        }
    }
    return moved;
#else
    (void) bytes;
    return 0;
#endif
}

// ---- restore_ram_tier --------------------------------------------------------------------------------------------------
// give_back_ram takes a prompt's RAM from the tier by madvise(MADV_DONTNEED) on the coldest places: the experts' contents
// go with the pages (the arena is anonymous memory), and the parked places come back empty.  Nothing refilled them: a
// place only fills through a look-ahead promotion of an expert that the decode predicts, so the tier lost one prompt's
// worth of experts for every prompt (the next prompt gave back the next coldest, and so on).  The restore reads the
// given-back experts back once the request is over, while RAM stays above the floor plus margin plus band (the caller's
// budget), and stops at the next request (restore_stop).

uint64_t FileExpertSource::given_back_bytes() const {
    std::lock_guard<std::mutex> lk(tier_mu_);
    uint64_t total = 0;
    const size_t n = gave_back_.size() < complement_offsets_.size() ? gave_back_.size() : complement_offsets_.size();
    for (size_t i = 0; i < n; ++i) {
        if (gave_back_[i] == 0 || complement_offsets_[i] != kNoComplement) continue;   // back in the tier already
        const size_t layer = i / (size_t) n_expert_;
        if (layer < layer_blob_bytes_.size()) total += layer_blob_bytes_[layer];
    }
    return total;
}

void FileExpertSource::restore_ram_tier(uint64_t bytes, const std::vector<float>& usage, const std::vector<char>& busy) {
    conv_fill_stop();   // one thread at a time: a conv_fill still running (it shares conv_th_) stops first
    if (bytes == 0 || !complement_ready_ || complement_host_ == nullptr || promo_flag_ == nullptr ||
        exchange_storage_.active() || given_back_bytes() == 0)
        return;   // no promotion state (the look-ahead promotion was never on), or nothing given back
    // 1. the parked places back to the free lists, on THIS thread: unpark_ram page-locks a segment again (cudaHostRegister and
    // its device alias), which must run on the serve thread that holds the engine's device, not on the restore thread
    const uint64_t unparked = unpark_ram(bytes);
    conv_stop_.store(false, std::memory_order_release);
    conv_th_ = std::thread([this, bytes, unparked, usage, busy]() { restore_run(bytes, unparked, usage, busy); });
}

void FileExpertSource::restore_run(uint64_t bytes, uint64_t unparked, std::vector<float> usage, std::vector<char> busy) {
    // 2. the given-back experts the tier does not hold and no GPU holds, the most used first (the hot ones come back first)
    std::vector<std::pair<float, size_t>> cand;
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        for (size_t i = 0; i < gave_back_.size() && i < complement_offsets_.size(); ++i) {
            if (gave_back_[i] == 0 || complement_offsets_[i] != kNoComplement) continue;
            if (i < busy.size() && busy[i] != 0) continue;
            cand.emplace_back(i < usage.size() ? usage[i] : 0.0f, i);
        }
    }
    std::sort(cand.begin(), cand.end(), [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    uint64_t taken = 0;   // the bytes read into places: the budget is the RAM these reads take (the places' pages)
    int64_t done = 0;
    for (const auto& [u, i] : cand) {
        (void) u;
        if (conv_stop_.load(std::memory_order_acquire)) break;   // a request is coming: stop at this candidate
        if (exchange_storage_.active()) break;
        const int64_t layer = (int64_t) (i / (size_t) n_expert_), expert = (int64_t) (i % (size_t) n_expert_);
        const uint64_t n = layer_blob_bytes_[(size_t) layer];
        if (taken + n > bytes) continue;   // this layer's blob does not fit the budget: a smaller one may
        // a free place of the layer must exist: promote_read counts a shortage when it finds none, and publish_promotions
        // answers a shortage by evicting, which a restore never does
        {
            std::lock_guard<std::mutex> lk(tier_mu_);
            if ((size_t) layer >= complement_free_.size() || complement_free_[(size_t) layer].empty()) continue;
        }
        promote_read(layer, expert);
        // publish it now: the serve loop joins this thread before any request runs, so no window reads the tier meanwhile
        if (publish_promotions(usage, busy) > 0) {
            // a resident again, as before the give-back, not a look-ahead promotion: the give-back's order (promotions last)
            // must not keep it ahead of the tier's own colder experts
            promo_flag_[i].store(0, std::memory_order_relaxed);
            taken += n;
            ++done;
        }
    }
    restore_taken_.fetch_add(taken, std::memory_order_relaxed);
    if (done > 0 || unparked > 0)
        std::fprintf(stderr, "strata serve: RAM tier restore (between requests): %lld given-back experts read back into the "
                             "tier (%.2f GiB; %.2f GiB of parked places unparked), %.2f GiB still given back\n",
                     (long long) done, taken / 1073741824.0, unparked / 1073741824.0, given_back_bytes() / 1073741824.0);
}

uint64_t FileExpertSource::parked_ram_bytes() const {
    std::lock_guard<std::mutex> lk(tier_mu_);
    uint64_t total = 0;
    for (size_t l = 0; l < complement_parked_.size() && l < layer_blob_bytes_.size(); ++l)
        total += (uint64_t) complement_parked_[l].size() * layer_blob_bytes_[l];
    return total;
}

uint64_t FileExpertSource::free_place_bytes() const {
    std::lock_guard<std::mutex> lk(tier_mu_);
    uint64_t total = 0;
    for (size_t l = 0; l < complement_free_.size() && l < layer_blob_bytes_.size(); ++l)
        total += (uint64_t) complement_free_[l].size() * layer_blob_bytes_[l];
    return total;
}

bool FileExpertSource::release_resident_place(int64_t layer, int64_t expert) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) return false;   // holds no place
    if (!override_.empty() && override_[i] != nullptr) return false;                                 // read from an exchange buffer
    // #2134: a Foresight slot may be copying out of this place right now: held (dropped, never served) while it is given up
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) expert);
    const uint64_t at = complement_offsets_[i];
    complement_offsets_[i] = kNoComplement;
    sync_cheap(i);   // STRATA_ROUTE_RAM_FLOOR
    if (fs != nullptr) fs->unhold(layer, (int32_t) expert);
    if (promo_flag_ != nullptr) promo_flag_[i].store(0, std::memory_order_relaxed);   // no longer a promoted place
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (complement_free_.size() < (size_t) n_layers_) complement_free_.resize((size_t) n_layers_);
    complement_free_[(size_t) layer].push_back(at);
    return true;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size()) return nullptr;
    return resident_blob(index);   // through the rotation's ownership table when STRATA_EXCHANGE_ROTATE is on
}

const uint8_t* FileExpertSource::blob_stable(int64_t layer, int64_t expert) {
    if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
        if (complement_ready_ && layer >= 0 && expert >= 0 && layer < n_layers_ && expert < n_expert_) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr)) return blob(layer, expert);
        }
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        return b;
    }
    return blob(layer, expert);
}

int FileExpertSource::blob_parts(int64_t layer, int64_t expert, BlobPart* out) {
    // the GGUF mapped in place only (three tensors per expert); the RAM copy, an exchange override, the unbuffered
    // reads, a closed mapping and the I/O prefetch (STRATA_IO_PREFETCH: it preads the ranges the page cache lacks, which a copy out
    // of the mapping would fault in one page at a time) keep going through blob(), which knows them
    if (role_ptr_.empty() || !direct_.empty() || io_pf_ || unmapped_ || base_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return 0;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) return 0;
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    for (int i = 0; i < ns; ++i) out[i] = {sp[i].p, sp[i].n, sp[i].at};
    if (ns > 0) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        ++reads_;
    }
    return ns;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    struct Timed {   // the call's wall time (t_blob_us_, n_blob_), whichever way it returns
        FileExpertSource* s;
        std::chrono::steady_clock::time_point t0;
        ~Timed() {
            s->t_blob_us_.fetch_add(us_since(t0), std::memory_order_relaxed);
            s->n_blob_.fetch_add(1, std::memory_order_relaxed);
        }
    } timed{this, tnow()};
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = resident_blob(index);
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
            // the first demand read of a promoted place (its flag is cleared, so each placement counts once)
            if (promo_flag_ != nullptr && promo_flag_[index].load(std::memory_order_relaxed) != 0 &&
                promo_flag_[index].exchange(0, std::memory_order_relaxed) != 0)
                promo_hits_.fetch_add(1, std::memory_order_relaxed);
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
            result = io_blob(layer, expert);              // staged when it had to be read, the mapping when cached
        } else if (staged()) {
            result = staged_blob(layer, expert);          // counts its bytes
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr) {
                file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
#if defined(__linux__)
                if (io_stats_) {   // STRATA_IO_STATS=1: what the page cache held when the kernels were handed the blob
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(layer, expert, total);
                    io_cached_.fetch_add(c, std::memory_order_relaxed);
                    io_uncached_.fetch_add(total - c, std::memory_order_relaxed);
                }
#endif
            }
        }
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) reads_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || (!complement_pinned_ && !pin_segs_on_) || complement_host_ == nullptr || layer < 0 ||
        expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;
    // soft_commit_exchanges: a staged `out` is judged by the place it will take (`in`'s), as after the commit
    const size_t at_index = !soft_in_.empty() && soft_in_[index] != SIZE_MAX ? soft_in_[index] : index;
    if (at_index >= complement_offsets_.size() || complement_offsets_[at_index] == kNoComplement) return false;
    if (pin_segs_on_) {   // STRATA_PIN_SEGS: the blob lies whole in a segment that is page-locked now
        const PinSeg* s = seg_of(complement_offsets_[at_index], layer_blob_bytes_[(size_t) layer]);
        return s != nullptr && s->reg;
    }
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[at_index] + layer_blob_bytes_[(size_t) layer] <= complement_pin_limit_;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert) || (complement_device_ == nullptr && !pin_segs_on_)) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).device;
    if (!soft_in_.empty() && soft_in_[index] != SIZE_MAX)   // soft_commit_exchanges: out is read from its exchange buffer
        return override_.empty() || override_[index] == nullptr || xstage_dev_ == nullptr
                   ? nullptr : xstage_dev_ + (size_t) (override_[index] - xstage_);
    if (pin_segs_on_) {   // STRATA_PIN_SEGS: the segment's device alias, offset by the blob's distance from its start
        const PinSeg* s = seg_of(complement_offsets_[index], layer_blob_bytes_[(size_t) layer]);
        return s != nullptr && s->reg && s->dev != nullptr ? s->dev + (size_t) (complement_offsets_[index] - s->lo) : nullptr;
    }
    return complement_device_ + (size_t) complement_offsets_[index];
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    if (complement_ready_ && pin_segs_on_) {   // STRATA_PIN_SEGS: some segment is page-locked now
        for (const PinSeg& s : pin_segs_)
            if (s.reg) return layer >= 0 && layer < n_layers_;
        return false;
    }
    return device_alias(layer, 0) != nullptr;
}

// ---- STRATA_PIN_SEGS helpers (pin_cache_complement, give_back_ram, unpark_ram, close)

int FileExpertSource::pin_seg_index(uint64_t off, uint64_t len) const {
    if (pin_segs_.empty() || len == 0) return -1;
    // the last segment whose lo is <= off (segments are ascending and disjoint)
    auto it = std::upper_bound(pin_segs_.begin(), pin_segs_.end(), off,
                               [](uint64_t v, const PinSeg& s) { return v < s.lo; });
    if (it == pin_segs_.begin()) return -1;
    --it;
    if (off + len > it->hi) return -1;
    return (int) (it - pin_segs_.begin());
}

const FileExpertSource::PinSeg* FileExpertSource::seg_of(uint64_t off, uint64_t len) const {
    const int i = pin_seg_index(off, len);
    return i < 0 ? nullptr : &pin_segs_[(size_t) i];
}

bool FileExpertSource::pin_seg_register(PinSeg& s) {
    void* at = (void*) (complement_host_ + s.lo);
    if (cudaHostRegister(at, (size_t) (s.hi - s.lo), cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    void* alias = nullptr;
    if (cudaHostGetDevicePointer(&alias, at, 0) != cudaSuccess || alias == nullptr) {
        (void) cudaGetLastError();
        (void) cudaHostUnregister(at);
        return false;
    }
    s.dev = (const uint8_t*) alias;
    s.reg = true;
    return true;
}

void FileExpertSource::pin_seg_unregister(PinSeg& s) {
    if (!s.reg) return;
    // STRATA_RING_DIRECT: a filler's DMA reads this segment until its event fires (pinned_read_begin/end bracket it): the unlock and
    // the madvise after it wait for those reads (no lock is held by a filler, so this cannot deadlock)
    while (pin_reads_.load(std::memory_order_acquire) > 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    (void) cudaHostUnregister((void*) (complement_host_ + s.lo));
    (void) cudaGetLastError();
    s.reg = false;
}

// STRATA_RING_DIRECT: the pointer copy_blob would copy from (resident_blob, else the override), when that place lies in a page-locked
// segment now.  The same bytes as copy_blob's memcpy, read by the DMA instead.  Null for anything else (the caller stages it).
const uint8_t* FileExpertSource::pinned_blob(int64_t layer, int64_t expert) {
    if (!pin_segs_on_ || !complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_ || exchange_storage_.active() || !soft_in_.empty())
        return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* held = resident_blob(index);
    if (held == nullptr && !override_.empty()) held = override_[index];
    if (held == nullptr) return nullptr;
    const uintptr_t base = (uintptr_t) complement_host_, at = (uintptr_t) held;
    if (at < base) return nullptr;
    const PinSeg* sg = seg_of((uint64_t) (at - base), layer_blob_bytes_[(size_t) layer]);
    return sg != nullptr && sg->reg ? held : nullptr;
}

void FileExpertSource::pinned_read_begin() { pin_reads_.fetch_add(1, std::memory_order_acq_rel); }
void FileExpertSource::pinned_read_end() { pin_reads_.fetch_sub(1, std::memory_order_acq_rel); }

void FileExpertSource::pin_segs_build(uint64_t bytes, uint64_t reserve) {
    constexpr uint64_t kSeg = 1ull << 30, kPage = 4096;
    if (complement_host_ == nullptr || bytes == 0 || n_expert_ <= 0 || complement_offsets_.empty()) return;
    if ((uintptr_t) complement_host_ % kPage != 0) {
        std::fprintf(stderr, "FileExpertSource: STRATA_PIN_SEGS: off (the arena is not page-aligned)\n");
        return;
    }
    // STRATA_PIN_SEGS_GIB caps the registered bytes (default: all of the arena); read once
    static const uint64_t cap = [] {
        const char* v = std::getenv("STRATA_PIN_SEGS_GIB");
        return v != nullptr && std::atof(v) > 0 ? (uint64_t) (std::atof(v) * 1073741824.0)
                                                 : std::numeric_limits<uint64_t>::max();
    }();
    const char* stop = nullptr;
    uint64_t lo = 0, registered = 0;
    while (lo < bytes) {
        uint64_t hi = std::min(lo + kSeg, bytes);
        // cut at a blob boundary: no blob straddles two segments (a cut at the blob's start, or at its end when that start
        // is the segment's own start).  Blobs are disjoint, so one cut is enough.
        for (size_t i = 0; i < complement_offsets_.size(); ++i) {
            const uint64_t s = complement_offsets_[i];
            if (s == kNoComplement) continue;
            const uint64_t e = s + layer_blob_bytes_[i / (size_t) n_expert_];
            if (s < hi && e > hi) {
                hi = s > lo ? s : e;
                break;
            }
        }
        // the page-aligned part of [lo, hi): a page shared with the neighbouring segment (or the arena's partial last page)
        // stays pageable, so its blobs are not pinned
        const uint64_t rlo = (lo + kPage - 1) / kPage * kPage;
        const uint64_t rhi = hi / kPage * kPage;
        if (rhi > rlo) {
            if (registered + (rhi - rlo) > cap) { stop = "the STRATA_PIN_SEGS_GIB cap"; break; }
            uint64_t avail = 0;
            // (the arena's pages hold their experts already: locking them takes no RAM, so only the room left is checked, not
            // room for the segment)
            if (!available_memory_bytes(avail) || avail < reserve) {
                stop = "the RAM left is under the reserve";
                break;
            }
            PinSeg s;
            s.lo = rlo;
            s.hi = rhi;
            if (!pin_seg_register(s)) { stop = "the driver refused to page-lock it"; break; }
            pin_segs_.push_back(s);
            registered += rhi - rlo;
        }
        lo = hi;
    }
    pin_segs_on_ = !pin_segs_.empty();
    if (stop != nullptr)
        std::fprintf(stderr, "FileExpertSource: STRATA_PIN_SEGS: stopped at %.2f GiB (%s); the rest stays pageable\n",
                     (double) registered / 1073741824.0, stop);
    if (pin_segs_on_)
        std::fprintf(stderr, "FileExpertSource: STRATA_PIN_SEGS: %zu segments, %.2f of %.2f GiB page-locked in place (no "
                             "extra RAM; a give-back unlocks a segment first)\n",
                     pin_segs_.size(), (double) registered / 1073741824.0, (double) bytes / 1073741824.0);
}

// ================================ THE ADAPTER ================================

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    (void) weights;   // clause 2: `moe_combine` applies it on the device.  Not an oversight.
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace strata::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (expert_layout().native) {
        // plan v0.3 P6: a native pack runs its experts in verify windows only (the driver guarantees it)
        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    // The canonical Q2_0 kernels are compiled for the Qwen3.8 shape (expert_layout_load refuses any other canonical pack).
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    // Clause 1: rebuilt from `x_f` on EVERY call.  `x_f` is mapped pinned memory whose address never changes,
    // so anything cached against it would be layer 0's activation reused 48 times.
    act_quant_q8_1(x_f, H, d.act);

    // ---- R4.2c: THE POOL'S HALF OF THE SPLIT.  **IT DOES NOT DECIDE ANYTHING - `Launch` ALREADY DID.**
    //
    // The decision has to be made on THIS layer's ids, and `Launch` is the only callback that runs before the
    // pool while the ids are known (the doorbell publishes them when the ring fires).  So `expert_hit_run`
    // decides, and this consumes `d.is_hit`.  The first version decided here instead, which meant `Launch`
    // computed the PREVIOUS layer's experts into this layer's rows: C1 went from mean KL 9.69e-02 to 1.03e+00.
    //
    // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a hit.
    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1;
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {
            d.failed = true;
            d.fail = "a routed expert id is out of range";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            return;
        }
        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {
            // The one failure the loop cannot see.  Leaving `out` at its previous contents would feed the NEXT
            // layer a stale expert vector, which `moe_combine` would weight and add - the token would still be
            // finite and would still be wrong, 48 layers deep.
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }
        // A hit's row was zeroed by `Launch` and belongs to the GPU; the pool must not touch it.
        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) { ++d.cache_hits; if (lookahead_promote_vram_on()) if (auto* la = dynamic_cast<FileExpertSource*>(d.src)) la->la_vram_hit(d.layers, e); }
            // The GPU owns this row and `hit_out` is zeroed, so the CPU's contribution is zero - but
            // `y_miss` is a REUSED pinned buffer, so the row must be written, not merely skipped.
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;   // token graph: a miss (nothing is admitted during a token)

        bool remote_owns = false;
        for (int r = 0; r < d.remote_count; ++r) remote_owns |= d.remote[r]->owns(i);
        if (remote_owns) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a
        // hit, and using one for the other is how a hit's row would get two experts summed into it.
        ExpertJob& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;             // SHARED across the batch: one conversion serves all ten experts
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;            // clause 2: a diagnostic field, NOT the router weight
        j.slot = (int) i;
    }

    // Plan v0.3 P4: rows of every expert across all threads (bitwise the same as `run`).
    if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
    else d.pool->run(d.jobs.data(), (int) njobs);
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    ++d.layers;
    d.experts += k;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
// are fixed arrays of this many entries: MAXT tokens of the model's 10 routed experts must fit, and a larger k is
// refused at run time rather than written past them.
constexpr int64_t kMaxWindowEntries = 128;
static_assert(strata::kernels::cpu::MAXT * 10 <= kMaxWindowEntries, "a verify window's entries overflow the tables");
}  // namespace

namespace {
// The model's top-k (0 until the load sets it) and the one-time note for a user's rank range clamped to it.
std::atomic<int> g_model_top_k{0};
std::atomic<bool> g_rank_clamp_noted{false};
}  // namespace
void set_model_top_k(int k) { g_model_top_k.store(k > 0 ? k : 0, std::memory_order_relaxed); }
int model_top_k() { return g_model_top_k.load(std::memory_order_relaxed); }
int model_last_rank(int fallback) { const int k = model_top_k(); return k > 0 ? k - 1 : fallback; }
int clamp_rank(int r) { const int k = model_top_k(); return k > 0 && r > k - 1 ? k - 1 : r; }
void clamp_rank_range(int& lo, int& hi, const char* named_by) {
    const int lo0 = lo, hi0 = hi;
    lo = clamp_rank(lo);
    hi = clamp_rank(hi);
    if (named_by != nullptr && (lo != lo0 || hi != hi0) && !g_rank_clamp_noted.exchange(true))
        std::fprintf(stderr, "strata serve: %s=%d-%d on a top-%d model: ranks %d-%d (the last rank is %d)\n", named_by, lo0, hi0, model_top_k(), lo, hi,
                     model_last_rank(hi));
}
int rank_threshold(int r) {
    const int k = model_top_k();
    return r > 0 && (k <= 0 || r < k) ? r : 0;
}
namespace {
// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of the window routes that low is skipped.  An
// explicit environment value is read once; the serve start-up (generate.cpp) sets the CUDA default where it applies.
std::atomic<int> g_tail_skip_rank{-1};   // -1: not resolved yet
}  // namespace
int tail_skip_rank() {
    int r = g_tail_skip_rank.load(std::memory_order_relaxed);
    if (r < 0) {
        const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP");
        r = v != nullptr ? rank_threshold(std::atoi(v)) : 0;
        g_tail_skip_rank.store(r, std::memory_order_relaxed);
    }
    return r;
}
void set_tail_skip_rank(int r) { g_tail_skip_rank.store(rank_threshold(r), std::memory_order_relaxed); }
namespace {
std::atomic<int> g_rank_cutoff{-1};   // -1: not resolved yet
}  // namespace
int rank_cutoff() {
    int r = g_rank_cutoff.load(std::memory_order_relaxed);
    if (r < 0) {
        const char* v = std::getenv("STRATA_RANK_CUTOFF");
        r = v != nullptr ? rank_threshold(std::atoi(v)) : 0;
        g_rank_cutoff.store(r, std::memory_order_relaxed);
    }
    return r;
}
void set_rank_cutoff(int r) { g_rank_cutoff.store(rank_threshold(r), std::memory_order_relaxed); }
namespace {
std::atomic<bool> g_tail_read_skip{false};
}  // namespace
bool tail_read_skip() { return g_tail_read_skip.load(std::memory_order_relaxed); }
void set_tail_read_skip(bool on) { g_tail_read_skip.store(on, std::memory_order_relaxed); }
namespace {
std::atomic<float> g_tail_weight{-1.0f};   // -1: not resolved yet
thread_local const float* t_route_w = nullptr;
}  // namespace
float tail_weight() {
    float t = g_tail_weight.load(std::memory_order_relaxed);
    if (t < 0.0f) {
        const char* v = std::getenv("STRATA_TAIL_WEIGHT");
        t = v != nullptr ? (float) std::atof(v) : 0.0f;
        t = t > 0.0f && t < 1.0f ? t : 0.0f;
        g_tail_weight.store(t, std::memory_order_relaxed);
    }
    return t;
}
void set_tail_weight(float tau) { g_tail_weight.store(tau > 0.0f && tau < 1.0f ? tau : 0.0f, std::memory_order_relaxed); }
namespace {
std::atomic<int> g_tail_weight_from{2};
}  // namespace
int tail_weight_from() { return g_tail_weight_from.load(std::memory_order_relaxed); }
namespace {
constexpr int kLayerMultCap = 256;
// The per-expert tables (skip counts, shadow candidates) hold this many experts.  The LSK1 file has the model's expert count as its columns
// (layer_skip_set_experts; 512 for Qwen3.8, the same bytes as before).  A model with more experts than this skips the out-of-range ones in these tables (warned once); no id is masked or wrapped.
constexpr int kMaxExperts = 512;
std::atomic<int> g_skip_ne{kMaxExperts};   // the LSK1 columns: the model's routed experts, at most kMaxExperts
std::atomic<uint32_t> g_mult_gen{1};   // bumped whenever the multiplier table really changes: whoever pushes it somewhere (the stand-in budgets) asks only when this moved
std::atomic<int> g_mult_layers{0};   // how many layers the multiplier table covers (set by the table loader and by the live refresh)
std::atomic<bool> g_earn{false}, g_earned{false};   // earn mode: no layer skips (multiplier 0) until the first complete table has been loaded
std::atomic<float> g_layer_mult[kLayerMultCap];   // the per-layer threshold multipliers; 1 = none.  Elementwise atomics so a reload while the dispatch reads is race-free
std::atomic<bool> g_layer_mult_init{false};
void layer_mult_init() {
    bool e = false;
    if (g_layer_mult_init.compare_exchange_strong(e, true)) for (auto& x : g_layer_mult) x.store(1.0f, std::memory_order_relaxed);
}
}  // namespace
namespace {
// The live per-layer thresholds (the default with the default weight rule; STRATA_LAYER_LIVE=0 turns it off).  Every layer starts at the configured threshold tau
// (STRATA_TAIL_WEIGHT, 0.02).  The engine keeps, per layer, a log-binned histogram of the router weights of the missed experts the weight rule looks at (count and weight sum
// per bin) and every 64 windows re-solves the thresholds from it:
//   shape_l  = how cheap skipping is in layer l.  Router only: m10_l, the mean weight of the layer's weakest 10% of those picks - a layer whose weakest picks carry
//              more weight loses more from skipping them - and shape_l ~ 1/m10_l (clamped 0.25..4); a table (tools/layer_table.py) replaces it when one is loaded.
//   scale c  = solved so that sum_l skipped_l(c * shape_l) = sum_l skipped_l(tau): the same number of experts is skipped as with the flat threshold, so the speed is the same.
// tau_l = c * shape_l.  Offline on the real router weights this allocation had 0.52 of the flat rule's block-output error proxy at the same skip count (0.44 with the exact map).
// The histogram is saved beside the profile (layer-live.bin) every ~1000 windows and at exit and loaded at start, so the thresholds survive a restart.  Cost: one histogram
// count per missed expert and window, and ~100,000 operations every 64 windows.
constexpr int kBins = 48;
constexpr double kBinLo = 1e-4, kBinSpan = 5000.0;   // bins: log-spaced from 1e-4 to 0.5
std::atomic<uint32_t> g_lhist[kLayerMultCap][kBins];
std::atomic<uint64_t> g_lwsum[kLayerMultCap][kBins];   // sum of the weights x 1e6
std::atomic<float> g_lshape[kLayerMultCap];            // from a table (0 = none)
std::atomic<uint32_t> g_skipcnt[kLayerMultCap][kMaxExperts];     // per (layer, expert): how often the weight rule skipped it (the picks a low-rank copy would serve); fed like the histogram, saved beside it
std::atomic<bool> g_live_on{false};
std::atomic<float> g_live_share{0.0f};   // > 0: the share of the missed picks to skip (system-driven); 0: the flat threshold's own skip count
std::atomic<uint32_t> g_live_win{0};
std::atomic<bool> g_live_settled{false};   // the thresholds have stopped moving: the histogram is fed 1 window in 16 and re-solved every 1024 windows instead of every 64
std::atomic<uint32_t> g_live_calm{0};          // consecutive re-solves that moved no layer's threshold by more than 3%
std::string g_live_path;
int g_live_layers = 0;
int live_bin(double w) {
    const double pos = std::log(w / kBinLo) / std::log(kBinSpan) * kBins;
    return pos < 0.0 ? 0 : (pos >= kBins ? kBins - 1 : (int) pos);
}
// count of the picks of layer l below threshold t: whole bins plus a log-interpolated part of the bin t falls in
double hist_below(int l, double t) {
    if (t <= kBinLo) return 0.0;
    const double pos = std::log(t / kBinLo) / std::log(kBinSpan) * kBins;
    double c = 0.0;
    const int full = (int) std::min<double>(pos, (double) kBins);
    for (int b = 0; b < full; ++b) c += (double) g_lhist[l][b].load(std::memory_order_relaxed);
    if (full < kBins) c += (pos - full) * (double) g_lhist[l][full].load(std::memory_order_relaxed);
    return c;
}
}  // namespace
void layer_live_set(bool on) { layer_mult_init(); g_live_on.store(on, std::memory_order_relaxed); }
void layer_live_set_share(float share) { g_live_share.store(share > 0.0f && share < 1.0f ? share : 0.0f, std::memory_order_relaxed); }
bool layer_live_on() { return g_live_on.load(std::memory_order_relaxed); }

// ---- low-rank copies (opt-in STRATA_LOWRANK=1): a skipped missed expert whose copy is in <dir>/lowrank.bin (tools/lowrank_fit.py) is computed from the copy instead of being zero ----
// The copy of one expert is three W ~ B A pairs (4-bit, groups of 32, fp16 scales), dequantized to float once, on first use.  The file is only ever appended to; it is looked at again every
// 4096 calls while copies are being added and every 1<<20 once nothing new has appeared in a while (the sidecar has settled).
struct LowrankCopy { int rank = 0; std::vector<float> bg, ag, bu, au, bd, ad; };
std::mutex g_lr_mu;
std::unordered_map<uint32_t, LowrankCopy> g_lr;
uint64_t g_lr_off = 0;            // how far into lowrank.bin has been read (0: the header is not read yet)
// The model this process runs (lowrank_set_shape, lowrank_set_model: both before decode).  Every size on the low-rank path comes from these.
std::atomic<int64_t> g_lr_nlayers{0}, g_lr_nexp{0}, g_lr_nembd{0}, g_lr_nff{0};
uint64_t g_lr_model = 0;          // the model identity (guarded by g_lr_mu): an LRC2 file must carry it
bool g_lr_refused = false;        // a file that does not fit this model is said once and not read again (guarded by g_lr_mu)
bool g_lr_v2 = false;             // the file being read is LRC2 (guarded by g_lr_mu)
uint32_t g_lr_rank_file = 0;      // LRC2: the rank every record has (guarded by g_lr_mu)
// LRC1 is the legacy format: no shape and no identity in the file, fitted for 2560 x 640 experts only.  LRC2 carries its shape and the model's identity.
constexpr int64_t kLrc1Embd = 2560, kLrc1Ff = 640;
constexpr uint64_t kLrc1Header = 8;     // "LRC1", u32 version
constexpr uint64_t kLrc2Header = 32;    // "LRC2", then u32 n_layers, n_expert, n_embd, n_ff, rank, identity low, identity high
std::atomic<uint32_t> g_lr_calls{0};
std::atomic<uint32_t> g_lr_next_check{0};
std::atomic<uint64_t> g_lr_served{0};
std::atomic<int> g_lr_on{-1};     // -1 unknown, 0 off, 1 on
uint32_t g_lr_quiet = 0;          // checks in a row that found nothing new

float lr_half(uint16_t h) {
    const uint32_t sg = (h >> 15) & 1u, ex = (h >> 10) & 31u, mt = h & 1023u;
    float v;
    if (ex == 0) v = std::ldexp((float) mt, -24);
    else if (ex == 31) v = mt ? std::nanf("") : INFINITY;
    else v = std::ldexp((float) (mt + 1024u), (int) ex - 25);
    return sg ? -v : v;
}
// rows x cols matrix stored as fp16 scales [rows][ng] then nibbles [rows][ng*group/2]; returns the bytes consumed
size_t lr_matrix(const uint8_t* p, int rows, int cols, int group, std::vector<float>& out) {
    const int ng = (cols + group - 1) / group;
    const uint8_t* sc = p;
    const uint8_t* nb = p + (size_t) rows * ng * 2;
    out.assign((size_t) rows * cols, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const int g = c / group;
            uint16_t h; std::memcpy(&h, sc + ((size_t) r * ng + g) * 2, 2);
            const uint8_t b = nb[(size_t) r * ng * group / 2 + c / 2];
            const int q = (c & 1) ? (b >> 4) : (b & 15);
            out[(size_t) r * cols + c] = (float) (q - 8) * lr_half(h);
        }
    return (size_t) rows * ng * 2 + (size_t) rows * ng * group / 2;
}
// Bytes of one record's three W ~ B A pairs for a model of n_embd x n_ff: gate and up (n_ff x rank B, rank x n_embd A), down (n_embd x rank B, rank x n_ff A).
// A matrix of rows x cols is rows * ng fp16 scales then rows * ng * group / 2 nibble bytes, ng = ceil(cols / group) (lr_matrix reads the same layout).
size_t lr_record_bytes(int rank, int group, int64_t n_embd, int64_t n_ff) {
    const int64_t ng_r = (rank + group - 1) / group, ng_e = (n_embd + group - 1) / group, ng_f = (n_ff + group - 1) / group;
    auto mat = [group](int64_t rows, int64_t ng) { return (size_t) rows * (size_t) ng * 2 + (size_t) rows * (size_t) ng * (size_t) group / 2; };
    return 2 * mat(n_ff, ng_r) + 2 * mat(rank, ng_e) + mat(n_embd, ng_r) + mat(rank, ng_f);
}
// The header at offset 0 of the file (f is there).  true: accepted (g_lr_off, g_lr_v2 and g_lr_rank_file are set).  false with `why` empty: not complete yet, read again later.
// false with `why`: not this model's copies (the caller says it once).
bool lr_header_locked(FILE* f, std::string& why) {
    const int64_t nl = g_lr_nlayers.load(std::memory_order_relaxed), ne = g_lr_nexp.load(std::memory_order_relaxed);
    const int64_t nd = g_lr_nembd.load(std::memory_order_relaxed), nf = g_lr_nff.load(std::memory_order_relaxed);
    char mg[4];
    if (std::fread(mg, 1, 4, f) != 4) return false;
    if (std::memcmp(mg, "LRC1", 4) == 0) {
        uint32_t version = 0;
        if (std::fread(&version, 4, 1, f) != 1) return false;
        if (nd != kLrc1Embd || nf != kLrc1Ff) {
            why = "an LRC1 file has no shape and is for 2560 x 640 experts, this model is " + std::to_string(nd) + " x " + std::to_string(nf);
            return false;
        }
        g_lr_v2 = false;
        g_lr_off = kLrc1Header;
        return true;
    }
    if (std::memcmp(mg, "LRC2", 4) != 0) { why = "not a low-rank copy file"; return false; }
    uint32_t hd[7];
    if (std::fread(hd, 4, 7, f) != 7) return false;
    const uint64_t fp = (uint64_t) hd[5] | (uint64_t) hd[6] << 32;
    char a[24], b[24];
    if (g_lr_model == 0) why = "the model's identity is not set";
    else if (fp != g_lr_model) {
        std::snprintf(a, sizeof a, "%016llx", (unsigned long long) fp);
        std::snprintf(b, sizeof b, "%016llx", (unsigned long long) g_lr_model);
        why = std::string("a file of another model (identity ") + a + ", this model " + b + ")";
    } else if ((int64_t) hd[0] != nl || (int64_t) hd[1] != ne || (int64_t) hd[2] != nd || (int64_t) hd[3] != nf)
        why = "a file for " + std::to_string(hd[0]) + " layers, " + std::to_string(hd[1]) + " experts, " + std::to_string(hd[2]) + " x " +
              std::to_string(hd[3]) + " (this model: " + std::to_string(nl) + " layers, " + std::to_string(ne) + " experts, " + std::to_string(nd) +
              " x " + std::to_string(nf) + ")";
    else if (hd[4] == 0 || hd[4] > 1024) why = "a rank of " + std::to_string(hd[4]);
    if (!why.empty()) return false;
    g_lr_v2 = true;
    g_lr_rank_file = hd[4];
    g_lr_off = kLrc2Header;
    return true;
}
void lr_reload_locked(const std::string& path) {
    if (g_lr_refused) return;
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(path, ec);
    if (ec || sz <= g_lr_off) return;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return;
    if (g_lr_off == 0) {
        std::string why;
        if (!lr_header_locked(f, why)) {
            std::fclose(f);
            if (!why.empty()) {
                g_lr_refused = true;
                std::fprintf(stderr, "strata serve: low-rank copies not loaded from %s: %s (STRATA_LOWRANK=1 has no copies for this model)\n", path.c_str(), why.c_str());
            }
            return;
        }
    }
    const int64_t nl = g_lr_nlayers.load(std::memory_order_relaxed), ne = g_lr_nexp.load(std::memory_order_relaxed);
    const int64_t nd = g_lr_nembd.load(std::memory_order_relaxed), nf = g_lr_nff.load(std::memory_order_relaxed);
    size_t added = 0;
    std::fseek(f, (long) g_lr_off, SEEK_SET);
    for (;;) {
        uint16_t h[4];
        if (std::fread(h, 2, 4, f) != 4) break;
        const int layer = h[0], expert = h[1], rank = h[2], group = h[3];
        if (rank <= 0 || rank > 1024 || group <= 0 || group > 256) break;
        if (g_lr_v2 && (rank != (int) g_lr_rank_file || layer >= nl || expert >= ne)) break;   // a record that does not fit the header: the end
        const size_t bytes = lr_record_bytes(rank, group, nd, nf);
        std::vector<uint8_t> buf(bytes);
        if (std::fread(buf.data(), 1, bytes, f) != bytes) break;   // a record cut short at the end: read when it is complete
        LowrankCopy lc; lc.rank = rank;
        size_t o = 0;
        o += lr_matrix(buf.data() + o, (int) nf, rank, group, lc.bg);
        o += lr_matrix(buf.data() + o, rank, (int) nd, group, lc.ag);
        o += lr_matrix(buf.data() + o, (int) nf, rank, group, lc.bu);
        o += lr_matrix(buf.data() + o, rank, (int) nd, group, lc.au);
        o += lr_matrix(buf.data() + o, (int) nd, rank, group, lc.bd);
        o += lr_matrix(buf.data() + o, rank, (int) nf, group, lc.ad);
        g_lr[(uint32_t) layer << 16 | (uint32_t) expert] = std::move(lc);
        g_lr_off += 8 + bytes;
        ++added;
    }
    std::fclose(f);
    g_lr_quiet = added ? 0 : g_lr_quiet + 1;
    if (added) std::fprintf(stderr, "strata serve: low-rank copies: %zu loaded from %s (%zu in all)\n", added, path.c_str(), g_lr.size());
}
void lr_matvec(const float* M, int rows, int cols, const float* x, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* m = M + (size_t) r * cols;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int c = 0;
        for (; c + 4 <= cols; c += 4) { a0 += m[c] * x[c]; a1 += m[c + 1] * x[c + 1]; a2 += m[c + 2] * x[c + 2]; a3 += m[c + 3] * x[c + 3]; }
        for (; c < cols; ++c) a0 += m[c] * x[c];
        y[r] = (a0 + a1) + (a2 + a3);
    }
}


// ---- per-layer learning (opt-in STRATA_LAYER_LEARN=full|sample; =1 is full, the default mode) ----
// Two strategies, one state, one settle rule, one saved file.  SAMPLE (=sample): skipping runs from the start; while a layer has not settled, 1 skipped expert in a few windows is ALSO computed
// exactly and compared with what was used (zero or the copy): every 6th window until the layer's first 64 samples (once, ever), every 16th after.  FULL (the default mode when on): see below - slow at first, no sampling.
// A layer that has not settled is run EXACT: the weight rule skips nothing there (the stand-ins run as always).  Every missed pick the CPU computes anyway is a measurement for free: its router weight w and the size
// of its output |e| are what dropping it would cost (w^2 |e|^2), and where the layer has low-rank copies the copy's error is computed beside it.  When the layer's estimate of that cost is stable (standard error
// of the mean within 10%, at least 64 picks) the layer SETTLES: skipping turns on for it, with its own threshold, and nothing is measured there any more.  The layers settle one by one, so the engine speeds up
// layer by layer.  A settled layer wakes (runs exact again, learns again) only if its live threshold has moved more than 10% from the value it settled at.  The state is saved in <dir>/layer-shadow.bin.
struct LearnLayer { uint32_t n = 0; double mean = 0, m2 = 0; double sk = 0, us = 0, wsk = 0, wus = 0; bool settled = false, fast_done = false; float mult_at_settle = 1.0f; };
std::atomic<uint32_t> g_sh_tick[kLayerMultCap];
std::mutex g_sh_mu;
LearnLayer g_sh[kLayerMultCap];
std::atomic<int> g_sh_on{-1};
bool g_sh_loaded = false;
float g_sh_w[kMaxExperts];          // the router weight of the missed candidate of this window (set where the skip would be decided)
uint32_t g_sh_cand[kMaxExperts];    // the window stamp it was set in
uint32_t g_sh_stamp = 0;
bool g_sh_rec = false;              // this window's candidates are to be recorded after the CPU's run
// F-05: a state file is written whole or not at all.  The bytes go to <path>.tmp, every write is checked, the stream is flushed, and only then the
// temp file replaces the file.  Any failure removes the temp file and returns false: the file on disk stays as it was.  `fill` writes into the open file
// and returns false when one of its writes failed.  No fsync: these saves run under g_sh_mu on the decode path, so a disk sync would stall decode; a
// short or empty file left by a power cut is rejected whole by the readers and the learner starts fresh.
inline bool put_bytes(FILE* f, const void* p, size_t size, size_t n) { return std::fwrite(p, size, n, f) == n; }
template <class Fill>
bool write_file_atomic(const std::string& path, Fill fill) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    bool ok = fill(f);
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::error_code rm;
        std::filesystem::remove(tmp, rm);
        return false;
    }
    return true;
}
std::string shadow_path() { return (std::filesystem::path(g_live_path).parent_path() / "layer-shadow.bin").string(); }
// "SLH4": u32 magic, u32 layers (the model's, clamped to the table), u64 model identity (learned_identity), then one record per layer.
// The older "SLH3" (no layer count, no identity) is not read: its layers are unknown, so it cannot be checked against this model.
constexpr uint32_t kShadowMagic = 0x34484c53u;          // "SLH4"
constexpr uint32_t kShadowLegacyMagic = 0x33484c53u;    // "SLH3"
// callers hold g_sh_mu
void shadow_save_locked() {
    if (g_live_path.empty() || !learned_identity().known) return;
    const LearnedIdentity& id = learned_identity();
    const uint32_t mg = kShadowMagic, nl = (uint32_t) std::min<int64_t>(id.n_layers, kLayerMultCap);
    const uint64_t fp = id.fp;
    const bool ok = write_file_atomic(shadow_path(), [&](FILE* f) {
        if (!put_bytes(f, &mg, 4, 1) || !put_bytes(f, &nl, 4, 1) || !put_bytes(f, &fp, sizeof fp, 1)) return false;
        for (int l = 0; l < (int) nl; ++l) {
            const LearnLayer& L = g_sh[l];
            const uint8_t fl[2] = {(uint8_t) L.settled, (uint8_t) L.fast_done};
            if (!put_bytes(f, fl, 1, 2) || !put_bytes(f, &L.n, 4, 1) || !put_bytes(f, &L.sk, 8, 1) || !put_bytes(f, &L.us, 8, 1) ||
                !put_bytes(f, &L.wsk, 8, 1) || !put_bytes(f, &L.wus, 8, 1) || !put_bytes(f, &L.mult_at_settle, 4, 1)) return false;
        }
        return true;
    });
    if (!ok) std::fprintf(stderr, "strata serve: layer learn: could not write %s (the file is unchanged)\n", shadow_path().c_str());
}
void shadow_load_locked() {
    g_sh_loaded = true;
    if (g_live_path.empty() || !learned_identity().known) return;
    const LearnedIdentity& id = learned_identity();
    const int n_sh = (int) std::min<int64_t>(id.n_layers, kLayerMultCap);
    FILE* f = std::fopen(shadow_path().c_str(), "rb");
    if (f == nullptr) return;
    uint32_t mg = 0, nl = 0;
    uint64_t fp = 0;
    const bool got_head = std::fread(&mg, 4, 1, f) == 1 && std::fread(&nl, 4, 1, f) == 1;
    const bool legacy = got_head && mg == kShadowLegacyMagic;
    // the legacy file (no identity) is read only for the shape that wrote it; SLH4 must match this model's identity and layers
    bool head_ok = got_head && (legacy ? (learned_legacy_shape(id) && nl == (uint32_t) kLayerMultCap)
                                       : (mg == kShadowMagic && std::fread(&fp, sizeof fp, 1, f) == 1 && fp == id.fp && (int) nl == n_sh));
    if (!got_head || (!legacy && mg != kShadowMagic)) { std::fclose(f); if (got_head) std::fprintf(stderr, "strata serve: layer learn: %s is not a layer-shadow file: starting fresh\n", shadow_path().c_str()); return; }
    if (!head_ok) {
        std::fclose(f);
        std::fprintf(stderr, "strata serve: layer learn: %s is for another model or shape: ignored, starting fresh\n", shadow_path().c_str());
        return;
    }
    // read everything first: a short file is rejected as a whole, the learner keeps its fresh state
    LearnLayer in[kLayerMultCap];
    bool full = true;
    for (int l = 0; l < n_sh && full; ++l) {
        LearnLayer& L = in[l];
        uint8_t fl[2] = {0, 0};
        full = std::fread(fl, 1, 2, f) == 2 && std::fread(&L.n, 4, 1, f) == 1 && std::fread(&L.sk, 8, 1, f) == 1 && std::fread(&L.us, 8, 1, f) == 1 &&
               std::fread(&L.wsk, 8, 1, f) == 1 && std::fread(&L.wus, 8, 1, f) == 1 && std::fread(&L.mult_at_settle, 4, 1, f) == 1;
        L.settled = fl[0] != 0; L.fast_done = fl[1] != 0;
    }
    std::fclose(f);
    if (!full) {
        std::fprintf(stderr, "strata serve: layer learn: %s is incomplete (shorter than its header says): rejected, starting fresh\n", shadow_path().c_str());
        return;
    }
    int settled = 0;
    for (int l = 0; l < n_sh; ++l) { settled += in[l].settled ? 1 : 0; g_sh[l] = in[l]; }
    if (legacy) std::fprintf(stderr, "strata serve: legacy %s imported for this model; re-saved keyed\n", shadow_path().c_str());
    std::fprintf(stderr, "strata serve: layer learn: state loaded from %s (%d layers settled: they skip from the start)\n", shadow_path().c_str(), settled);
}
int learn_mode() {   // 0 off, 1 sample, 2 full (the default mode)
    static const int m = [] {
        const char* e = std::getenv("STRATA_LAYER_LEARN");
        if (e == nullptr || e[0] == '\0' || e[0] == '0') return 0;
        return std::strcmp(e, "sample") == 0 ? 1 : 2;   // =1 or =full: FULL (the default mode); =sample: the sampling strategy
    }();
    return m;
}
// still learning?  loads the saved state on first use; a settled layer wakes when its live threshold moved more than 10% from the one it settled at (the fast rate never returns)
bool learn_tick(int64_t layer) {
    if (layer < 0 || layer >= kLayerMultCap) return false;
    std::lock_guard<std::mutex> lk(g_sh_mu);
    if (!g_sh_loaded) shadow_load_locked();
    LearnLayer& L = g_sh[layer];
    if (!L.settled) return true;
    const float m = g_layer_mult[layer].load(std::memory_order_relaxed);
    if (std::fabs(m - L.mult_at_settle) <= 0.10f * std::max(L.mult_at_settle, 1e-3f)) return false;
    const float was = L.mult_at_settle;
    const bool fd = L.fast_done;
    L = LearnLayer();
    L.fast_done = fd;
    std::fprintf(stderr, "strata serve: layer learn: layer %lld woke (its threshold moved from x%.2f to x%.2f): learning again until it settles\n", (long long) layer, (double) was, (double) m);
    shadow_save_locked();
    return true;
}
bool learn_active(int64_t layer) { return learn_mode() == 2 && learn_tick(layer); }   // FULL: a layer still learning runs exact
// one measurement: sk = |exact|^2, us = |used - exact|^2, w = the pick's router weight
void learn_add(int64_t layer, double sk, double us, float w) {
    std::lock_guard<std::mutex> lk(g_sh_mu);
    LearnLayer& L = g_sh[layer];
    if (L.settled) return;
    const double xv = (double) w * w * sk;                            // the layer's cost of dropping this pick
    ++L.n;
    const double dlt = xv - L.mean;
    L.mean += dlt / (double) L.n;
    L.m2 += dlt * (xv - L.mean);
    L.sk += sk; L.us += us; L.wsk += xv; L.wus += (double) w * w * us;
    if (L.n >= 64 && !L.fast_done) { L.fast_done = true; shadow_save_locked(); }
    if (L.n < 64) return;
    const double se = std::sqrt(L.m2 / (double) (L.n - 1) / (double) L.n);   // standard error of the mean
    if (se <= 0.10 * L.mean || L.n >= 4096) {
        L.settled = true;
        L.mult_at_settle = g_layer_mult[layer].load(std::memory_order_relaxed);
        std::fprintf(stderr, "strata serve: layer learn (%s): layer %lld settled after %u picks%s: weighted skip error %.4g (+-%.1f%%), used/skip error ratio %.3f\n",
                     learn_mode() == 2 ? "full" : "sample", (long long) layer, L.n, L.n >= 4096 ? " (capped)" : "", std::sqrt(L.mean), 100.0 * se / std::max(L.mean, 1e-30), L.sk > 0 ? L.us / L.sk : 1.0);
        shadow_save_locked();
        g_mult_gen.fetch_add(1, std::memory_order_relaxed);   // the stand-in budgets follow the measured cost: they are pushed again
    }
}
// FULL: one missed pick the CPU computed exactly anyway: row = its output (Hout floats), x = the layer's input activation, w = its router weight
void learn_note(int64_t layer, int expert, const float* x, const float* row, int64_t n, float w) {
    double sk = 0;
    for (int64_t i = 0; i < n; ++i) sk += (double) row[i] * row[i];
    double us = sk;                                                  // dropping it: the whole output is the error
    static thread_local std::vector<float> cp;
    cp.assign((size_t) n, 0.0f);
    if (lowrank_apply(layer, expert, x, cp.data(), n)) {             // a copy of this expert exists: its error beside it
        us = 0;
        for (int64_t i = 0; i < n; ++i) { const double d = (double) cp[(size_t) i] - row[i]; us += d * d; }
    }
    learn_add(layer, sk, us, w);
}
// SAMPLE: does this layer take an exact sample in this window?  every 6th window (staggered by layer) until its first 64 samples - once, ever - then every 16th; none once settled
bool sample_want(int64_t layer) {
    if (learn_mode() != 1 || layer < 0 || layer >= kLayerMultCap) return false;
    const uint32_t tick = g_sh_tick[layer].fetch_add(1, std::memory_order_relaxed);
    if (!learn_tick(layer)) return false;
    bool fd;
    { std::lock_guard<std::mutex> lk(g_sh_mu); fd = g_sh[layer].fast_done; }
    return !fd ? ((tick + (uint32_t) layer * 5u) % 6u) == 0 : ((tick + (uint32_t) layer) & 15u) == 0;
}

// ---- STRATA_LAYER_STATS=1 (opt-in diagnostic): per depth band, how the routed picks were served: VRAM hit / PCIe or another GPU / CPU exact / skipped.  Off: one branch per pick. ----
std::atomic<uint64_t> g_ls[kLayerMultCap][4];
std::atomic<uint32_t> g_ls_calls{0};
// E11: the slot-demand picks counted and the ones a looped extra pass left out (STRATA_LOOP_SLOTS): printed with the layer stats
std::atomic<uint64_t> g_ls_counted{0}, g_ls_not_counted{0};
bool ls_stats_on() { static const bool on = [] { const char* e = std::getenv("STRATA_LAYER_STATS"); return e != nullptr && e[0] == '1'; }(); return on; }
bool slot_share_on() { static const bool on = [] { const char* e = std::getenv("STRATA_SLOT_SHARE"); return e != nullptr && e[0] == '1'; }(); return on; }
bool cross_swap_on() { static const bool on = [] { const char* e = std::getenv("STRATA_CROSS_SWAP"); return e == nullptr || e[0] != '0'; }(); return on; }   // on by default (24 Nov); =0 turns it off
bool ls_on() { return ls_stats_on() || slot_share_on() || cross_swap_on(); }
static thread_local bool t_ls_counts = true;   // expert_dispatch_set_counting (a looped extra pass: false)
// once the cross-layer swap has settled it reads only ratios (each layer's share of its own picks), so the counters need only a sample: every 16th window
// (ls_set_sampled(true)); a wake goes back to every window.  The counts stay comparable between layers, so the shares - and the wake test - are unbiased.
std::atomic<uint32_t> g_ls_win{0};
std::atomic<uint32_t> g_ls_mask{0};
void ls_set_sampled(bool on) { g_ls_mask.store(on ? 15u : 0u, std::memory_order_relaxed); }
void ls_note(int64_t layer, int32_t kind) {
    if (layer < 0 || layer >= kLayerMultCap) return;
    if ((g_ls_win.load(std::memory_order_relaxed) & g_ls_mask.load(std::memory_order_relaxed)) != 0) return;   // a window outside the sample
    g_ls[layer][kind == -2 ? 3 : kind == -1 ? 2 : kind == 0 ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
}
void ls_report(size_t n_layers) {   // every 1024 windows, from the last layer: six depth bands
    g_ls_win.fetch_add(1, std::memory_order_relaxed);   // the window count the sampled counters follow (ls_report runs once per window, at the last layer)
    if (!ls_stats_on() || (g_ls_calls.fetch_add(1, std::memory_order_relaxed) & 1023u) != 1023u) return;
    std::fprintf(stderr, "strata serve: slot demand: %llu picks counted, %llu left out by the loop's counting switch (STRATA_LOOP_SLOTS)\n",
                 (unsigned long long) g_ls_counted.load(std::memory_order_relaxed), (unsigned long long) g_ls_not_counted.load(std::memory_order_relaxed));
    std::fprintf(stderr, "strata serve: layer stats (picks per depth band: VRAM hit / PCIe / CPU exact / skipped, and the share each is of the band's picks):\n");
    const size_t bands = 6, per = (n_layers + bands - 1) / bands;
    for (size_t b = 0; b < bands; ++b) {
        uint64_t v[4] = {0, 0, 0, 0};
        const size_t lo = b * per, hi = std::min(n_layers, lo + per);
        for (size_t l = lo; l < hi; ++l) for (int k = 0; k < 4; ++k) v[k] += g_ls[l][k].load(std::memory_order_relaxed);
        const double t = (double) (v[0] + v[1] + v[2] + v[3]);
        if (t <= 0 || lo >= hi) continue;
        std::fprintf(stderr, "  layers %2zu-%2zu: %9llu %8llu %8llu %8llu   (%4.1f%% / %4.1f%% / %4.1f%% / %4.1f%%)\n", lo, hi - 1, (unsigned long long) v[0], (unsigned long long) v[1],
                     (unsigned long long) v[2], (unsigned long long) v[3], 100.0 * v[0] / t, 100.0 * v[1] / t, 100.0 * v[2] / t, 100.0 * v[3] / t);
    }
    // every layer, cumulative: two reports' difference is that stretch's, and the layer's kind (attention or not) is the reader's to apply
    std::string line = "strata serve: layer stats by layer (cumulative; layer:VRAM/PCIe/CPU/skipped):";
    for (size_t l = 0; l < n_layers && l < (size_t) kLayerMultCap; ++l) {
        char one[96];
        std::snprintf(one, sizeof one, " %zu:%llu/%llu/%llu/%llu", l, (unsigned long long) g_ls[l][0].load(std::memory_order_relaxed),
                      (unsigned long long) g_ls[l][1].load(std::memory_order_relaxed), (unsigned long long) g_ls[l][2].load(std::memory_order_relaxed),
                      (unsigned long long) g_ls[l][3].load(std::memory_order_relaxed));
        line += one;
    }
    std::fprintf(stderr, "%s\n", line.c_str());
}

// ---- STRATA_SLOT_SHARE=1 (opt-in): the VRAM slots follow the layers' non-skippable misses, as RATIOS.  A pick that is served from VRAM, or skipped (a low-weight miss the weight rule drops for free), does not
// need a slot; a pick the CPU computes or PCIe fetches does.  Per layer: nsm_l = (PCIe + CPU exact picks) / all its picks - a share of its own picks, no absolute count - and the layer's factor is
// nsm_l over the mean of nsm over the layers (clamped 0.5..2).  The swap ranks experts by their decayed usage across all layers; each round's newly drained usage of layer l is scaled by its factor,
// so the layers that miss more of what cannot be skipped earn a larger share of the slots, and no layer is given a fixed number.  Until a layer has enough picks its factor is 1.
float g_slot_f[kLayerMultCap];                 // the layers' factors in use
double g_slot_nsm_settle[kLayerMultCap];       // the non-skippable-miss shares the factors settled on
float g_slot_prev[kLayerMultCap];
bool g_slot_settled = false, g_slot_loaded = false;
int g_slot_calm = 0;
std::mutex g_slot_mu;
std::atomic<uint32_t> g_slot_rounds{0};
std::string slot_path() { return (std::filesystem::path(g_live_path).parent_path() / "slot-share.bin").string(); }
// shares nsm_l (-1: too few picks yet) and the factors from them, from the cumulative per-layer counters
void slot_share_compute(int n_layers, float* f, double* nsm) {
    double sum = 0; int cnt = 0;
    for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) {
        double v[4];
        for (int k = 0; k < 4; ++k) v[k] = (double) g_ls[l][k].load(std::memory_order_relaxed);
        const double t = v[0] + v[1] + v[2] + v[3];
        nsm[l] = t >= 4000.0 ? (v[1] + v[2]) / t : -1.0;
        if (nsm[l] >= 0) { sum += nsm[l]; ++cnt; }
    }
    const double mean = cnt > 0 ? sum / cnt : 0.0;
    for (int l = 0; l < n_layers && l < kLayerMultCap; ++l)
        f[l] = (nsm[l] < 0 || mean <= 0.0) ? 1.0f : (float) std::min(2.0, std::max(0.5, nsm[l] / mean));
}
// "SSH2": u32 magic, u32 layers (clamped to the table), u64 model identity, u8 settled, factors, shares.  "SSH1" (no layer count, no identity) is not read.
constexpr uint32_t kSlotMagic = 0x32485353u;          // "SSH2"
constexpr uint32_t kSlotLegacyMagic = 0x31485353u;    // "SSH1"
void slot_save_locked() {
    if (g_live_path.empty() || !learned_identity().known) return;
    const LearnedIdentity& id = learned_identity();
    const uint32_t mg = kSlotMagic, nl = (uint32_t) std::min<int64_t>(id.n_layers, kLayerMultCap);
    const uint64_t fp = id.fp;
    const uint8_t st = g_slot_settled ? 1 : 0;
    const bool ok = write_file_atomic(slot_path(), [&](FILE* f) {
        return put_bytes(f, &mg, 4, 1) && put_bytes(f, &nl, 4, 1) && put_bytes(f, &fp, sizeof fp, 1) && put_bytes(f, &st, 1, 1) &&
               put_bytes(f, g_slot_f, sizeof(float), nl) && put_bytes(f, g_slot_nsm_settle, sizeof(double), nl);
    });
    if (!ok) std::fprintf(stderr, "strata serve: slot share: could not write %s (the file is unchanged)\n", slot_path().c_str());
}
void slot_load_locked() {
    g_slot_loaded = true;
    for (int l = 0; l < kLayerMultCap; ++l) { g_slot_f[l] = 1.0f; g_slot_prev[l] = 1.0f; g_slot_nsm_settle[l] = -1.0; }
    if (g_live_path.empty() || !learned_identity().known) return;
    const LearnedIdentity& id = learned_identity();
    const int n_sh = (int) std::min<int64_t>(id.n_layers, kLayerMultCap);
    FILE* f = std::fopen(slot_path().c_str(), "rb");
    if (f == nullptr) return;
    uint32_t mg = 0, nl = 0; uint8_t st = 0;
    uint64_t fp = 0;
    float ff[kLayerMultCap]; double nn[kLayerMultCap];
    const bool got_head = std::fread(&mg, 4, 1, f) == 1 && std::fread(&nl, 4, 1, f) == 1;
    const bool legacy = got_head && mg == kSlotLegacyMagic;   // SSH1: no identity; read only for the shape that wrote it
    if (!got_head || (!legacy && mg != kSlotMagic)) {
        std::fclose(f);
        if (got_head) std::fprintf(stderr, "strata serve: slot share: %s is not a slot-share file: starting fresh\n", slot_path().c_str());
        return;
    }
    const bool head_ok = legacy ? (learned_legacy_shape(id) && nl == (uint32_t) kLayerMultCap)
                                : (std::fread(&fp, sizeof fp, 1, f) == 1 && fp == id.fp && (int) nl == n_sh);
    if (!head_ok || std::fread(&st, 1, 1, f) != 1) {
        std::fclose(f);
        std::fprintf(stderr, "strata serve: slot share: %s is for another model or shape: ignored, starting fresh\n", slot_path().c_str());
        return;
    }
    const bool ok = std::fread(ff, sizeof(float), (size_t) n_sh, f) == (size_t) n_sh && std::fread(nn, sizeof(double), (size_t) n_sh, f) == (size_t) n_sh;
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "strata serve: slot share: %s is incomplete (shorter than its header says): rejected, starting fresh\n", slot_path().c_str());
        return;
    }
    for (int l = 0; l < n_sh; ++l) { g_slot_f[l] = ff[l]; g_slot_prev[l] = ff[l]; g_slot_nsm_settle[l] = nn[l]; }
    g_slot_settled = st != 0;
    if (legacy) std::fprintf(stderr, "strata serve: legacy %s imported for this model; re-saved keyed\n", slot_path().c_str());
    std::fprintf(stderr, "strata serve: slot share: state loaded from %s (%s)\n", slot_path().c_str(), g_slot_settled ? "settled: the shares are applied, nothing is recomputed" : "still learning");
}

bool skipcnt_on() { static const bool on = [] { const char* e = std::getenv("STRATA_LOWRANK"); return e != nullptr && e[0] == '1'; }(); return on; }   // only the copy sidecar reads the per-expert skip counts
void layer_skip_note(int64_t layer, int expert) {
    if (!skipcnt_on() || layer < 0 || layer >= kLayerMultCap || expert < 0 || expert >= kMaxExperts) return;
    g_skipcnt[layer][expert].fetch_add(1, std::memory_order_relaxed);
}
void layer_live_note(int64_t layer, float w) {
    if (layer < 0 || layer >= kLayerMultCap || !(w > 0.0f)) return;
    const int b = live_bin((double) w);
    g_lhist[layer][b].fetch_add(1, std::memory_order_relaxed);
    g_lwsum[layer][b].fetch_add((uint64_t) ((double) w * 1e6), std::memory_order_relaxed);
}
// "LLH2": u32 magic, u32 layers, u32 bins, u64 model identity, then per layer the counts and the weight sums.  "LLH1" (no identity) is read only
// for this model's layers and bins, and is saved as LLH2 at the next save.
constexpr uint32_t kLiveMagic = 0x32484c4cu;         // "LLH2"
constexpr uint32_t kLiveLegacyMagic = 0x31484c4cu;   // "LLH1"
constexpr uint32_t kSkipMagic = 0x324b534cu;         // "LSK2": layer-skips.bin with the model identity (read by tools/lowrank_fit.py)
bool layer_live_save() {
    if (g_live_path.empty() || g_live_layers < 1 || !learned_identity().known) return false;
    const uint32_t magic = kLiveMagic, nl = (uint32_t) g_live_layers, nb = (uint32_t) kBins;
    const uint64_t fp = learned_identity().fp;
    std::vector<uint32_t> cnt((size_t) kBins); std::vector<uint64_t> ws((size_t) kBins);
    const bool ok = write_file_atomic(g_live_path, [&](FILE* f) {
        if (!put_bytes(f, &magic, 4, 1) || !put_bytes(f, &nl, 4, 1) || !put_bytes(f, &nb, 4, 1) || !put_bytes(f, &fp, sizeof fp, 1)) return false;
        for (int l = 0; l < g_live_layers; ++l) {
            for (int b = 0; b < kBins; ++b) { cnt[(size_t) b] = g_lhist[l][b].load(std::memory_order_relaxed); ws[(size_t) b] = g_lwsum[l][b].load(std::memory_order_relaxed); }
            if (!put_bytes(f, cnt.data(), 4, (size_t) kBins) || !put_bytes(f, ws.data(), 8, (size_t) kBins)) return false;
        }
        return true;
    });
    if (!ok) std::fprintf(stderr, "strata serve: layer live: could not write %s (the file is unchanged)\n", g_live_path.c_str());
    if (skipcnt_on() && learned_identity().known) {   // the skip counts: <dir>/layer-skips.bin, "LSK2", layers, experts, u64 model identity, u32 [layers][experts]
        const std::string sp = (std::filesystem::path(g_live_path).parent_path() / "layer-skips.bin").string();
        const int ne = g_skip_ne.load(std::memory_order_relaxed);
        const uint32_t m2 = kSkipMagic, nl2 = (uint32_t) g_live_layers, ne2 = (uint32_t) ne;   // the model's columns
        const uint64_t fp2 = learned_identity().fp;
        std::vector<uint32_t> row((size_t) ne);
        const bool ok2 = write_file_atomic(sp, [&](FILE* g) {
            if (!put_bytes(g, &m2, 4, 1) || !put_bytes(g, &nl2, 4, 1) || !put_bytes(g, &ne2, 4, 1) || !put_bytes(g, &fp2, sizeof fp2, 1)) return false;
            for (int l = 0; l < g_live_layers; ++l) {
                for (int e = 0; e < ne; ++e) row[(size_t) e] = g_skipcnt[l][e].load(std::memory_order_relaxed);
                if (!put_bytes(g, row.data(), 4, (size_t) ne)) return false;
            }
            return true;
        });
        if (!ok2) std::fprintf(stderr, "strata serve: layer live: could not write %s (the file is unchanged)\n", sp.c_str());
    }
    return ok;
}
// `path`: where the histogram lives between runs; loaded now when it matches the model, saved periodically and at exit.
void layer_live_persist(const std::string& path, int n_layers) {
    g_live_path = path;
    g_live_layers = std::min(n_layers, kLayerMultCap);
    const LearnedIdentity& id = learned_identity();
    if (!id.known) std::fprintf(stderr, "strata serve: layer live: the model identity is unknown: %s is neither loaded nor saved\n", path.c_str());
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f != nullptr && id.known) {
        uint32_t magic = 0, nl = 0, nb = 0;
        uint64_t fp = 0;
        const bool got_head = std::fread(&magic, 4, 1, f) == 1 && std::fread(&nl, 4, 1, f) == 1 && std::fread(&nb, 4, 1, f) == 1 &&
                              (magic != kLiveMagic || std::fread(&fp, sizeof fp, 1, f) == 1);
        const bool v2 = got_head && magic == kLiveMagic, legacy = got_head && magic == kLiveLegacyMagic;
        const bool shape = (int) nl == g_live_layers && (int) nb == kBins;
        if (!got_head) {
            std::fclose(f);
            std::fprintf(stderr, "strata serve: layer live: %s is incomplete (shorter than its header says): rejected, starting fresh\n", path.c_str());
        } else if (!v2 && !legacy) {
            std::fclose(f);
            std::fprintf(stderr, "strata serve: layer live: %s is not a layer histogram: starting fresh\n", path.c_str());
        } else if (v2 && fp != id.fp) {
            std::fclose(f);
            std::fprintf(stderr, "strata serve: layer live: %s is for another model: ignored, starting fresh\n", path.c_str());
        } else if (!shape || (legacy && !learned_legacy_shape(id))) {
            std::fclose(f);
            std::fprintf(stderr, "strata serve: layer live: %s is for another model or shape (layers or bins): ignored, starting fresh\n", path.c_str());
        } else {
            // read everything first: a short file is rejected as a whole (the histogram stays empty)
            std::vector<uint32_t> hc((size_t) kBins * (size_t) g_live_layers); std::vector<uint64_t> hw((size_t) kBins * (size_t) g_live_layers);
            bool ok = true;
            for (int l = 0; l < g_live_layers && ok; ++l) {
                ok = std::fread(&hc[(size_t) l * kBins], 4, (size_t) kBins, f) == (size_t) kBins && std::fread(&hw[(size_t) l * kBins], 8, (size_t) kBins, f) == (size_t) kBins;
            }
            std::fclose(f);
            if (ok) {
                for (int l = 0; l < g_live_layers; ++l)
                    for (int b = 0; b < kBins; ++b) { g_lhist[l][b].store(hc[(size_t) l * kBins + b], std::memory_order_relaxed); g_lwsum[l][b].store(hw[(size_t) l * kBins + b], std::memory_order_relaxed); }
                if (legacy) std::fprintf(stderr, "strata serve: legacy %s imported for this model; re-saved keyed\n", path.c_str());
                std::fprintf(stderr, "strata serve: layer live: %s loaded: the thresholds start from where the last run left off\n", path.c_str());
            } else {
                std::fprintf(stderr, "strata serve: layer live: %s is incomplete (shorter than its header says): rejected, starting fresh\n", path.c_str());
            }
        }
    } else if (f != nullptr) {
        std::fclose(f);
    }
    static bool registered = false;
    if (!registered) { registered = true; std::atexit([] { layer_live_save(); }); }
}
// Every 64 windows, at layer 0: the shape, the scale c that keeps the flat rule's skip count, then the multipliers c * shape_l / tau.
void layer_live_refresh(int n_layers, double tau) {
    if (!g_live_on.load(std::memory_order_relaxed) || n_layers < 1 || n_layers > kLayerMultCap || tau <= 0.0) return;
    const uint32_t win = g_live_win.fetch_add(1, std::memory_order_relaxed);
    if ((win & (g_live_settled.load(std::memory_order_relaxed) ? 1023u : 63u)) != 0) return;
    if (win > 0 && (win & 4095u) == 0)   // forget slowly: halve the counts every 4096 windows
        if (skipcnt_on()) for (int l = 0; l < n_layers; ++l) for (int e = 0; e < kMaxExperts; ++e) g_skipcnt[l][e].store(g_skipcnt[l][e].load(std::memory_order_relaxed) / 2, std::memory_order_relaxed);
    if (win > 0 && (win & 4095u) == 0)
        for (int l = 0; l < n_layers; ++l) for (int b = 0; b < kBins; ++b) {
            g_lhist[l][b].store(g_lhist[l][b].load(std::memory_order_relaxed) / 2, std::memory_order_relaxed);
            g_lwsum[l][b].store(g_lwsum[l][b].load(std::memory_order_relaxed) / 2, std::memory_order_relaxed);
        }
    double target = 0.0, total = 0.0;
    std::vector<double> n_l((size_t) n_layers, 0.0), m10((size_t) n_layers, 0.0);
    for (int l = 0; l < n_layers; ++l) {
        target += hist_below(l, tau);
        double n = 0.0;
        for (int b = 0; b < kBins; ++b) n += (double) g_lhist[l][b].load(std::memory_order_relaxed);
        n_l[(size_t) l] = n; total += n;
        if (n >= 100.0) {   // the mean weight of the weakest 10% of this layer's picks
            const double want = 0.10 * n;
            double c = 0.0, ws = 0.0;
            for (int b = 0; b < kBins && c < want; ++b) {
                const double cb = (double) g_lhist[l][b].load(std::memory_order_relaxed), wb = (double) g_lwsum[l][b].load(std::memory_order_relaxed) * 1e-6;
                if (cb <= 0.0) continue;
                const double take = std::min(cb, want - c);
                c += take; ws += wb * (take / cb);
            }
            m10[(size_t) l] = c > 0.0 ? ws / c : 0.0;
        }
    }
    if (const float sh = g_live_share.load(std::memory_order_relaxed); sh > 0.0f) target = (double) sh * total;   // system-driven: skip this share of the missed picks, whatever the flat threshold would skip
    if (total < 2000.0 || target < 20.0) {              // too few weights seen yet: every layer keeps the configured threshold
        if (win == 0 || win == 64 || win == 256 || win == 1024) std::fprintf(stderr, "strata serve: layer live: collecting (window %u, %.0f missed-expert weights seen, %.0f below %.4f, %d layers)\n", win, total, target, tau, n_layers);
        return;
    }
    std::vector<double> shape((size_t) n_layers, 1.0);
    double msum = 0.0; int mcnt = 0;
    for (int l = 0; l < n_layers; ++l) if (m10[(size_t) l] > 0.0) { msum += m10[(size_t) l]; ++mcnt; }
    const double mmean = mcnt > 0 ? msum / mcnt : 0.0;
    bool from_table = false;
    for (int l = 0; l < n_layers; ++l) {
        const float tsh = g_lshape[l].load(std::memory_order_relaxed);
        if (tsh > 0.0f) { shape[(size_t) l] = tsh; from_table = true; }
        else if (m10[(size_t) l] > 0.0 && mmean > 0.0) shape[(size_t) l] = std::min(4.0, std::max(0.25, mmean / m10[(size_t) l]));
    }
    double lo = 1e-4, hi = 0.5;
    for (int it = 0; it < 40; ++it) {
        const double c = std::sqrt(lo * hi);
        double f = 0.0;
        for (int l = 0; l < n_layers; ++l) f += hist_below(l, c * shape[(size_t) l]);
        (f < target ? lo : hi) = c;
    }
    const double c = std::sqrt(lo * hi);
    float mn = 1e9f, mx = 0.0f, delta = 0.0f;
    g_mult_layers.store(n_layers, std::memory_order_relaxed);
    static std::atomic<bool> g_first{true};
    const bool first = g_first.exchange(false, std::memory_order_relaxed);
    float nv[kLayerMultCap];
    for (int l = 0; l < n_layers; ++l) {
        const float target_m = (float) (c * shape[(size_t) l] / tau);
        const float old = g_layer_mult[l].load(std::memory_order_relaxed);
        nv[l] = first ? target_m : 0.7f * old + 0.3f * target_m;   // smoothed: one noisy window cannot move a threshold much
        delta = std::max(delta, std::fabs(nv[l] - old) / std::max(old, 1e-3f));
        mn = std::min(mn, nv[l]); mx = std::max(mx, nv[l]);
    }
    const bool was = g_live_settled.load(std::memory_order_relaxed);
    // settled and still: keep the thresholds exactly as they are (nothing is stored, the generation does not move, whoever copied them elsewhere has nothing to ask again)
    if (!(was && delta <= 0.03f)) {
        for (int l = 0; l < n_layers; ++l) g_layer_mult[l].store(nv[l], std::memory_order_relaxed);
        g_mult_gen.fetch_add(1, std::memory_order_relaxed);
    }
    {   // settle: no layer moved more than 3% over 6 re-solves in a row -> stop feeding and re-solving at the full rate; a move of more than 10% wakes it again
        if (!first && delta < 0.03f) g_live_calm.fetch_add(1, std::memory_order_relaxed); else if (delta > 0.10f || first) g_live_calm.store(0, std::memory_order_relaxed);
        const bool now = g_live_calm.load(std::memory_order_relaxed) >= 6 && !(was && delta > 0.10f);
        if (was && delta > 0.10f) g_live_calm.store(0, std::memory_order_relaxed);
        g_live_settled.store(now, std::memory_order_relaxed);
        if (now != was) std::fprintf(stderr, "strata serve: layer live: thresholds %s (window %u, largest move %.1f%%)\n", now ? "settled: the histogram is now sampled 1 window in 16, re-solved every 1024, and nothing is rewritten while it stays within 3%" : "moving again", win, 100.0 * (double) delta);
    }
    static std::atomic<uint32_t> g_refreshes{0};
    if (const uint32_t r = g_refreshes.fetch_add(1, std::memory_order_relaxed); r == 0 || (r % 64) == 0)
        std::fprintf(stderr, "strata serve: layer live: thresholds %.4f..%.4f (x%.2f..x%.2f of tau %.4f) from %s, the same skip count as the flat rule (%.0f weights seen, window %u)\n",
                     mn * tau, mx * tau, (double) mn, (double) mx, tau, from_table ? "the table's shape" : "the router's own weights", total, win);
    if ((win & 1023u) == 0 && win > 0) layer_live_save();
}
bool layer_sens_load(const char* path, int n_layers, std::string& err) {
    std::ifstream in(path);
    if (!in) { err = std::string("cannot read ") + path; return false; }
    std::vector<float> v;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] == '#') continue;
        std::istringstream ls(line);
        float x;
        while (ls >> x) v.push_back(x);
    }
    if ((int) v.size() < n_layers) { err = "the file has " + std::to_string(v.size()) + " numbers for " + std::to_string(n_layers) + " layers"; return false; }
    std::vector<float> stat;   // a table with two numbers a layer (sensitivity, then the live statistic on the capture it measured) calibrates STRATA_LAYER_LIVE
    if ((int) v.size() >= 2 * n_layers) { stat.assign(n_layers, 0.0f); for (int l = 0; l < n_layers; ++l) { stat[(size_t) l] = v[(size_t) (2 * l + 1)]; v[(size_t) l] = v[(size_t) (2 * l)]; } }
    v.resize((size_t) n_layers);
    double mean = 0.0;
    for (float x : v) mean += std::max(x, 1e-6f);
    mean /= n_layers;
    std::vector<float> m((size_t) n_layers);
    double msum = 0.0;
    for (int l = 0; l < n_layers; ++l) {
        m[(size_t) l] = std::min(4.0f, std::max(0.25f, (float) (mean / std::max(v[(size_t) l], 1e-6f))));
        msum += m[(size_t) l];
    }
    for (float& x : m) x = (float) (x * n_layers / msum);   // mean 1 after the clamp, so the average threshold stays tau
    layer_mult_init();
    g_mult_layers.store(n_layers, std::memory_order_relaxed);
    for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) {
        g_layer_mult[l].store(m[(size_t) l], std::memory_order_relaxed);
        g_lshape[l].store((float) std::min(4.0, std::max(0.25, mean / std::max((double) v[(size_t) l], 1e-6))), std::memory_order_relaxed);
    }
    g_earned.store(true, std::memory_order_relaxed);   // a complete table: the layers have earned their thresholds
    g_mult_gen.fetch_add(1, std::memory_order_relaxed);
    return true;
}
void layer_earn_set(bool on) { g_earn.store(on, std::memory_order_relaxed); }
bool layer_earned() { return !g_earn.load(std::memory_order_relaxed) || g_earned.load(std::memory_order_relaxed); }
// The multipliers' shape alone, mean 1 over the layers: what the per-layer stand-in budget uses (its overall level is the user's budget, not the skip threshold's).

/// A skipped missed expert's output from its low-rank copy (row = Hout floats, the raw expert output the router weight is applied to later); false when there is no copy (the row stays zero).
void lowrank_set_shape(int64_t n_embd, int64_t n_ff, int64_t n_expert, int64_t n_layers) {
    g_lr_nembd.store(n_embd, std::memory_order_relaxed);
    g_lr_nff.store(n_ff, std::memory_order_relaxed);
    g_lr_nexp.store(n_expert, std::memory_order_relaxed);
    g_lr_nlayers.store(n_layers, std::memory_order_relaxed);
}
// The model identity (session_model_fingerprint, as LAL1 keys it): an LRC2 file is loaded only with this identity.  Set before decode.
void lowrank_set_model(uint64_t fp) {
    std::lock_guard<std::mutex> lk(g_lr_mu);
    g_lr_model = fp;
}
void layer_skip_set_experts(int n_expert) {
    g_skip_ne.store(n_expert >= 1 && n_expert <= kMaxExperts ? n_expert : kMaxExperts, std::memory_order_relaxed);
}

bool lowrank_apply(int64_t layer, int expert, const float* x, float* row, int64_t hout) {
    if (g_lr_on.load(std::memory_order_relaxed) < 0) {
        const char* e = std::getenv("STRATA_LOWRANK");
        g_lr_on.store(e != nullptr && e[0] == '1' && !g_live_path.empty() ? 1 : 0, std::memory_order_relaxed);
    }
    const int64_t nd = g_lr_nembd.load(std::memory_order_relaxed), nf = g_lr_nff.load(std::memory_order_relaxed);
    if (g_lr_on.load(std::memory_order_relaxed) != 1 || nd <= 0 || hout != nd) return false;   // no shape set, or not this model's output width
    const uint32_t calls = g_lr_calls.fetch_add(1, std::memory_order_relaxed);
    const LowrankCopy* lc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_lr_mu);
        if (calls >= g_lr_next_check.load(std::memory_order_relaxed)) {   // looks at the file again: often while copies are arriving, rarely once it has been quiet
            lr_reload_locked((std::filesystem::path(g_live_path).parent_path() / "lowrank.bin").string());
            g_lr_next_check.store(calls + (g_lr_quiet >= 3 ? (1u << 20) : 4096u), std::memory_order_relaxed);
        }
        const auto it = g_lr.find((uint32_t) layer << 16 | (uint32_t) expert);
        if (it != g_lr.end()) lc = &it->second;
    }
    if (lc == nullptr) return false;
    const int r = lc->rank;
    static thread_local std::vector<float> t, g, u, h, t2;
    t.resize((size_t) r); g.resize((size_t) nf); u.resize((size_t) nf); h.resize((size_t) nf); t2.resize((size_t) r);
    lr_matvec(lc->ag.data(), r, (int) nd, x, t.data());
    lr_matvec(lc->bg.data(), (int) nf, r, t.data(), g.data());
    lr_matvec(lc->au.data(), r, (int) nd, x, t.data());
    lr_matvec(lc->bu.data(), (int) nf, r, t.data(), u.data());
    for (int64_t i = 0; i < nf; ++i) h[(size_t) i] = g[(size_t) i] / (1.0f + std::exp(-g[(size_t) i])) * u[(size_t) i];
    lr_matvec(lc->ad.data(), r, (int) nf, h.data(), t2.data());
    lr_matvec(lc->bd.data(), (int) nd, r, t2.data(), row);
    if ((g_lr_served.fetch_add(1, std::memory_order_relaxed) & 4095u) == 0)
        std::fprintf(stderr, "strata serve: low-rank copies: %llu skipped picks served by a copy so far\n", (unsigned long long) g_lr_served.load(std::memory_order_relaxed));
    return true;
}
/// The per-layer stand-in budget multiplier (mean 1 over the layers that have it): from the MEASURED cost of dropping a pick in each settled layer (the learning's weighted skip error) - a layer where a
/// drop is expensive gets a tighter budget, a cheap one a looser one (x0.25..x2).  A layer that has not settled, or learning off: the weight shape (layer_mult_shape).
float layer_budget_shape(int64_t layer) {
    if (learn_mode() == 0 || layer < 0 || layer >= kLayerMultCap) return layer_mult_shape(layer);
    std::lock_guard<std::mutex> lk(g_sh_mu);
    if (!g_sh[layer].settled || g_sh[layer].mean <= 0.0) return layer_mult_shape(layer);
    double sum = 0; int cnt = 0;
    for (int l = 0; l < kLayerMultCap; ++l)
        if (g_sh[l].settled && g_sh[l].mean > 0.0) { sum += 1.0 / std::sqrt(g_sh[l].mean); ++cnt; }
    if (cnt == 0) return layer_mult_shape(layer);
    const double m = (1.0 / std::sqrt(g_sh[layer].mean)) / (sum / cnt);   // mean 1 over the settled layers
    return (float) std::min(2.0, std::max(0.25, m));
}

/// The swap's round drained `after - before` of newly wanted usage: scale each layer's share of it by its slot-share factor (ratios of non-skippable misses).  LEARNING: the factors are recomputed from the
/// per-layer counters every round; when no factor has moved more than 3% over 6 checks (one per 64 rounds) the shares SETTLE and are saved: nothing is recomputed any more, the settled factors are just applied.
/// A settled share wakes only if a layer's miss share has moved more than 10% from the one it settled on (checked every 4096 rounds).
void slot_share_apply(float* usage, const float* before, int n_layers, int n_expert) {
    if (!slot_share_on()) return;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    if (!g_slot_loaded) slot_load_locked();
    const uint32_t r = g_slot_rounds.fetch_add(1, std::memory_order_relaxed);
    if (g_slot_settled) {
        if ((r & 4095u) == 4095u) {
            float f[kLayerMultCap]; double nsm[kLayerMultCap];
            slot_share_compute(n_layers, f, nsm);
            double mv = 0.0;
            for (int l = 0; l < n_layers && l < kLayerMultCap; ++l)
                if (nsm[l] >= 0 && g_slot_nsm_settle[l] > 0) mv = std::max(mv, std::fabs(nsm[l] - g_slot_nsm_settle[l]) / g_slot_nsm_settle[l]);
            if (mv > 0.10) {
                g_slot_settled = false; g_slot_calm = 0;
                std::fprintf(stderr, "strata serve: slot share: woke (a layer's miss share moved %.0f%%): learning again\n", 100.0 * mv);
                slot_save_locked();
            }
        }
    } else {
        double nsm[kLayerMultCap];
        slot_share_compute(n_layers, g_slot_f, nsm);
        if ((r % 64u) == 63u) {
            double mv = 0.0; int have = 0;
            for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) { mv = std::max(mv, (double) std::fabs(g_slot_f[l] - g_slot_prev[l]) / std::max(1e-3f, g_slot_prev[l])); have += nsm[l] >= 0 ? 1 : 0; g_slot_prev[l] = g_slot_f[l]; }
            g_slot_calm = (have == n_layers && mv < 0.03) ? g_slot_calm + 1 : 0;
            if (g_slot_calm >= 6) {
                g_slot_settled = true;
                for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) g_slot_nsm_settle[l] = nsm[l];
                float lo = 1e9f, hi = 0.0f;
                for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) { lo = std::min(lo, g_slot_f[l]); hi = std::max(hi, g_slot_f[l]); }
                std::fprintf(stderr, "strata serve: slot share: settled at round %u: layers' factors x%.2f..x%.2f of the mean (non-skippable misses as a share of each layer's picks); nothing is recomputed now\n", r + 1, (double) lo, (double) hi);
                slot_save_locked();
            }
        }
    }
    for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) {
        const float f = g_slot_f[l];
        if (f == 1.0f) continue;
        float* u = usage + (size_t) l * (size_t) n_expert;
        const float* b = before + (size_t) l * (size_t) n_expert;
        for (int e = 0; e < n_expert; ++e) u[e] = b[e] + (u[e] - b[e]) * f;
    }
    if (r == 63) {
        float lo = 1e9f, hi = 0.0f;
        for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) { lo = std::min(lo, g_slot_f[l]); hi = std::max(hi, g_slot_f[l]); }
        std::fprintf(stderr, "strata serve: slot share: learning, round 64: layers' factors x%.2f..x%.2f of the mean\n", (double) lo, (double) hi);
    }
}
/// The layers' factors now (ratios: each layer's share of non-skippable misses over the mean, 0.5..2; 1 until a layer has enough picks), from the live per-layer counters.
int slot_share_factors(int n_layers, float* f) {   // returns how many layers had enough picks to have a real factor
    double nsm[kLayerMultCap];
    slot_share_compute(n_layers, f, nsm);
    int informed = 0;
    for (int l = 0; l < n_layers && l < kLayerMultCap; ++l) informed += nsm[l] >= 0 ? 1 : 0;
    return informed;
}
// ---- the layout weights (STRATA_LAYOUT_BY_MISS, on by default): each layer's share of the cache's slots at the NEXT start.  The cache's slots are laid out from the profile's order, and a slot keeps its
// layer's expert size, so a layer that is short of slots stays short for the whole run (a swap never moves one between layers of different expert sizes).  The weights are ratios with a mean of 1; the live
// miss factors (a layer's share of non-skippable misses over the mean) update them with damping: next = used x sqrt(factor), kept between 0.5 and 3 and renormalised, so a layer that still misses more than
// average gets more slots next time and they stop moving when the miss shares are equal.  File: "LLW1", n layers, n floats.
std::mutex g_layout_mu;
std::vector<float> g_layout_used;
std::vector<float> g_layout_written;   // what the file holds now (read at start, then each write): a save that would move no layer by more than 3% is skipped
std::string g_layout_path;
void layout_weights_init(const std::string& path, int n_layers, std::vector<float>& w) {
    std::lock_guard<std::mutex> lk(g_layout_mu);
    g_layout_path = path;
    w.assign((size_t) n_layers, 1.0f);
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        uint32_t mg = 0, n = 0;
        if (std::fread(&mg, 4, 1, f) == 1 && std::fread(&n, 4, 1, f) == 1 && mg == 0x31574c4cu && n == (uint32_t) n_layers) {
            std::vector<float> t((size_t) n);
            if (std::fread(t.data(), 4, (size_t) n, f) == (size_t) n) w = t;   // whole or nothing: a short file keeps the ones
            else std::fprintf(stderr, "strata serve: layer weights: %s is incomplete (shorter than its header says): rejected, starting from ones\n", path.c_str());
        }
        std::fclose(f);
    }
    g_layout_used = w;
    g_layout_written = w;
}
void layout_weights_save(int n_layers, const float* fac) {
    std::lock_guard<std::mutex> lk(g_layout_mu);
    if (g_layout_path.empty() || (int) g_layout_used.size() != n_layers) return;
    std::vector<float> nx((size_t) n_layers);
    double sum = 0.0;
    for (int l = 0; l < n_layers; ++l) { nx[(size_t) l] = std::min(3.0f, std::max(0.5f, g_layout_used[(size_t) l] * std::sqrt(std::max(0.01f, fac[l])))); sum += nx[(size_t) l]; }
    const float mean = (float) (sum / n_layers);
    for (float& x : nx) x /= mean;
    double mv = 0.0;
    if ((int) g_layout_written.size() == n_layers)
        for (int l = 0; l < n_layers; ++l) mv = std::max(mv, (double) std::fabs(nx[(size_t) l] - g_layout_written[(size_t) l]) / std::max(1e-3, (double) g_layout_written[(size_t) l]));
    else mv = 1.0;
    if (mv <= 0.03) return;   // settled: no layer would move by more than 3%, nothing is written
    const uint32_t mg = 0x31574c4cu, n = (uint32_t) n_layers;
    const bool ok = write_file_atomic(g_layout_path, [&](FILE* f) {
        return put_bytes(f, &mg, 4, 1) && put_bytes(f, &n, 4, 1) && put_bytes(f, nx.data(), 4, (size_t) n_layers);
    });
    if (!ok) std::fprintf(stderr, "strata serve: layer weights: could not write %s (the file is unchanged)\n", g_layout_path.c_str());
    else g_layout_written = nx;
}
// The settled layout as the next start's weights: the live cross-layer swap moves one slot at a time from a colder expert to a hotter one and stops when no move pays, so
// the layer counts it settles at are the layout worth starting from.  Replaces the compounding update (used x sqrt(miss factor) at every start), which kept growing a
// layer that misses more than average until the x3 cap whether or not its extra slots helped.  A fixed point by construction: the same settle writes nothing (3% rule).
void layout_weights_save_counts(int n_layers, const int* cnt) {
    std::lock_guard<std::mutex> lk(g_layout_mu);
    if (g_layout_path.empty() || n_layers <= 0) return;
    double sum = 0.0;
    for (int l = 0; l < n_layers; ++l) sum += (double) std::max(0, cnt[l]);
    if (sum <= 0.0) return;
    const double mean = sum / n_layers;
    std::vector<float> nx((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) nx[(size_t) l] = std::min(3.0f, std::max(0.25f, (float) ((double) std::max(0, cnt[l]) / mean)));
    double mv = 0.0;
    if ((int) g_layout_written.size() == n_layers)
        for (int l = 0; l < n_layers; ++l) mv = std::max(mv, (double) std::fabs(nx[(size_t) l] - g_layout_written[(size_t) l]) / std::max(1e-3, (double) g_layout_written[(size_t) l]));
    else mv = 1.0;
    if (mv <= 0.03) return;   // the same layout as the file holds: nothing to write
    const uint32_t mg = 0x31574c4cu, n = (uint32_t) n_layers;
    const bool ok = write_file_atomic(g_layout_path, [&](FILE* f) {
        return put_bytes(f, &mg, 4, 1) && put_bytes(f, &n, 4, 1) && put_bytes(f, nx.data(), 4, (size_t) n_layers);
    });
    if (!ok) std::fprintf(stderr, "strata serve: layer weights: could not write %s (the file is unchanged)\n", g_layout_path.c_str());
    else {
        g_layout_written = nx;
        std::fprintf(stderr, "strata serve: layer weights: the settled layout is saved for the next start (x%.2f..x%.2f per layer)\n",
                     (double) *std::min_element(nx.begin(), nx.end()), (double) *std::max_element(nx.begin(), nx.end()));
    }
}
uint32_t layer_mult_generation() { return g_mult_gen.load(std::memory_order_relaxed); }
float layer_mult_shape(int64_t layer) {
    const int n = g_mult_layers.load(std::memory_order_relaxed);
    if (n < 1 || n > kLayerMultCap) return 1.0f;
    double sum = 0.0;
    for (int l = 0; l < n; ++l) sum += (double) tail_weight_layer_mult(l);
    const double mean = sum / n;
    return mean > 1e-9 ? (float) ((double) tail_weight_layer_mult(layer) / mean) : 1.0f;
}
float tail_weight_layer_mult(int64_t layer) {
    if (g_earn.load(std::memory_order_relaxed) && !g_earned.load(std::memory_order_relaxed)) return 0.0f;   // not earned yet: exact
    if (!g_layer_mult_init.load(std::memory_order_relaxed)) return 1.0f;
    return layer >= 0 && layer < kLayerMultCap ? g_layer_mult[layer].load(std::memory_order_relaxed) : 1.0f;
}
void set_tail_weight_from(int rank) { g_tail_weight_from.store(rank_threshold(rank) > 0 ? rank : 2, std::memory_order_relaxed); }
void expert_dispatch_set_weights(const float* w) { t_route_w = w; }
void expert_dispatch_set_counting(bool counts) { t_ls_counts = counts; }
thread_local const uint16_t* t_scores_ids = nullptr;   // STRATA_ROUTER_TRACE_SCORES: the window slice's top-N ids (set by verify, null when off)
thread_local const float* t_scores_lg = nullptr;       // the same picks' raw logits
void expert_dispatch_set_scores(const uint16_t* ids, const float* lg) {
    t_scores_ids = ids;
    t_scores_lg = lg;
}
thread_local const float* t_aw_w = nullptr;       // STRATA_ATTNW_DECODE: the window rows of the next pool call (null: none)
thread_local const int32_t* t_aw_pos = nullptr;   // the same rows' positions
thread_local int64_t t_aw_n = 0;                  // the rows the verifier handed over
void expert_dispatch_set_attnw(const float* w, const int32_t* pos, int64_t n_tok) {
    t_aw_w = w;
    t_aw_pos = pos;
    t_aw_n = n_tok;
}

namespace {
// STRATA_ROUTER_TRACE=<file> (measurement only, off by default): one record per call of expert_pool_dispatch_multi, i.e. for every MoE layer of every
// decode window, the layer's router input (bf16) and the experts the router chose.  It is the training and scoring data for expert predictors
// (tools/predictor/).  File: u32 "RTR1", then records  u32 step | u16 layer | u8 n_tok | u8 k | per token: u16[H] bf16 input, i16[k] ids (rank order).
// `step` counts windows (it advances at layer 0).  Run with the stand-ins OFF (no STRATA_ROUTE_RESIDENT) so `ids` are the model's own top-k.
// Token records (router_trace_tokens, written when the verifier launches a window, so before that window's layer-0 record):
// u32 0 | u16 0xFFFF | u8 n_tok | u8 0 | i32[n_tok] token ids.  Readers that predate them stop at the first one (its size differs).
// STRATA_ROUTER_TRACE_PREFILL=1 (with STRATA_ROUTER_TRACE; the file is then "RTR2"): the prompt's routing too, so a predictor can learn a
// conversation from its prefill.  Request record (at each Prefill::run): u32 request | u16 0xFFFE | u16 0 | u32 n_prompt.  Prefill record (per MoE
// layer and prompt chunk, the chunk's sampled tokens: absolute positions divisible by STRATA_ROUTER_TRACE_PREFILL_EVERY, default 4):
// u32 request | u16 0xFFFD | u16 layer | u16 n_tok | u8 k | u8 0, then per token: i32 pos | i32 token id | u16[H] bf16 router input | i16[k] ids.
// STRATA_ROUTER_TRACE_MIXPART=1 (measurement, with the prompt trace): after a layer's prefill record, one MIXPART record of the same request,
// layer and tokens: u32 request | u16 0xFFFC | u16 layer | u16 n_tok | u8 0 | u8 0, then per token: i32 pos | i32 token id | u16[H] bf16, the mixing
// half's part of that router input (the share of the MoE sum that came from the mixing half's own write, see gr_mix_part).
// STRATA_ROUTER_TRACE_GRAD=1 (measurement, with the prompt trace; the last layer only).  Both records share a 20-byte header: u32 request |
// u16 marker | u16 layer | u16 n_tok | u8 k | u8 0, then u16 n_expert | u16 n_embd | u16 hc | u16 0 (gradf: n_expert 0, k 0).
// GRADL (marker 0xFFFB, after the layer's prefill and MIXPART records, all n_tok rows of the chunk): then i32 pos | i32 tok per row, and the
// sections in this order, each whole: f32 logits[n_tok][n_expert] (the router GEMM's output before any change) | i32 ids[n_tok][k] | f32 w[n_tok][k]
// (the route's weights, as the combine reads them) | f32 y[n_tok][k][n_embd] (the slot row the combine reads, times its row scale when the
// path has one; slot order is t * k + j) | f32 sh[n_tok][n_embd] (the shared expert, before its gate) | f32 sg[n_tok] (the shared gate's
// pre-sigmoid scalar) | f32 inj[n_tok][hc] (the inject this half's write used).
// GRADF (marker 0xFFFA, after the last layer's write of the chunk): then i32 pos | i32 tok per row, then f32 R[n_tok][hc][n_embd] (the residual
// after the last layer, the final read's input).
// Decode records keep their layout; tools/predictor/trace_reader.py reads both files.  A reader that predates MIXPART records does not skip
// them (they are not in files written without the switch).
// STRATA_ROUTER_TRACE_SCORES=N (9..16; measurement, opt-in, with the trace): the router's top-N of every decode row, in a side file <trace>.scores
// (magic "RSC1", u32 N, then one record per decode record of the trace, written right after it: u32 step | u16 layer | u8 n_tok | u8 N, then per
// token u16[N] ids (rank order) and f32[N] raw logits).  The j-th record of the side file is the j-th decode record of the trace; the trace
// itself is unchanged.  Not in the trace file, so no reader of RTR1/RTR2 sees a new record.  Off (and nothing opened) when unset.
int router_scores_env_n() {
    const char* e = std::getenv("STRATA_ROUTER_TRACE_SCORES");
    if (e == nullptr || *e == 0) return 0;
    const int v = std::atoi(e);
    return v >= 9 && v <= 16 ? v : 0;
}
// STRATA_ATTNW_DECODE=M (8..64): the window of the decode attention, in the side file <trace>.attnwd (RAD1).  0 when unset or out of range.
int64_t router_attnw_decode_env_m() {
    const char* e = std::getenv("STRATA_ATTNW_DECODE");
    if (e == nullptr || *e == 0) return 0;
    const long v = std::strtol(e, nullptr, 10);
    return v >= 8 && v <= 64 ? (int64_t) v : 0;
}
struct RouterTrace {
    std::mutex mu;
    FILE* f = nullptr;
    FILE* fs = nullptr;   // STRATA_ROUTER_TRACE_SCORES: the side file (null: off)
    FILE* fa = nullptr;   // STRATA_ATTNW_DECODE: the RAD1 side file (null: off)
    uint32_t step = 0;
    uint32_t request = 0;
    uint64_t calls = 0;
    ~RouterTrace() {
        if (f != nullptr) std::fclose(f);
        if (fs != nullptr) std::fclose(fs);
        if (fa != nullptr) std::fclose(fa);
    }
};
RouterTrace& router_trace() { static RouterTrace t; return t; }
bool router_trace_prefill_env() {
    static const bool on = [] { const char* e = std::getenv("STRATA_ROUTER_TRACE_PREFILL"); return e != nullptr && e[0] == '1'; }();
    return on;
}
bool router_trace_on() {
    static const bool on = [] {
        const char* p = std::getenv("STRATA_ROUTER_TRACE");
        if (p == nullptr || *p == 0) return false;
        RouterTrace& t = router_trace();
        t.f = std::fopen(p, "wb");
        if (t.f == nullptr) { std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE: cannot open %s\n", p); return false; }
        std::setvbuf(t.f, nullptr, _IOFBF, 1 << 22);
        const uint32_t magic = router_trace_prefill_env() ? 0x32525452u : 0x31525452u;   // "RTR2" with prefill records, else "RTR1"
        std::fwrite(&magic, 4, 1, t.f);
        std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE=%s (measurement: every MoE layer's router input and routed experts of every decode window%s)\n",
                     p, router_trace_prefill_env() ? " and of the sampled prompt tokens" : "");
        const int sn = router_scores_env_n();
        if (sn > 0) {
            const std::string sp = std::string(p) + ".scores";
            t.fs = std::fopen(sp.c_str(), "wb");
            if (t.fs == nullptr) {
                std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_SCORES: cannot open %s, off\n", sp.c_str());
            } else {
                const uint32_t sm = 0x31435352u;   // "RSC1"
                const uint32_t sv = (uint32_t) sn;
                std::fwrite(&sm, 4, 1, t.fs);
                std::fwrite(&sv, 4, 1, t.fs);
                std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_SCORES=%d: the router's top-%d of every decode row in %s\n", sn, sn, sp.c_str());
            }
        }
        const int64_t am = router_attnw_decode_env_m();
        if (am > 0) {
            const std::string ap = std::string(p) + ".attnwd";
            t.fa = std::fopen(ap.c_str(), "wb");
            if (t.fa == nullptr) {
                std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE: cannot open %s, off\n", ap.c_str());
            } else {
                const uint32_t am_magic = 0x31444152u;   // "RAD1"
                const uint32_t am32 = (uint32_t) am;
                std::fwrite(&am_magic, 4, 1, t.fa);
                std::fwrite(&am32, 4, 1, t.fa);
                std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE=%lld: the decode attention window of every QSA layer and row in %s\n",
                             (long long) am, ap.c_str());
            }
        }
        return true;
    }();
    return on;
}
inline uint16_t trace_f32_to_bf16(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((b >> 16) | 0x40u);   // NaN stays a NaN
    b += 0x7fffu + ((b >> 16) & 1u);                                              // round to nearest even
    return (uint16_t) (b >> 16);
}
void router_trace_write(int64_t layer, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, int64_t kH) {
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    if (layer == 0) ++t.step;
    const uint32_t step = t.step;
    const uint16_t l16 = (uint16_t) layer;
    const uint8_t nt = (uint8_t) n_tok, kk = (uint8_t) k;
    std::fwrite(&step, 4, 1, t.f);
    std::fwrite(&l16, 2, 1, t.f);
    std::fwrite(&nt, 1, 1, t.f);
    std::fwrite(&kk, 1, 1, t.f);
    std::vector<uint16_t> row((size_t) kH);
    std::vector<int16_t> tid((size_t) k);
    for (int64_t tk = 0; tk < n_tok; ++tk) {
        for (int64_t i = 0; i < kH; ++i) row[(size_t) i] = trace_f32_to_bf16(x_f[(size_t) (tk * kH + i)]);
        std::fwrite(row.data(), 2, (size_t) kH, t.f);
        for (int64_t r = 0; r < k; ++r) tid[(size_t) r] = (int16_t) ids[(size_t) (tk * k + r)];
        std::fwrite(tid.data(), 2, (size_t) k, t.f);
    }
    if ((++t.calls & 0x3ffu) == 0) std::fflush(t.f);
}
// STRATA_ROUTER_TRACE_SCORES: one side-file record for the decode record just written (the same call, so the same step): u32 step | u16 layer |
// u8 n_tok | u8 N, then per token u16[N] ids and f32[N] logits (rank order).  ids and lg are host-mapped (verify wrote them on the device).
void router_scores_write(int64_t layer, const uint16_t* ids, const float* lg, int64_t n_tok, int64_t N) {
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.fs == nullptr) return;
    const uint32_t step = t.step;
    const uint16_t l16 = (uint16_t) layer;
    const uint8_t nt = (uint8_t) n_tok, nn = (uint8_t) N;
    std::fwrite(&step, 4, 1, t.fs);
    std::fwrite(&l16, 2, 1, t.fs);
    std::fwrite(&nt, 1, 1, t.fs);
    std::fwrite(&nn, 1, 1, t.fs);
    for (int64_t tk = 0; tk < n_tok; ++tk) {
        std::fwrite(ids + (size_t) (tk * N), 2, (size_t) N, t.fs);
        std::fwrite(lg + (size_t) (tk * N), 4, (size_t) N, t.fs);
    }
}
// STRATA_ATTNW_DECODE: one RAD1 record for the decode record just written (same call, same step): u32 step | u16 layer | u8 n_tok | u8 0, then per
// token i32 pos | f32[M] (the head-mean window, oldest first).  w and pos are host-mapped (verify wrote them on the device).
void router_attnw_decode_write(int64_t layer, const int32_t* pos, const float* w, int64_t n_tok, int64_t M) {
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.fa == nullptr) return;
    const uint32_t step = t.step;
    const uint16_t l16 = (uint16_t) layer;
    const uint8_t nt = (uint8_t) n_tok, zero = 0;
    std::fwrite(&step, 4, 1, t.fa);
    std::fwrite(&l16, 2, 1, t.fa);
    std::fwrite(&nt, 1, 1, t.fa);
    std::fwrite(&zero, 1, 1, t.fa);
    for (int64_t tk = 0; tk < n_tok; ++tk) {
        std::fwrite(pos + tk, 4, 1, t.fa);
        std::fwrite(w + (size_t) (tk * M), 4, (size_t) M, t.fa);
    }
}
}  // namespace

// ---- the live layer capture (opt-in: STRATA_LAYER_CAPTURE=1, with a pack directory for it; off otherwise): a few decode windows in STRATA_LAYER_CAPTURE_EVERY
// (default 25) are written, every MoE layer of each, in the router trace's own record layout, to small segment files <dir>/cap-<n>.bin.  tools/layer_table.py reads
// them in idle time to refresh the per-layer table (<pack>/layer-sens.txt).  Bounded: at most kLayerCapMaxSegs complete segments of ~4 MB wait on disk; with that many
// nothing more is written until the job has consumed some (it deletes them).  Cost: one counter per layer and window; a sampled window writes ~270 KB.
namespace {
struct LayerCap {
    std::mutex mu;
    std::string dir;
    bool on = false;
    uint32_t every = 25;
    std::atomic<uint32_t> win{0};
    std::atomic<bool> sampled{false};
    FILE* f = nullptr;
    std::string tmp_path, final_path;
    size_t written = 0;
    uint32_t seq = 0;
    int complete = 0;           // complete segments known to wait in `dir`
    uint32_t recount_at = 0;    // sampled windows until the directory is looked at again when it was full
};
LayerCap& layer_cap() { static LayerCap c; return c; }
constexpr int kLayerCapMaxSegs = 8;
constexpr size_t kLayerCapSegBytes = (size_t) 4 << 20;
int layer_cap_count_segments(const std::string& dir) {
    int n = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.size() > 8 && name.compare(0, 4, "cap-") == 0 && name.compare(name.size() - 4, 4, ".bin") == 0) ++n;
    }
    return n;
}
void layer_cap_close_segment(LayerCap& c, bool keep) {
    if (c.f == nullptr) return;
    std::fclose(c.f);
    c.f = nullptr;
    std::error_code ec;
    if (keep) { std::filesystem::rename(c.tmp_path, c.final_path, ec); if (!ec) ++c.complete; }
    else std::filesystem::remove(c.tmp_path, ec);
    c.written = 0;
}
}  // namespace

void layer_capture_configure(const std::string& dir, uint32_t every) {
    LayerCap& c = layer_cap();
    std::lock_guard<std::mutex> lk(c.mu);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) { std::fprintf(stderr, "strata: layer capture: cannot create %s (%s), off\n", dir.c_str(), ec.message().c_str()); return; }
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))   // a segment left half written by a crash is removed
        if (e.path().extension() == ".tmp") std::filesystem::remove(e.path(), ec);
    c.dir = dir;
    c.every = every < 1 ? 1 : every;
    c.complete = layer_cap_count_segments(dir);
    c.seq = (uint32_t) std::time(nullptr);
    c.on = true;
}

void layer_capture_write(int64_t layer, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, int64_t n_embd) {
    LayerCap& c = layer_cap();
    if (!c.on) return;
    if (layer == 0) c.sampled.store((c.win.fetch_add(1, std::memory_order_relaxed) + 1) % c.every == 0, std::memory_order_relaxed);
    if (!c.sampled.load(std::memory_order_relaxed)) return;
    const int64_t kH = n_embd;
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.f != nullptr && layer == 0 && c.written >= kLayerCapSegBytes) layer_cap_close_segment(c, true);   // a segment ends at a window boundary
    if (c.f == nullptr) {
        if (layer != 0) return;                                  // a segment starts at a window's first layer
        if (c.complete >= kLayerCapMaxSegs) {                    // full: look again now and then (the job may have consumed some)
            if (c.recount_at > 0) { --c.recount_at; return; }
            c.complete = layer_cap_count_segments(c.dir);
            c.recount_at = 64;
            if (c.complete >= kLayerCapMaxSegs) return;
        }
        ++c.seq;
        char name[96];
        std::snprintf(name, sizeof name, "cap-%u.bin", c.seq);
        c.final_path = c.dir + "/" + name;
        c.tmp_path = c.final_path + ".tmp";
        c.f = std::fopen(c.tmp_path.c_str(), "wb");
        if (c.f == nullptr) { c.on = false; return; }
        const uint32_t magic = 0x31525452u;   // "RTR1"
        std::fwrite(&magic, 4, 1, c.f);
        c.written = 4;
    }
    const uint32_t step = c.win.load(std::memory_order_relaxed);
    const uint16_t l16 = (uint16_t) layer;
    const uint8_t nt = (uint8_t) n_tok, kk = (uint8_t) k;
    std::fwrite(&step, 4, 1, c.f);
    std::fwrite(&l16, 2, 1, c.f);
    std::fwrite(&nt, 1, 1, c.f);
    std::fwrite(&kk, 1, 1, c.f);
    c.written += 8;
    std::vector<uint16_t> row((size_t) kH);
    std::vector<int16_t> tid((size_t) k);
    for (int64_t tk = 0; tk < n_tok; ++tk) {
        for (int64_t i = 0; i < kH; ++i) row[(size_t) i] = trace_f32_to_bf16(x_f[(size_t) (tk * kH + i)]);
        std::fwrite(row.data(), 2, (size_t) kH, c.f);
        for (int64_t r = 0; r < k; ++r) tid[(size_t) r] = (int16_t) ids[(size_t) (tk * k + r)];
        std::fwrite(tid.data(), 2, (size_t) k, c.f);
        c.written += (size_t) kH * 2 + (size_t) k * 2;
    }
}

void router_trace_tokens(const int32_t* tokens, int64_t n_tok) {
    if (!router_trace_on() || tokens == nullptr || n_tok < 1 || n_tok > 255) return;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    const uint32_t zero = 0;
    const uint16_t marker = 0xFFFFu;
    const uint8_t nt = (uint8_t) n_tok, kk = 0;
    std::fwrite(&zero, 4, 1, t.f);
    std::fwrite(&marker, 2, 1, t.f);
    std::fwrite(&nt, 1, 1, t.f);
    std::fwrite(&kk, 1, 1, t.f);
    std::fwrite(tokens, 4, (size_t) n_tok, t.f);
}

int router_trace_scores_n() {
    static const int n = [] {
        const int sn = router_scores_env_n();
        if (sn == 0) {
            const char* e = std::getenv("STRATA_ROUTER_TRACE_SCORES");
            if (e != nullptr && *e != 0) std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_SCORES=%s: not a number in 9..16, off\n", e);
            return 0;
        }
        if (!router_trace_on()) {
            std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_SCORES needs STRATA_ROUTER_TRACE (set it too): ignored\n");
            return 0;
        }
        return router_trace().fs != nullptr ? sn : 0;
    }();
    return n;
}

// STRATA_ATTNW_DECODE=M with STRATA_ROUTER_TRACE: M when the RAD1 side file is open; 0 otherwise (a note once when the trace is off)
int64_t router_trace_attnw_decode_m() {
    static const int64_t m = [] {
        const int64_t am = router_attnw_decode_env_m();
        if (am == 0) {
            const char* e = std::getenv("STRATA_ATTNW_DECODE");
            if (e != nullptr && *e != 0) std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE=%s: not a number in 8..64, off\n", e);
            return (int64_t) 0;
        }
        if (!router_trace_on()) {
            std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE needs STRATA_ROUTER_TRACE (set it too): ignored\n");
            return (int64_t) 0;
        }
        return router_trace().fa != nullptr ? am : (int64_t) 0;
    }();
    return m;
}

bool router_trace_prefill_on() { return router_trace_on() && router_trace_prefill_env(); }

bool router_trace_mixpart_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_ROUTER_TRACE_MIXPART"); return e != nullptr && e[0] == '1'; }();
    return on && router_trace_prefill_on();
}

void router_trace_mixpart(int64_t layer, const int32_t* pos, const int32_t* tok, const uint16_t* x_bf16, int64_t n_tok, int64_t n_embd) {
    if (!router_trace_mixpart_on() || pos == nullptr || tok == nullptr || x_bf16 == nullptr || n_tok < 1 || n_tok > 65535) return;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    const uint32_t req = t.request;
    const uint16_t marker = 0xFFFCu, l16 = (uint16_t) layer, nt = (uint16_t) n_tok;
    const uint8_t zero = 0;
    std::fwrite(&req, 4, 1, t.f);
    std::fwrite(&marker, 2, 1, t.f);
    std::fwrite(&l16, 2, 1, t.f);
    std::fwrite(&nt, 2, 1, t.f);
    std::fwrite(&zero, 1, 1, t.f);
    std::fwrite(&zero, 1, 1, t.f);
    for (int64_t j = 0; j < n_tok; ++j) {
        std::fwrite(&pos[j], 4, 1, t.f);
        std::fwrite(&tok[j], 4, 1, t.f);
        std::fwrite(x_bf16 + j * n_embd, 2, (size_t) n_embd, t.f);
    }
}

// STRATA_ROUTER_TRACE_ATTNW=M (measurement, with the prompt trace): the window M of the attention probabilities. Unset, 0, out of range
// (not 1..512) or without the prompt trace: 0, and nothing is allocated, computed or written.
int64_t router_trace_attnw_window() {
    static const int64_t m = [] {
        const char* e = std::getenv("STRATA_ROUTER_TRACE_ATTNW");
        if (e == nullptr || e[0] == '\0') return (int64_t) 0;
        const long v = std::strtol(e, nullptr, 10);
        return v >= 1 && v <= 512 ? (int64_t) v : (int64_t) 0;
    }();
    return router_trace_prefill_on() ? m : 0;
}

// ATTNW (marker 0xFFF9), written after the layer's prefill record and its MIXPART record, same request and rows: u32 request | u16 0xFFF9 |
// u16 layer | u16 n_tok | u16 M, then per token i32 pos | i32 tok | f32[M] (the head-mean probabilities over pos - M + 1 .. pos, oldest first).
void router_trace_attnw(int64_t layer, const int32_t* pos, const int32_t* tok, const float* w, int64_t n_tok, int64_t window) {
    if (window < 1 || window != router_trace_attnw_window() || pos == nullptr || tok == nullptr || w == nullptr || n_tok < 1 ||
        n_tok > 65535)
        return;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    const uint32_t req = t.request;
    const uint16_t marker = 0xFFF9u, l16 = (uint16_t) layer, nt = (uint16_t) n_tok, mw = (uint16_t) window;
    std::fwrite(&req, 4, 1, t.f);
    std::fwrite(&marker, 2, 1, t.f);
    std::fwrite(&l16, 2, 1, t.f);
    std::fwrite(&nt, 2, 1, t.f);
    std::fwrite(&mw, 2, 1, t.f);
    for (int64_t j = 0; j < n_tok; ++j) {
        std::fwrite(&pos[j], 4, 1, t.f);
        std::fwrite(&tok[j], 4, 1, t.f);
        std::fwrite(w + j * window, 4, (size_t) window, t.f);
    }
}

bool router_trace_grad_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_ROUTER_TRACE_GRAD"); return e != nullptr && e[0] == '1'; }();
    return on && router_trace_prefill_on();
}

namespace {
// the 20-byte header of the GRAD records (see the layout comment above the router trace)
void router_trace_grad_header(FILE* f, uint32_t req, uint16_t marker, int64_t layer, int64_t n_tok, int64_t k, int64_t n_expert, int64_t n_embd,
                              int64_t hc) {
    const uint16_t l16 = (uint16_t) layer, nt = (uint16_t) n_tok, ne = (uint16_t) n_expert, nd = (uint16_t) n_embd, h16 = (uint16_t) hc;
    const uint8_t kk = (uint8_t) k, zero = 0;
    const uint16_t pad = 0;
    std::fwrite(&req, 4, 1, f);
    std::fwrite(&marker, 2, 1, f);
    std::fwrite(&l16, 2, 1, f);
    std::fwrite(&nt, 2, 1, f);
    std::fwrite(&kk, 1, 1, f);
    std::fwrite(&zero, 1, 1, f);
    std::fwrite(&ne, 2, 1, f);
    std::fwrite(&nd, 2, 1, f);
    std::fwrite(&h16, 2, 1, f);
    std::fwrite(&pad, 2, 1, f);
}
}  // namespace

void router_trace_gradl(int64_t layer, const int32_t* pos, const int32_t* tok, int64_t n_tok, int64_t n_expert, int64_t k, int64_t n_embd,
                        int64_t hc, const float* logits, const int32_t* ids, const float* w, const float* y, const float* sh, const float* sg,
                        const float* inj) {
    if (!router_trace_grad_on() || pos == nullptr || tok == nullptr || logits == nullptr || ids == nullptr || w == nullptr || y == nullptr ||
        sh == nullptr || sg == nullptr || inj == nullptr || n_tok < 1 || n_tok > 65535)
        return;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    router_trace_grad_header(t.f, t.request, 0xFFFBu, layer, n_tok, k, n_expert, n_embd, hc);
    for (int64_t j = 0; j < n_tok; ++j) {
        std::fwrite(&pos[j], 4, 1, t.f);
        std::fwrite(&tok[j], 4, 1, t.f);
    }
    std::fwrite(logits, 4, (size_t) (n_tok * n_expert), t.f);
    std::fwrite(ids, 4, (size_t) (n_tok * k), t.f);
    std::fwrite(w, 4, (size_t) (n_tok * k), t.f);
    std::fwrite(y, 4, (size_t) (n_tok * k * n_embd), t.f);
    std::fwrite(sh, 4, (size_t) (n_tok * n_embd), t.f);
    std::fwrite(sg, 4, (size_t) n_tok, t.f);
    std::fwrite(inj, 4, (size_t) (n_tok * hc), t.f);
}

void router_trace_gradf(int64_t layer, const int32_t* pos, const int32_t* tok, int64_t n_tok, int64_t n_embd, int64_t hc, const float* R) {
    if (!router_trace_grad_on() || pos == nullptr || tok == nullptr || R == nullptr || n_tok < 1 || n_tok > 65535) return;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    router_trace_grad_header(t.f, t.request, 0xFFFAu, layer, n_tok, 0, 0, n_embd, hc);
    for (int64_t j = 0; j < n_tok; ++j) {
        std::fwrite(&pos[j], 4, 1, t.f);
        std::fwrite(&tok[j], 4, 1, t.f);
    }
    std::fwrite(R, 4, (size_t) (n_tok * hc * n_embd), t.f);
}

int64_t router_trace_prefill_every() {
    static const int64_t every = [] {
        const char* e = std::getenv("STRATA_ROUTER_TRACE_PREFILL_EVERY");
        const int v = e != nullptr ? std::atoi(e) : 4;
        return (int64_t) (v >= 1 ? v : 4);
    }();
    return every;
}

void router_trace_request(int64_t n_prompt) {
    if (!router_trace_prefill_on()) return;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    const uint32_t req = ++t.request, np = (uint32_t) n_prompt;
    const uint16_t marker = 0xFFFEu, zero = 0;
    std::fwrite(&req, 4, 1, t.f);
    std::fwrite(&marker, 2, 1, t.f);
    std::fwrite(&zero, 2, 1, t.f);
    std::fwrite(&np, 4, 1, t.f);
}

void router_trace_prefill(int64_t layer, const int32_t* pos, const int32_t* tok, const uint16_t* x_bf16, const int32_t* ids, int64_t n_tok,
                          int64_t k, int64_t n_embd) {
    if (!router_trace_prefill_on() || n_tok < 1 || n_tok > 65535 || k < 1 || k > 16) return;
    const int64_t kH = n_embd;
    RouterTrace& t = router_trace();
    std::lock_guard<std::mutex> lk(t.mu);
    if (t.f == nullptr) return;
    const uint32_t req = t.request;
    const uint16_t marker = 0xFFFDu, l16 = (uint16_t) layer, nt = (uint16_t) n_tok;
    const uint8_t kk = (uint8_t) k, zero = 0;
    std::fwrite(&req, 4, 1, t.f);
    std::fwrite(&marker, 2, 1, t.f);
    std::fwrite(&l16, 2, 1, t.f);
    std::fwrite(&nt, 2, 1, t.f);
    std::fwrite(&kk, 1, 1, t.f);
    std::fwrite(&zero, 1, 1, t.f);
    std::vector<int16_t> tid((size_t) k);
    for (int64_t j = 0; j < n_tok; ++j) {
        std::fwrite(&pos[j], 4, 1, t.f);
        std::fwrite(&tok[j], 4, 1, t.f);
        std::fwrite(x_bf16 + j * kH, 2, (size_t) kH, t.f);
        for (int64_t r = 0; r < k; ++r) tid[(size_t) r] = (int16_t) ids[(size_t) (j * k + r)];
        std::fwrite(tid.data(), 2, (size_t) k, t.f);
    }
    if ((++t.calls & 0x3ffu) == 0) std::fflush(t.f);
}

// STRATA_LA_LEARN (dist 4 warm): the window's pass counter and, per (target layer, expert), the pass of the last dist-4 guess queued for it.
// A dist-1 or dist-2 guess for the same target later in the window is not queued again (its read is already queued or done).
using strata::kernels::kRoutePredDists;
using strata::kernels::route_pred_slot;
static std::vector<uint32_t> g_warm4_mark;
static uint32_t g_warm4_pass = 0;

// SPEC-adaptive-la change 3 (STRATA_TAIL_ADAPT=1, opt-in, default off): the decode read-ahead's tail (ranks >= lo) is dropped once the
// last 64 decode windows queued no tail guess.  A routed expert that was not card-resident and was predicted at a rank >= lo (by any
// dist's prediction for its layer) brings the tail back.  Off: nothing here runs.
static std::atomic<int> g_ta_quiet{0}, g_ta_this{0}, g_ta_restricted{0};
static constexpr int kTailQuietWindows = 64;
// STRATA_LA_CONFIDENT (default on; =0 off).  A breadth the user set (STRATA_LOOKAHEAD_K=<n>) wins: the rule does not change it.
static bool la_conf_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LA_CONFIDENT");
        if (v != nullptr && std::atoi(v) == 0) return false;
        const char* kv = std::getenv("STRATA_LOOKAHEAD_K");
        return kv == nullptr || std::strcmp(kv, "floor") == 0;
    }();
    return on;
}
// STRATA_LA_STANDIN_READ (default on; =0 off).  A breadth the user set (STRATA_LOOKAHEAD_K=<n>) wins, as for the confident rule.
bool standin_read_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LA_STANDIN_READ");
        if (v != nullptr && std::atoi(v) == 0) return false;
        const char* kv = std::getenv("STRATA_LOOKAHEAD_K");
        return kv == nullptr || std::strcmp(kv, "floor") == 0;
    }();
    return on;
}
// a stand-in-rank guess under the open rule: its target layer, its expert, and its (distance, rank) cell (the order key: the cell's use rate)
struct StandinReadCand {
    int64_t target;
    int64_t e;
    int cell;
};
static bool tail_adapt_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TAIL_ADAPT"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
// a decode window starts (the dispatch of layer 0): the last window's tail guesses decide the quiet count, and the restriction starts
// once the count reaches 64
static void tail_adapt_window_start() {
    const int quiet = g_ta_this.exchange(0, std::memory_order_relaxed) != 0 ? 0 : g_ta_quiet.load(std::memory_order_relaxed) + 1;
    g_ta_quiet.store(quiet, std::memory_order_relaxed);
    if (quiet >= kTailQuietWindows) g_ta_restricted.store(1, std::memory_order_relaxed);
    if (g_ta_restricted.load(std::memory_order_relaxed) != 0) la_tail_restrict_windows.fetch_add(1, std::memory_order_relaxed);
}
// layer d.layers' routed experts (ids: n_tok x k): a non-resident one predicted at a rank >= lo ends the restriction
static void tail_adapt_observe(const ExpertDispatch& d, const int32_t* ids, int64_t n_tok, int64_t k, int64_t lo) {
    if (k < 1 || lo <= 0 || d.gpu_pred_k <= 0 || g_ta_restricted.load(std::memory_order_relaxed) == 0) return;
    static const int kDists[3] = {1, 2, 4};
    const uint32_t need = expert_pred_need_load();   // STRATA_LA_NEED: a dist this window does not compute has no picks to compare
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int32_t e = ids[i];
        const int64_t t = i / k;
        if (e < 0 || e >= d.n_expert || d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;
        for (int di = 0; di < 3; ++di) {
            const size_t slot = (size_t) route_pred_slot(kDists[di]);
            if (((need >> slot) & 1u) == 0u) continue;
            for (int64_t r = lo; r < d.gpu_pred_k; ++r)   // the table's row stride: its picks per token (route_pred_k)
                if (d.gpu_pred[(((size_t) d.layers * kRoutePredDists + slot) * 8 + (size_t) t) * (size_t) d.gpu_pred_k + (size_t) r] == e) {
                    g_ta_restricted.store(0, std::memory_order_relaxed);
                    g_ta_quiet.store(0, std::memory_order_relaxed);
                    return;
                }
        }
    }
}

// STRATA_LA_NEED: which look-ahead dists a window computes, decided from the readers' own state before the window launches.  A dist is
// needed when a reader consumes it: the ring (dists 1 and 2, its targets' picks), the warm of the file tier (every dist, or without the
// confident rule's gate only the dists with a cell open; a stand-in-rank read takes its candidates from the closed cells, so while it has an
// idle I/O worker every dist is needed).  The learner's dist-4 head and its training windows are the verifier's (it needs every dist it learns).
static constexpr int kWarmDist[3] = {1, 2, 4};   // the warm dispatch's distances, in slot order (route_pred_slot)
static constexpr int kWarmCount = (int) (sizeof kWarmDist / sizeof kWarmDist[0]);
static constexpr int kRingLastDist = 2;          // the ring feeds the targets of dists 1 and 2 (expert_pool_dispatch_multi)
static bool pred_need_has(uint32_t bits, int dist) { return ((bits >> route_pred_slot(dist)) & 1u) != 0u; }
static std::atomic<uint32_t> g_pred_need{~0u};   // every dist until a window's decision says otherwise
static std::atomic<uint32_t> g_pred_why[kPredNeedSlots] = {};   // per slot: the reasons (1 << PredNeedReason) of the last decision
void expert_pred_need_store(uint32_t bits) { g_pred_need.store(bits, std::memory_order_relaxed); }
uint32_t expert_pred_need_load() { return g_pred_need.load(std::memory_order_relaxed); }
uint32_t expert_pred_why_load(int slot) {
    return slot >= 0 && slot < kPredNeedSlots ? g_pred_why[slot].load(std::memory_order_relaxed) : 0u;
}
uint32_t expert_pred_need_bits(const ExpertDispatch& d) {
    // each reader that asks for a slot records its reason (no short-circuit: the log shows every reader that wanted it)
    uint32_t why[kPredNeedSlots] = {};
    uint32_t bits = 0;
    if (d.gpu_pred != nullptr && d.gpu_pred_k > 0) {   // (no table: nothing reads the look-ahead's picks)
        FileExpertSource* fs = dynamic_cast<FileExpertSource*>(d.src);
        const bool ring = d.fs != nullptr && d.fs->ring && d.host_res != nullptr;
        const bool warm = d.gpu_pred_warm && d.src != nullptr && !d.src->all_in_ram();
        const bool conf = la_conf_on() && fs != nullptr && fs->la_conf_ready();
        const bool spare = fs != nullptr && fs->io_workers() > (int) fs->io_queue_depth();
        const bool sr_read = standin_read_on() && spare && la_tail_read_mode.load(std::memory_order_relaxed) == 2;
        const int n_warm = d.gpu_pred_d4 ? kWarmCount : kWarmCount - 1;   // dist 4 (the last entry) only with the learner's head
        for (int di = 0; di < n_warm; ++di) {
            const int slot = route_pred_slot(kWarmDist[di]);
            if (ring && kWarmDist[di] <= kRingLastDist) why[slot] |= 1u << kNeedRing;
            if (warm) {
                if (!conf) why[slot] |= 1u << kNeedWarmUngated;
                if (sr_read) why[slot] |= 1u << kNeedStandin;
                if (conf && !sr_read)
                    for (int r = 0; r < d.gpu_pred_k; ++r)
                        if (fs->la_conf_would_open(di * d.gpu_pred_k + r)) {
                            why[slot] |= 1u << kNeedWarmCell;
                            break;
                        }
            }
        }
    }
    for (int s = 0; s < kPredNeedSlots; ++s) {
        if (why[s] != 0u) bits |= 1u << s;
        g_pred_why[s].store(why[s], std::memory_order_relaxed);
    }
    expert_pred_need_store(bits);
    return bits;
}

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace strata::kernels::cpu;
    if (d.failed) return;
    {   // the per-expert tables hold kMaxExperts experts: a model with more skips the rest in them (once, with a note)
        static std::atomic<bool> expert_cap_warned{false};
        if (d.n_expert > kMaxExperts && !expert_cap_warned.exchange(true))
            std::fprintf(stderr, "strata: model has %lld experts, more than the %d the skip/shadow tables hold: the experts past %d are not tracked there\n", (long long) d.n_expert, kMaxExperts, kMaxExperts);
    }
    if (n_tok < 1 || n_tok > MAXT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    // --loop-adapter type 4 (verify.cpp): an entry a later pass reuses is published as -(id) - 2.  Decoded here into its expert id and a reuse
    // flag: the host computes nothing for it (kind -2, its row zero); the GPU writes the pass-1 output over the row before the combine.  Without
    // such entries nothing below changes.
    static thread_local std::vector<int32_t> ids_dec;
    static thread_local std::vector<uint8_t> reuse_dec;
    const int64_t n_dec = n_tok * k;
    bool any_reuse = false;
    if (ids != nullptr && k >= 1)
        for (int64_t i = 0; i < n_dec && !any_reuse; ++i) any_reuse = ids[i] <= -2;
    const uint8_t* reuse = nullptr;   // per entry: 1 = reused (its expert id is ids[i] below); nullptr: none in this window
    if (any_reuse) {
        ids_dec.resize((size_t) n_dec);
        reuse_dec.assign((size_t) n_dec, 0);
        for (int64_t i = 0; i < n_dec; ++i) {
            if (ids[i] <= -2) {
                ids_dec[(size_t) i] = -ids[i] - 2;
                reuse_dec[(size_t) i] = 1;
            } else {
                ids_dec[(size_t) i] = ids[i];
            }
        }
        ids = ids_dec.data();
        reuse = reuse_dec.data();
    }
    if (router_trace_on() && x_f != nullptr && ids != nullptr && k >= 1 && k <= 16) router_trace_write(d.layers, x_f, ids, n_tok, k, d.n_embd);
    // STRATA_ROUTER_TRACE_SCORES: verify sets the slice's top-N only when the switch is on; the side record follows its decode record
    if (t_scores_ids != nullptr && t_scores_lg != nullptr && router_trace_on() && x_f != nullptr && ids != nullptr && k >= 1 && k <= 16 &&
        router_trace_scores_n() > 0)
        router_scores_write(d.layers, t_scores_ids, t_scores_lg, n_tok, router_trace_scores_n());
    // STRATA_ATTNW_DECODE: the window the verifier recorded for this layer's rows (the same rows, the same step as the record above)
    if (t_aw_w != nullptr && t_aw_pos != nullptr && router_trace_on() && x_f != nullptr && ids != nullptr && k >= 1 && k <= 16 &&
        router_trace_attnw_decode_m() > 0) {
        static bool said = false;
        if (t_aw_n == n_tok) router_attnw_decode_write(d.layers, t_aw_pos, t_aw_w, n_tok, router_trace_attnw_decode_m());
        else if (!said) {
            said = true;
            std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE: layer %lld: %lld window rows for a %lld-row call, not recorded\n",
                         (long long) d.layers, (long long) t_aw_n, (long long) n_tok);
        }
    }
    if (d.layers == 0 && n_tok <= 8 && g_live_on.load(std::memory_order_relaxed)) layer_live_refresh((int) std::max<int64_t>(d.n_layers, 1), (double) tail_weight());   // the live per-layer thresholds
    if (n_tok <= 8 && x_f != nullptr && ids != nullptr && k >= 1 && k <= 16) layer_capture_write(d.layers, x_f, ids, n_tok, k, d.n_embd);   // the live capture: a few decode windows, bounded
    if (d.src != nullptr) d.src->route_layer(d.layers);   // before the look-ahead below queues this layer's guesses
    if (d.fs != nullptr) d.fs->at_layer.store(d.layers, std::memory_order_release);   // STRATA_RING's refill guard
    // STRATA_LA_CONFIDENT: the candidates the GPU look-ahead tagged for this layer are resolved against the layer's routed experts
    if (d.gpu_pred_warm && la_conf_on() && ids != nullptr && k >= 1) {
        if (FileExpertSource* cs = dynamic_cast<FileExpertSource*>(d.src)) cs->la_conf_resolve(d.layers, ids, n_tok * k);
    }
    // STRATA_LA_STANDIN_READ: the stand-in-rank marks of this layer are released (the router has read them; see la_sr_landed)
    if (d.gpu_pred_warm && standin_read_on()) {
        if (FileExpertSource* ss = dynamic_cast<FileExpertSource*>(d.src)) ss->la_sr_resolve(d.layers);
    }
    if (d.gpu_pred != nullptr && d.gpu_pred_k > 0 && d.fs != nullptr && d.fs->ring && d.host_res != nullptr && n_tok <= 8) {
        // the GPU look-ahead's picks for the next two layers (computed on this layer's input, before the doorbell this dispatch followed)
        // STRATA_RING_COST: each target's depth is its R_l, and the guesses are copied in order of the target's cost c_l (higher first,
        // stable); off, the order and the depth are the ones of the loop this replaces.
        static thread_local std::vector<std::pair<int64_t, int32_t>> guesses;
        guesses.clear();
        const uint32_t need = expert_pred_need_load();   // STRATA_LA_NEED: the dists this window computes
        for (int dist = 1; dist <= kRingLastDist; ++dist) {
            if (!pred_need_has(need, dist)) continue;
            const int64_t target = d.layers + dist;
            if (target >= d.fs->n_layers) break;
            const int ranks = d.fs->ring_depth(target, d.gpu_pred_ranks);
            for (int64_t t = 0; t < n_tok; ++t)
                for (int r = 0; r < ranks && r < d.gpu_pred_k; ++r) {
                    const int32_t e = d.gpu_pred[(((size_t) target * kRoutePredDists + (size_t) route_pred_slot(dist)) * 8 + (size_t) t) * (size_t) d.gpu_pred_k + (size_t) r];
                    if (e < 0 || e >= d.n_expert || d.host_res[(size_t) target * (size_t) d.n_expert + (size_t) e] >= 0) continue;
                    guesses.emplace_back(target, e);
                }
        }
        if (d.fs->ring_cost)
            std::stable_sort(guesses.begin(), guesses.end(), [&](const auto& a, const auto& b) {
                return d.fs->ring_cost_of(a.first) > d.fs->ring_cost_of(b.first);
            });
        for (const auto& g : guesses) {
            d.fs->predict(d.src, g.first, g.second);
            ++d.pred_fed;
        }
    }
    if (d.gpu_pred != nullptr && d.gpu_pred_k > 0 && d.gpu_pred_warm && d.host_res != nullptr && n_tok <= 8 && d.src != nullptr && !d.src->all_in_ram()) {   // (all in VRAM/RAM: no guess to queue)
        // SPEC-adaptive-la change 3: the host time of this dispatch (steady clock), its guesses considered and queued
        const auto ra_t0 = std::chrono::steady_clock::now();
        long long ra_cons = 0, ra_queued = 0;
        const bool tail_adapt = tail_adapt_on();
        const int64_t adapt_lo = tail_adapt ? la_tail_read_lo.load(std::memory_order_relaxed) : 0;
        if (tail_adapt) {
            if (d.layers == 0) tail_adapt_window_start();
            tail_adapt_observe(d, ids, n_tok, k, adapt_lo);
        }
        // STRATA_LOOKAHEAD_GPU: the GPU look-ahead's picks for the next two layers (computed on this layer's input before the doorbell),
        // warmed on the file tier as the CPU look-ahead's are - without recomputing the routers on the CPU
        // dists 1 and 2, then (STRATA_LA_LEARN: gpu_pred_d4) dist 4: queued after the nearer targets' guesses of this dispatch
        // (kWarmDist, file scope; a dist this window does not compute (expert_pred_need_bits) has no picks and is skipped)
        const uint32_t need = expert_pred_need_load();
        if (d.layers == 0) ++g_warm4_pass;   // a new window: the dist-4 marks of the last one are stale
        // STRATA_LA_CONFIDENT: each candidate is tagged in its (distance, rank) cell; a cell that has not paid is not read ahead
        FileExpertSource* conf_src = la_conf_on() ? dynamic_cast<FileExpertSource*>(d.src) : nullptr;
        const bool vram_claim_on = lookahead_promote_vram_on();   // STRATA_LOOKAHEAD_PROMOTE_VRAM (default off: nothing below runs)
        if (conf_src != nullptr) conf_src->la_conf_setup((int) (sizeof kWarmDist / sizeof kWarmDist[0]), (int) d.gpu_pred_k);
        // STRATA_LA_STANDIN_READ: the open rule's stand-in-rank guesses of this window, read from spare capacity after the exact reads
        const bool sr_on = standin_read_on();
        static thread_local std::vector<StandinReadCand> sr_cands;
        sr_cands.clear();
        if (d.gpu_pred_d4 && g_warm4_mark.size() != (size_t) d.n_layers * (size_t) d.n_expert) g_warm4_mark.assign((size_t) d.n_layers * (size_t) d.n_expert, 0);
        for (int di = 0; di < (d.gpu_pred_d4 ? 3 : 2); ++di) {
            const int dist = kWarmDist[di];
            if (!pred_need_has(need, dist)) continue;
            const int64_t target = d.layers + dist;
            if (target >= d.n_layers) break;
            int64_t want[8 * 10];
            int64_t nw = 0;
            // STRATA_IO_EDF: every token's rank 0 guess before any rank 1 guess (the workers then read a layer's guesses in this order)
            static const bool rank_major = [] { const char* v = std::getenv("STRATA_IO_EDF"); return v == nullptr || std::atoi(v) != 0; }();
            // STRATA_LA_TAIL_READ (mode from the verifier, per window; 0 = off): every rank 0-9 is considered, rank-major, so every rank < lo
            // guess of every token is queued before any rank >= lo guess.  A rank >= lo guess is queued only while the file tier's queue
            // holds no more than one guess per I/O worker (the queue's length when the batch starts, plus the tail guesses this batch queued)
            const int tail_mode = la_tail_read_mode.load(std::memory_order_relaxed);
            const bool tail_read = tail_mode != 0;
            const int64_t tail_lo = la_tail_read_lo.load(std::memory_order_relaxed);
            FileExpertSource* fs = tail_read ? dynamic_cast<FileExpertSource*>(d.src) : nullptr;
            const size_t tail_room = fs != nullptr ? (size_t) std::max(0, fs->io_workers() - (int) fs->io_queue_depth()) : 0;
            size_t tail_queued = 0;
            int64_t n_ranks = tail_read ? d.gpu_pred_k : std::min(d.gpu_pred_ranks, d.gpu_pred_k);
            if (tail_adapt && adapt_lo > 0 && g_ta_restricted.load(std::memory_order_relaxed) != 0) n_ranks = std::min<int64_t>(n_ranks, adapt_lo);
            const int64_t outer = rank_major ? n_ranks : n_tok, inner = rank_major ? n_tok : n_ranks;
            // STRATA_LA_TAIL_SKIP (decode, set per window by the verifier): the ids are ranked (r = the router's own order), so a
            // prediction at rank r >= the floor that no card holds is not read ahead while the tail budget is 0 (a stand-in serves it)
            // (STRATA_LA_TAIL_READ replaces it: the open rule is mode 2 and the stand-in test is the kernel's, route_pred_tail_read)
            const int skip_from = tail_read ? -1 : la_tail_skip_from.load(std::memory_order_relaxed);
            for (int64_t a = 0; a < outer; ++a)
                for (int64_t b = 0; b < inner; ++b) {
                    const int64_t t = rank_major ? b : a, r = rank_major ? a : b;
                    ++ra_cons;
                    const int32_t e = d.gpu_pred[(((size_t) target * kRoutePredDists + (size_t) route_pred_slot(dist)) * 8 + (size_t) t) * (size_t) d.gpu_pred_k + (size_t) r];
                    if (e < 0 || e >= d.n_expert || d.host_res[(size_t) target * (size_t) d.n_expert + (size_t) e] >= 0) continue;
                    if (conf_src != nullptr) {   // the cell (distance index, rank): tagged for the resolve, read ahead only while it pays
                        const int cell = di * (int) d.gpu_pred_k + (int) r;
                        conf_src->la_conf_note(target, e, cell);
                        if (vram_claim_on) conf_src->la_claim_note(target, e, cell);   // STRATA_LOOKAHEAD_PROMOTE_VRAM: the claim's cell (the swap round reads it)
                        // (a stand-in-rank guess under the open rule is not gated here: it is read only from spare capacity, below)
                        if (!conf_src->la_conf_open(cell) && !(sr_on && tail_read && tail_mode == 2 && r >= tail_lo)) continue;
                    }
                    // STRATA_RANK_CUTOFF=R: a guess at a rank that is never used at all is not read ahead.  (STRATA_TAIL_CPU=0 does not skip: a tail expert in RAM can be
                    // swapped into the GPU cache, it is only never computed by the CPU.)
                    if (tail_read && ((rank_cutoff() > 0 && r >= rank_cutoff()) || (r >= tail_lo && tail_read_skip()))) {
                        la_tail_read_open_skips.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (tail_read && r >= tail_lo) {
                        if (tail_mode == 2) {   // the open rule: a resident stand-in serves this rank in this window, so it is not read
                            // STRATA_LA_STANDIN_READ: unless it can go from spare capacity (queued after the exact reads, below)
                            if (sr_on && fs != nullptr && std::find(want, want + nw, (int64_t) e) == want + nw && !fs->la_sr_tagged(target, e)) {
                                sr_cands.push_back({target, (int64_t) e, di * (int) d.gpu_pred_k + (int) r});
                                continue;
                            }
                            la_tail_read_open_skips.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        if (std::find(want, want + nw, (int64_t) e) != want + nw) continue;
                        if (tail_queued >= tail_room) {   // the drive is backed up: not queued now
                            la_tail_read_held.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        ++tail_queued;
                        la_tail_read_queued.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (skip_from >= 0 && r >= skip_from) {
                        la_tail_skipped.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    // the dedup across dispatches: a dist-4 guess queued earlier in this window for this target is not queued again
                    const size_t mi = (size_t) target * (size_t) d.n_expert + (size_t) e;
                    if (d.gpu_pred_d4 && dist != 4 && g_warm4_mark[mi] == g_warm4_pass) continue;
                    if (std::find(want, want + nw, (int64_t) e) == want + nw) {
                        if (tail_adapt && adapt_lo > 0 && r >= adapt_lo) g_ta_this.store(1, std::memory_order_relaxed);
                        want[nw++] = e;
                        if (d.gpu_pred_d4 && dist == 4) g_warm4_mark[mi] = g_warm4_pass;
                    }
                }
            t_decode_guess = true;
            if (nw > 0) d.src->warm(target, want, nw);
            t_decode_guess = false;
            d.pred_fed += nw;
            ra_queued += nw;
        }
        // STRATA_LA_STANDIN_READ: the candidates take only the I/O workers the window's exact reads left idle (measured now, after them), best
        // cell first (its measured use rate; a cell not measured yet keeps the order it was gathered in: rank-major, nearer distance first).
        // A candidate taken is tagged, so its layer counts it used or wasted.  No idle worker, or no candidate: nothing is marked or read.
        if (!sr_cands.empty()) {
            FileExpertSource* fs = dynamic_cast<FileExpertSource*>(d.src);
            const size_t room = fs != nullptr ? (size_t) std::max(0, fs->io_workers() - (int) fs->io_queue_depth()) : 0;
            if (room > 0) {
                std::stable_sort(sr_cands.begin(), sr_cands.end(), [&](const StandinReadCand& a, const StandinReadCand& b) {
                    return fs->la_conf_rate(a.cell) > fs->la_conf_rate(b.cell);
                });
                static thread_local std::vector<StandinReadCand> sr_sel;
                static thread_local std::vector<int64_t> sr_buf;
                sr_sel.clear();
                for (const auto& c : sr_cands) {
                    if (sr_sel.size() >= room) break;
                    if (fs->la_sr_tagged(c.target, c.e)) continue;   // the same expert twice in this window: once
                    fs->la_sr_mark(c.target, c.e);
                    sr_sel.push_back(c);
                }
                for (int di = 0; di < (int) (sizeof kWarmDist / sizeof kWarmDist[0]); ++di) {   // one warm call per target layer
                    const int64_t target = d.layers + kWarmDist[di];
                    sr_buf.clear();
                    for (const auto& c : sr_sel)
                        if (c.target == target) sr_buf.push_back(c.e);
                    if (sr_buf.empty()) continue;
                    t_decode_guess = true;
                    d.src->warm(target, sr_buf.data(), (int64_t) sr_buf.size());
                    t_decode_guess = false;
                    const int64_t nq = (int64_t) sr_buf.size();
                    d.pred_fed += nq;
                    ra_queued += nq;
                    la_sr_queued.fetch_add(nq, std::memory_order_relaxed);
                }
            }
        }
        la_ra_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ra_t0).count(),
                           std::memory_order_relaxed);
        la_ra_considered.fetch_add(ra_cons, std::memory_order_relaxed);
        la_ra_queued.fetch_add(ra_queued, std::memory_order_relaxed);
        if (d.layers == 0) la_ra_windows.fetch_add(1, std::memory_order_relaxed);
    }
    if (d.lookahead != nullptr && d.gpu_pred == nullptr) {
        if (d.lookahead->stats_on()) {
            if (d.layers == 0) d.lookahead->stats_window_start();
            d.lookahead->stats_score(d.layers, ids, n_tok * k, d.host_res, d.pcie_num);
        }
        // STRATA_LA_TAIL_SKIP: decode windows only (n <= 8, as the GPU look-ahead); the prompt windows keep every guess
        const int tail_from = n_tok <= 8 ? la_tail_skip_from.load(std::memory_order_relaxed) : -1;
        d.lookahead->submit(d.layers, x_f, n_tok, d.host_res, tail_from);   // CS-T: warm layer + 1
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) MAXT);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    if (native && d.nact_multi.size() < (size_t) MAXT * kNativeActBytes) d.nact_multi.resize((size_t) MAXT * kNativeActBytes);
    // latent-experts branch (latent MoE): the CPU pool runs the experts' A part at the latent width.  Its input is the D stage's row for
    // (token, the expert's group) - published to host memory by the GPU, with a doorbell - not the hidden state; its output rows are
    // `Hout` (the latent width) floats; the GPU does U afterwards.  Everything is read off the pack (the layout, the session's LatentTab).
    const bool latent = native && lay.latent;
    // the hidden width of this model's rows: the GPU publishes the activations and reads the result rows at the model's n_embd
    // (2048 on Qwen4), not the canonical pack's compile-time H (2560): a native pack's layer format carries it
    const int64_t Hin = native ? (int64_t) lay.fmt[(size_t) d.layers].n_embd : (int64_t) H;
    const int64_t Hout = latent ? lay.expert_embd : Hin;
    const strata::core::LatentShared& lat = strata::core::latent_shared_info();
    const int lat_G = latent ? lat.groups : 1;
    if (latent) {
        if (lat.labels_host == nullptr || lat_G <= 0 || strata::core::latent_xl_current() == nullptr || strata::core::latent_xlseq_current() == nullptr) {
            d.failed = true;
            d.fail = "latent CPU share: the D rows or the group labels are not published";
            d.fail_layer = d.layers;
            return;
        }
        if (d.nact_multi.size() < (size_t) MAXT * (size_t) lat_G * kNativeActBytes) d.nact_multi.resize((size_t) MAXT * (size_t) lat_G * kNativeActBytes);
    }
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (MAXT * k));
    static const bool ptrace = std::getenv("STRATA_POOL_TRACE") != nullptr;
    auto pt = [&](const char* what, long long a = -1) {
        if (ptrace) { std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layers, what, a); std::fflush(stderr); }
    };
    const auto c0 = std::chrono::steady_clock::now();
    int st_nf_call = 0;                        // STRATA_PCIE_STATS: this call's file-tier misses (the jobs phase is bucketed by it)
    const bool tl = timeline_on();             // the Monitor's timeline: host times of this layer (no effect on the work)
    int64_t tl_pub = 0, tl_pf = 0;
    int32_t tl_misses = 0;
    pt("begin");
    d.src->begin_layer(d.layers, ids, n_tok * k);
    pt("begun");
    // with the residency-biased router counting (STRATA_STANDIN=1 / STRATA_ROUTE_RESIDENT_COUNT=1) decode windows are counted
    // on the device from the router's own top-10 (route_want_drain): the ids seen here are already confined to the resident
    // experts and could not tell which expert to bring in
    if (!d.usage.empty() && !(strata::kernels::route_want_active() && n_tok <= 8))
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    // ---- plan v0.3 P6: the GPU's share, decided and published FIRST so the GPU starts while the CPU works.
    // Distinct experts in routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        // --loop-adapter type 4: all_reuse[i] (i = an expert's first entry): every entry of that expert is reused, so it computes nothing here
        // and is no miss of this plan.  A partly reused expert keeps its other entries; its reused ones are left out below.
        bool all_reuse[kMaxWindowEntries];
        for (int64_t i = 0; i < n; ++i) {
            all_reuse[i] = reuse != nullptr && reuse[i] != 0;
            for (int64_t j = 0; all_reuse[i] && reuse != nullptr && j < n; ++j)
                if (ids[j] == ids[i] && reuse[j] == 0) all_reuse[i] = false;
        }
        // a helper GPU (RemoteExperts) holding the expert computes it in its own VRAM once begin() claims the row: like
        // the peer tier's, such an expert is no miss of this plan and never part of the PCIe share, which would read it
        // over the primary's link instead (2x RX 6900 XT, IQ3_S, --remote-expert-opt with the probed share 0.39: ~4
        // helper experts per layer-window moved to PCIe, 59 ms per window against 34 ms)
        auto helper_holds = [&](int32_t e) {
            for (int r = 0; r < d.remote_count; ++r)
                if (d.remote[r]->holds(d.layers, e)) return true;
            return false;
        };
        for (int64_t i = 0; i < n; ++i) {
            first_of[i] = i;
            for (int64_t j = 0; j < i; ++j)
                if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
            if (first_of[i] == i) {
                distinct[nd++] = i;
                const int32_t e = ids[i];
                if (e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                    !(d.peer != nullptr && d.peer->has(d.layers, e)) && !helper_holds(e) && !all_reuse[i]) {
                    ++nmiss;
                    if (!d.miss.empty() && n_tok <= 8) d.miss[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] += 1.0f;   // STRATA_STANDIN_BALANCE
                }
            }
        }
        // STRATA_ROUTE_TAIL_SKIP=R (default 7 on CUDA serve, =0 off; changes the output): a missed expert that EVERY token of the window routes
        // only at rank >= R (the smallest weights of the top-10) is neither copied nor computed; its contribution is
        // zero, without renormalisation (the others keep the weight the router gave them).  Less PCIe and CPU work.
        const int tail_rank = tail_skip_rank();
        // STRATA_RANK_CUTOFF=R (opt-in): ranks R..9 are not computed at all - the same skip, but also for an expert that is resident
        const int cut_rank = rank_cutoff();
        // STRATA_TAIL_WEIGHT=tau (opt-in): the weight rule, see tail_weight(); needs the verifier's router weights for this slice
        const float tail_w = tail_weight() * tail_weight_layer_mult(d.layers);   // STRATA_LAYER_SENS: tau_l = tau * m_l (1 without the file)
        const int tail_w_from = tail_weight_from();   // the stand-ins' floor: the ranks below it are always computed
        const float* rw = t_route_w;
        const bool wt_on = tail_w > 0.0f && rw != nullptr;
        const bool live_note = wt_on && n_tok <= 8 && g_live_on.load(std::memory_order_relaxed) && (!g_live_settled.load(std::memory_order_relaxed) || (g_live_win.load(std::memory_order_relaxed) & 15u) == 0);
        const bool learning = wt_on && learn_active(d.layers);   // STRATA_LAYER_LEARN: this layer has not settled: no weight-rule skips here, the picks are measured
        if (learning && n_tok <= 8) { ++g_sh_stamp; g_sh_rec = true; }
        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = all_reuse[distinct[q]];   // --loop-adapter type 4: a fully reused expert is neither copied nor computed
        if ((tail_rank > 0 || cut_rank > 0 || wt_on) && d.peer == nullptr && d.remote_count == 0) {
            int minr[kMaxWindowEntries];
            float maxw[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) { minr[q] = 99; maxw[q] = 0.0f; }
            for (int64_t i = 0; i < n; ++i) {
                int q = 0;
                while (q < nd && distinct[q] != first_of[i]) ++q;
                if (q < nd) {
                    minr[q] = std::min(minr[q], (int) (i % k));
                    if (wt_on) maxw[q] = std::max(maxw[q], rw[i]);
                }
            }
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];
                if (e < 0 || e >= d.n_expert) continue;
                const bool resident = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0;
                if (live_note && !resident && minr[q] >= tail_w_from) layer_live_note(d.layers, maxw[q]);   // the live thresholds' histogram: the weight of a missed expert the rule looks at
                const bool cut = cut_rank > 0 && minr[q] >= cut_rank;                          // STRATA_RANK_CUTOFF: skipped even when resident
                const bool tail = tail_rank > 0 && minr[q] >= tail_rank && !resident;          // STRATA_ROUTE_TAIL_SKIP: a missed expert only
                const bool sh_in = (size_t) e < (size_t) kMaxExperts;   // the shadow tables: an out-of-range expert is not tracked (no mask)
                if (learning && n_tok <= 8 && !resident && minr[q] >= tail_w_from && sh_in) { g_sh_cand[(size_t) e] = g_sh_stamp; g_sh_w[(size_t) e] = maxw[q]; }
                const bool wtail = wt_on && !learning && !resident && minr[q] >= tail_w_from && maxw[q] < tail_w;   // STRATA_TAIL_WEIGHT: a missed expert whose every pick weighs less than tau
                if (!resident && pf_funnel_on()) (cut || tail || wtail ? pf_rk_skip : pf_rk_read)[minr[q] < 3 ? 0 : minr[q] < 7 ? 1 : 2].fetch_add(1, std::memory_order_relaxed);
                if (!cut && !tail && !wtail) continue;
                skip_d[q] = true;
                if (!resident) { --nmiss; if (live_note) layer_skip_note(d.layers, (int) e); if (learn_mode() == 1 && sh_in) g_sh_w[(size_t) e] = maxw[q]; }   // which missed experts get skipped: what a copy of the real expert would serve
                ++d.tail_experts;
            }
        }
        // STRATA_PCIE_BALANCE (opt-in, #1548): the count comes from the measured CPU and GPU costs instead of the share
        const bool pcie_ok = (d.pcie_num > 0 || d.pcie_model.on) && d.src->pcie_layer(d.layers);
        int m = pcie_ok ? d.pcie_model.pick(nmiss, (nmiss * d.pcie_num) >> 8) : 0;
        // STRATA_PCIE_MIN1 (opt-in): the share rounds to 0 for 1-2 misses per layer, so the PCIe lane idles on the typical
        // decode step; with >= 2 misses give it at least one (the last in routing order).  It only flies if its blob is
        // pinned (the fetch below checks), else it stays a CPU miss exactly as before.  Read once.
        static const bool pcie_min1 = [] { const char* v = std::getenv("STRATA_PCIE_MIN1"); return v && std::atoi(v) != 0; }();
        if (pcie_min1 && pcie_ok && m < 1 && nmiss >= 2) m = 1;
        // STRATA_PCIE_STATS=1 (opt-in): why a miss the share asked for could not fly - see the line printed below
        static const bool st_on = [] { const char* v = std::getenv("STRATA_PCIE_STATS"); return v != nullptr && v[0] == '1'; }();
        static std::atomic<uint64_t> st_ref_ram{0}, st_ref_file{0};
        static std::mutex st_mu;                 // the per-expert count of misses that were not in the RAM tier (file-tier misses), stats mode only
        static std::vector<uint32_t> st_hist, st_hist_ram;   // file-tier misses and RAM-tier misses (served from RAM) per (layer, expert)
        const FileExpertSource* st_ffs = st_on ? dynamic_cast<const FileExpertSource*>(d.src) : nullptr;
        int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        const uint8_t* dma_src[64];
        int64_t pcie_i0[64];
        // --loop-adapter type 4: a reused entry of a partly reused expert is no work for the host (kind -2, its row zero); the GPU restores it
        if (reuse != nullptr)
            for (int64_t i = 0; i < n; ++i)
                if (reuse[i] != 0) kind[i] = -2;
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (skip_d[q]) {                       // STRATA_ROUTE_TAIL_SKIP: neither copied nor computed
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0) kind[i] = -2;
                continue;
            }
            if (e >= 0 && e < d.n_expert) {
                const int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else if (helper_holds(e)) {
                    // left to the helper: kind -1 until RemoteExperts::begin() claims the row (see above)
                } else if (d.fs != nullptr && (d.fs->take(d.layers, e, ptr) || (d.fs->ring && d.fs->ring_wait && d.fs->fetch_now(d.src, d.layers, e, ptr)))) {
                    kd = 0;                        // Foresight: a landed swap-space slot holds it - a GPU group like a hit
                                                   // (STRATA_RING: or its copy has landed by now (fetch_now never waits; a copy not landed is a CPU miss))
                } else {
                    if (d.fs != nullptr) {
                        d.fs->note_miss(d.src, d.layers, e);
                        if (d.fs->ring) d.fs->ring_skip_plan();   // STRATA_RING: no landed copy at this plan -> the CPU (or PCIe) computes it
                    }
                    if (st_ffs != nullptr) {   // STRATA_PCIE_STATS: every miss, counted per expert, in the file tier's or the RAM tier's table
                        std::lock_guard<std::mutex> lk(st_mu);
                        std::vector<uint32_t>& hv = st_ffs->in_ram_tier(d.layers, e) ? st_hist_ram : st_hist;
                        if (&hv == &st_hist) ++st_nf_call;
                        const size_t hi = (size_t) d.layers * (size_t) d.n_expert + (size_t) e;
                        if (hi >= hv.size()) hv.resize(hi + 1, 0);
                        ++hv[hi];
                    }
                    if (miss_rank >= nmiss - m && fetches < P.staging_cap && fetches < 64) {
                        const uint8_t* src = d.src->pinned(d.layers, e) ? d.src->blob(d.layers, e) : nullptr;
                        if (src != nullptr) {
                            kd = 1;
                            dma_src[fetches] = src;
                            pcie_i0[fetches] = i0;
                            ++fetches;
                        } else if (st_on) {   // refused: in the RAM tier but its segment is not page-locked, or not in the RAM tier at all (a file-tier blob)
                            (st_ffs != nullptr && st_ffs->in_ram_tier(d.layers, e) ? st_ref_ram : st_ref_file).fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    ++miss_rank;
                }
            }
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0 && !(reuse != nullptr && reuse[i] != 0)) kind[i] = kd;   // (a reused entry stays -2)
            if (kd != 0) continue;                 // the VRAM groups first; the PCIe groups below
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0 && !(reuse != nullptr && reuse[i] != 0)) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++groups;
        }
        P.start[groups] = entries;
        const uint64_t bb = lay.blob_bytes(d.layers);
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: staging slot q, entries after the VRAM ones
            const int64_t i0 = pcie_i0[q];
            P.ptr2[q] = P.pcie_mode != 0 ? (unsigned long long) d.src->device_alias(d.layers, ids[i0])
                                 : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0 && !(reuse != nullptr && reuse[i] != 0)) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++d.pcie_experts;
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        {   // STRATA_PCIE_STATS=1 (opt-in): how many distinct misses the PCIe share asked for and how many could fly (a blob flies only
            // when its RAM-tier bytes are page-locked: a file-tier or unpinned blob stays a CPU miss); one line per 20000 layer calls
            if (st_on) {
                static std::atomic<uint64_t> st_calls{0}, st_miss{0}, st_want{0}, st_got{0};
                st_miss.fetch_add((uint64_t) std::max(0, nmiss), std::memory_order_relaxed);
                st_want.fetch_add((uint64_t) std::max(0, std::min(m, nmiss)), std::memory_order_relaxed);
                st_got.fetch_add((uint64_t) fetches, std::memory_order_relaxed);
                const bool st_print = st_calls.fetch_add(1, std::memory_order_relaxed) % 20000 == 19999;   // everything below prints once per 20000 layer calls
                if (st_print)
                    std::fprintf(stderr, "strata pcie share: %llu distinct misses, the share asked for %llu, %llu could fly, %llu refused: %llu in the RAM tier but not page-locked, %llu not in the RAM tier (file tier)\n",
                                 (unsigned long long) st_miss.load(), (unsigned long long) st_want.load(), (unsigned long long) st_got.load(),
                                 (unsigned long long) (st_want.load() - std::min(st_want.load(), st_got.load())),
                                 (unsigned long long) st_ref_ram.load(), (unsigned long long) st_ref_file.load());
                if (st_print) {   // the jobs phase (the CPU lane's fetch of its miss blobs) per layer call, by how many of that call's misses were file-tier
                    char b[320]; int o = 0;
                    for (int k = 0; k < 4; ++k) {
                        const uint64_t nn = pf_jb_n[k].load(), us = pf_jb_us[k].load();
                        o += std::snprintf(b + o, sizeof b - (size_t) o, "  %s%d file-tier: %.3f ms (%llu calls)", k == 3 ? "" : "", k, nn ? (double) us / 1e3 / (double) nn : 0.0, (unsigned long long) nn);
                    }
                    std::fprintf(stderr, "strata jobs phase per layer call, by its file-tier misses:%s\n", b);
                }
                if (st_print)
                    std::fprintf(stderr, "strata plan misses by best rank in the window (read / skipped): rank 0-2 %llu / %llu, rank 3-6 %llu / %llu, rank 7-9 %llu / %llu\n",
                                 (unsigned long long) pf_rk_read[0].load(), (unsigned long long) pf_rk_skip[0].load(), (unsigned long long) pf_rk_read[1].load(),
                                 (unsigned long long) pf_rk_skip[1].load(), (unsigned long long) pf_rk_read[2].load(), (unsigned long long) pf_rk_skip[2].load());
                if (st_calls.load() % 20000 == 0) {   // how repeated the file-tier misses are: what the N most-missed experts would cover if the RAM tier held them
                    std::vector<uint32_t> h;
                    {
                        std::lock_guard<std::mutex> lk(st_mu);
                        h = st_hist;
                    }
                    uint64_t total = 0, distinct = 0;
                    for (uint32_t c : h) { total += c; distinct += c > 0; }
                    std::sort(h.begin(), h.end(), std::greater<uint32_t>());
                    auto top = [&](size_t n) { uint64_t s = 0; for (size_t i = 0; i < std::min(n, h.size()); ++i) s += h[i]; return total ? 100.0 * (double) s / (double) total : 0.0; };
                    std::fprintf(stderr, "strata file-tier misses: %llu in all, %llu distinct experts; the most-missed 500 / 1000 / 2000 / 4000 / 8000 experts cover %.0f / %.0f / %.0f / %.0f / %.0f %% of them\n",
                                 (unsigned long long) total, (unsigned long long) distinct, top(500), top(1000), top(2000), top(4000), top(8000));
                    if (st_ffs != nullptr) {   // the other side of a swap: the RAM tier's least-missed experts (0 for one never missed) would go to the file tier
                        std::vector<uint32_t> hr;
                        {
                            std::lock_guard<std::mutex> lk(st_mu);
                            hr = st_hist_ram;
                        }
                        std::vector<uint32_t> ramc;
                        for (size_t l = 0; l < lay.fmt.size(); ++l)
                            for (int64_t e2 = 0; e2 < d.n_expert; ++e2)
                                if (st_ffs->in_ram_tier((int64_t) l, e2)) {
                                    const size_t ri = l * (size_t) d.n_expert + (size_t) e2;
                                    ramc.push_back(ri < hr.size() ? hr[ri] : 0);
                                }
                        std::sort(ramc.begin(), ramc.end());
                        uint64_t ram_total = 0;
                        for (uint32_t c : hr) ram_total += c;
                        std::fprintf(stderr, "strata ram-tier: %zu experts held, %llu misses served from RAM in all; swapping the N most-missed file-tier experts for the N least-missed RAM-tier ones:",
                                     ramc.size(), (unsigned long long) ram_total);
                        for (size_t n : {(size_t) 500, (size_t) 1000, (size_t) 2000, (size_t) 4000}) {
                            uint64_t gain = 0, lose = 0;
                            for (size_t i = 0; i < std::min(n, h.size()); ++i) gain += h[i];
                            for (size_t i = 0; i < std::min(n, ramc.size()); ++i) lose += ramc[i];
                            std::fprintf(stderr, "  N=%zu +%llu -%llu = net %lld (%.0f%% of the file-tier misses);", n, (unsigned long long) gain, (unsigned long long) lose,
                                         (long long) gain - (long long) lose, total ? 100.0 * ((double) gain - (double) lose) / (double) total : 0.0);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        pt("publish", fetches);
        if (P.publish) P.publish(P.ctx);
        if (tl) tl_pub = tl_ns();
        pt("fetch", fetches);
        if (P.fetch) P.fetch(P.ctx, dma_src, P.pcie_mode != 0 ? 0 : fetches, (size_t) bb);   // the copy engine, beside the CPU's work
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    if (d.peer != nullptr) {                 // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            std::fprintf(stderr, "strata: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            for (int64_t i = 0; i < n; ++i) if (d.remote[r]->owns(i)) kind[i] = 2;
        }
    }
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself (dec_batch); STRATA_VERIFY_DEVICE_PLAN's
    // copy_or_zero_from_mapped copies every row, so there the host still zeroes them
    static const bool device_plan = [] { const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN"); return v != nullptr && std::atoi(v) != 0; }();
    // STRATA_HOST_ZERO_HITS=1 (debug): the host zeroes the GPU's rows itself as with STRATA_DEC_BATCH=0, so a row the host and the
    // device disagree on (host: resident, device: missed) reads zeros instead of a stale row
    static const bool host_zero_hits = [] { const char* v = std::getenv("STRATA_HOST_ZERO_HITS"); return v != nullptr && std::atoi(v) != 0; }();
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap && dec_batch && !device_plan && !host_zero_hits);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] == -1) { any_cpu = true; break; }   // -2: skipped (STRATA_ROUTE_TAIL_SKIP), no work
    if (d.dres_check != nullptr && any_cpu) {   // STRATA_ADAPT_CHECKRES
        bool published = false;
        for (int64_t i = 0; i < n && !published; ++i)
            published = ids[i] < 0 || ids[i] >= d.n_expert ||
                        d.dres_check[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] < 0;
        if (!published) ++d.stale_x;
    }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        // #578 --remote-expert-opt: a token whose experts all run on a GPU (CUDA0 or a helper) needs no CPU activation
        const bool ep = d.remote_count > 0 && d.remote[0]->optimized_decode();
        if (latent) {
            // the D stage's rows of this visit are in host memory when its doorbell reaches visit + 1 (verify.cpp's `pre`).  The visit is the
            // plan step verify set before this call (latent_visit_current; without a loop it is the layer, as d.layers was)
            const volatile uint32_t* xlseq = strata::core::latent_xlseq_current();
            const uint32_t want = (uint32_t) strata::core::latent_visit_current() + 1;
            const auto w0 = std::chrono::steady_clock::now();
            while (*xlseq < want) {
                if (std::chrono::steady_clock::now() - w0 > std::chrono::seconds(10)) {
                    d.failed = true;
                    d.fail = "latent CPU share: the D rows never arrived for this layer";
                    d.fail_layer = d.layers;
                    return;
                }
                std::this_thread::yield();
            }
            const float* xl = (const float*) strata::core::latent_xl_current();
            const int32_t* labels = lat.labels_host + (size_t) d.layers * (size_t) d.n_expert;
            static thread_local std::vector<uint8_t> quantized;
            quantized.assign((size_t) n_tok * (size_t) lat_G, 0);
            for (int64_t i = 0; i < n_tok * k; ++i) {   // one activation per (token, group) a CPU entry reads
                if (kind[i] != -1 || ids[i] < 0 || ids[i] >= d.n_expert) continue;
                const int64_t t = i / k;
                const int g = labels[ids[i]];
                const size_t row = (size_t) t * (size_t) lat_G + (size_t) g;
                if (quantized[row]) continue;
                quantized[row] = 1;
                native_quant_act(lay.fmt[(size_t) d.layers], xl + row * (size_t) Hout, d.nact_multi.data() + row * kNativeActBytes);
            }
        } else
        for (int64_t t = 0; t < n_tok; ++t) {
            if (ep && std::all_of(kind + t * k, kind + (t + 1) * k, [](int32_t v) { return v >= 0; })) continue;
            if (native && strata::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * Hin, (int) Hin, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * Hin, d.nact_multi.data() + (size_t) t * kNativeActBytes);
            else
                act_quant_q8_1(x_f + (size_t) t * Hin, (int) Hin, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    if (any_cpu) {   // CS-T: the experts the CPU computes, fetched together (the GGUF in place reads them on several threads)
        static thread_local std::vector<int64_t> miss;
        miss.clear();
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (kind[i] == -1 && ids[i] >= 0 && ids[i] < d.n_expert &&
                std::find(miss.begin(), miss.end(), (int64_t) ids[i]) == miss.end())
                miss.push_back(ids[i]);
        t_pf_reads = 0;                        // (a source that reads nothing leaves it at 0)
        d.src->prefetch(d.layers, miss.data(), (int64_t) miss.size());
        if (tl) { tl_pf = tl_ns(); tl_misses = t_pf_reads; }
    }
    int njobs = 0;
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * Hout;
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            if (ls_on()) {   // E11: the demand a call leaves out (STRATA_LOOP_SLOTS=0: a later pass) is counted apart, for the A/B's report
                if (t_ls_counts) { ls_note(d.layers, kind[i]); g_ls_counted.fetch_add(1, std::memory_order_relaxed); }
                else g_ls_not_counted.fetch_add(1, std::memory_order_relaxed);
            }
            if (kind[i] == -2) {            // STRATA_ROUTE_TAIL_SKIP: a skipped tail expert contributes zero - or its low-rank copy's output (STRATA_LOWRANK=1, native only)
                if (!(native && !latent && lowrank_apply(d.layers, (int) e, x_f + (size_t) t * Hin, row, Hout)))
                    std::memset(row, 0, (size_t) Hout * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a remote/peer result staged into this row below
                if (kind[i] == 0) { ++d.cache_hits; if (lookahead_promote_vram_on()) if (auto* la = dynamic_cast<FileExpertSource*>(d.src)) la->la_vram_hit(d.layers, e); }
                else ++d.offload_entries;                       // #588: PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU
                if (!((kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) Hout * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* b = d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            // latent: the activation is the (token, group) row quantized above; the group is the expert's label
            const size_t act_row = latent ? (size_t) t * (size_t) lat_G + (size_t) lat.labels_host[(size_t) d.layers * (size_t) d.n_expert + (size_t) e]
                                          : (size_t) t;
            jb.nact[jb.nt] = native ? d.nact_multi.data() + act_row * kNativeActBytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    if (ls_on() && d.layers + 1 == (int64_t) lay.fmt.size()) ls_report(lay.fmt.size());
    const auto c3 = std::chrono::steady_clock::now();
    if (pf_funnel_on()) {   // STRATA_PCIE_STATS: the jobs phase by this call's file-tier misses
        const int jb = st_nf_call > 3 ? 3 : st_nf_call;
        pf_jb_us[jb].fetch_add((uint64_t) std::chrono::duration<double, std::micro>(c3 - c2).count(), std::memory_order_relaxed);
        pf_jb_n[jb].fetch_add(1, std::memory_order_relaxed);
    }
    if (d.plan != nullptr) d.plan->cpu_jobs = njobs;
    pt("run", njobs);
    if (njobs > 0) {
        const auto cr0 = std::chrono::steady_clock::now();   // STRATA_RING_COST: the CPU's compute only (the blobs were taken above)
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
        if (d.fs != nullptr && d.fs->ring_cost && n_tok == 1) {   // decode windows only; us per CPU-miss expert per MB of the layer's blob
            const double bb = (double) lay.blob_bytes(d.layers);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - cr0).count();
            if (bb > 0.0) d.fs->ring_cost_sample(d.layers, us / (double) njobs / (bb / 1e6));
        }
    }
    if (native && !latent && sample_want(d.layers)) {   // STRATA_LAYER_LEARN=sample: one skipped expert of this window, also computed exactly (a separate pool call; the window's own work is untouched)
        for (int64_t i = 0; i < n_tok * k; ++i) {
            if (kind[i] != -2) continue;
            const int64_t e = ids[i], t = i / k;
            d.src->prefetch(d.layers, &e, 1);
            const uint8_t* b = d.src->blob(d.layers, e);
            if (b == nullptr) break;
            static thread_local std::vector<float> sh_exact;
            sh_exact.assign((size_t) Hout, 0.0f);
            static thread_local std::vector<uint8_t> sh_act;
            sh_act.assign(kNativeActBytes, 0);
            native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * Hin, sh_act.data());
            ExpertJobMulti sj;
            sj.blob = b; sj.nt = 1; sj.act[0] = nullptr; sj.nact[0] = sh_act.data(); sj.out[0] = sh_exact.data();
            d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], &sj, 1);
            const float* used = out + (size_t) i * Hout;
            double sk = 0, us = 0;
            for (int64_t j = 0; j < Hout; ++j) { const double ex = sh_exact[(size_t) j], dd = (double) used[j] - ex; sk += ex * ex; us += dd * dd; }
            if ((size_t) e < (size_t) kMaxExperts) learn_add(d.layers, sk, us, g_sh_w[(size_t) e]);   // out of the tables' range: no update (no mask)
            break;
        }
    }
    if (g_sh_rec) {   // STRATA_LAYER_LEARN: the missed picks the CPU just computed, as measurements (a layer that is still learning skipped nothing)
        g_sh_rec = false;
        if (native && !latent)
            for (int64_t i = 0; i < n_tok * k; ++i) {
                const int64_t e = ids[i];
                if (kind[i] == -1 && e >= 0 && e < d.n_expert && e < kMaxExperts && g_sh_cand[(size_t) e] == g_sh_stamp)
                    learn_note(d.layers, (int) e, x_f + (size_t) (i / k) * Hin, out + (size_t) i * Hout, Hout, g_sh_w[(size_t) e]);
            }
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    if (d.peer != nullptr) {                 // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            std::fprintf(stderr, "strata: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    pt("ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    {
        const int bk = njobs < 5 ? njobs : 5;
        int64_t ent = 0;
        for (int j = 0; j < njobs; ++j) ent += d.jobs_multi[(size_t) j].nt;
        d.run_ms_by[bk] += ms(c3, c4);
        ++d.run_n_by[bk];
        d.run_ent_by[bk] += ent;
    }
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
    if (tl) {
        const int64_t t1 = tl_ns(c1), t2 = tl_ns(c2);
        const int64_t t[7] = {tl_ns(c0), tl_pub ? tl_pub : t1, t1, t2, tl_pf ? tl_pf : t2, tl_ns(c3), tl_ns(c4)};
        tl_layer((int32_t) (d.layers - 1), (int32_t) n_tok, tl_misses, (int32_t) njobs, t);
    }
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    // The hit kernels behind this path (moe_hit_grouped_s2, s2_expert_grouped.cu) read the canonical Q2_0 blob at the
    // compile-time Qwen3.8 shape (H 2560, FF 640) and check no format: a native pack here would be read as Q2_0 and
    // corrupt silently.  Native packs run their experts in verify windows only; refuse loudly if a path ever routes one here.
    if (strata::kernels::cpu::expert_layout().native) {
        d.failed = true;
        d.fail = "the token-graph expert hit path takes only a canonical Q2_0 pack, not a native (GGUF) pack";
        d.fail_layer = d.layers;
        return;
    }
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                d.src->note_async_read(b, cs);   // #1237: a page-locked stage buffer is not recycled under the queued copy
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
                if (lookahead_promote_vram_on()) if (auto* la = dynamic_cast<FileExpertSource*>(d.src)) la->la_vram_hit(d.layers, e);
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **R4.2h: THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, and `bench/micro/act_quant_parity.cu` measured **80 of 80 chunks differing by
        // up to 4.761e-04 relative**.  `quantize_q8_0_scaled` adopts the CPU's rule and scale, and the kernel
        // takes the fp32 array.  Falling back to the old path would silently reintroduce the divergence, so
        // the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        strata::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, d.n_embd,
                                              cs);
        if (d.hit_cpu_order)
            strata::kernels::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        else
            strata::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) cudaEventRecord((cudaEvent_t) d.hit_done, cs);
        // The A/B arm: ONE driver entry here, and nothing else changes.  If the work was waiting for the host
        // to enter the driver, this is what lets it start while the pool runs.
        if (d.hit_poke && d.hit_done != nullptr) (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    strata::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA (R2.1) ================================

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

bool hash_small_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    hash_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        hash_u64(h, 0);
        return true;
    }
    hash_u64(h, 1);
    std::vector<uint8_t> buf(64u << 10);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

bool hash_sampled_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path.string();
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path.string();
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) {
            err = "ArenaExpertSource: short read while hashing pack source " + path.string();
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

bool shared_arena_pack_hash(const std::string& pack_dir, const std::string& experts_path,
                            const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay,
                            uint64_t& out, std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "strata-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);

    const std::filesystem::path pack(pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, h, err)) return false;
    }

    if (std::filesystem::exists(experts_path)) {
        if (!hash_sampled_file(experts_path, h, err)) return false;
    } else if (!gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards.  Sample every distinct source
        // file named by native_experts.txt; this keeps the fingerprint cheap while still tying it to the model
        // bytes rather than only to an equal-size layout.
        const std::filesystem::path first(gguf);
        std::vector<std::filesystem::path> sources{first};
        for (const std::string& name : lay.gguf_file) {
            if (name.empty()) continue;
            const std::filesystem::path p = first.parent_path() / name;
            if (std::find(sources.begin(), sources.end(), p) == sources.end()) sources.push_back(p);
        }
        for (const auto& p : sources) {
            if (!hash_sampled_file(p, h, err)) return false;
        }
    }

    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

namespace {
/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
std::string expert_gguf_file(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, int64_t l, int r) {
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}
}  // namespace

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const strata::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    static const char* roles[3] = {"gate", "up", "down"};
    inputs_.clear();
    if (!from_gguf) { inputs_.push_back({"pack experts.bin", pack_experts}); return; }
    // the same resolution open_gguf / load_experts_gguf use: every (layer, role) tensor and the file it is read from
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            inputs_.push_back({"expert blk." + std::to_string(l) + ".ffn_" + roles[r], expert_gguf_file(gguf, lay, l, r)});
}

bool check_experts_gguf(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, std::string& err) {
    static const char* roles[3] = {"gate", "up", "down"};
    if (lay.gguf_off.size() != (size_t) (3 * lay.n_layers)) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    try {
        std::map<std::string, std::unique_ptr<strata::GgufFile>> files;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                auto& f = files[path];
                if (!f) f = std::make_unique<strata::GgufFile>(path);
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
                const strata::TensorInfo* t = f->find(name);
                const uint64_t want_type = (uint64_t) (r < 2 ? fm.gu_type : fm.d_type);
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? fm.n_ff : fm.n_embd);
                const uint64_t bytes = per[r] * (uint64_t) lay.n_expert;
                const uint64_t payload = f->file_size() - f->data_start();
                std::string why;
                if (t == nullptr) why = "is not in it";
                else if (t->type != want_type)
                    why = std::string("is ") + t->type_name() + ", the pack says type " + std::to_string(want_type);
                else if (t->shape.size() != 3 || t->shape[0] != cols || t->shape[1] != rows ||
                         t->shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (strata::tensor_payload_bytes(*t) != bytes)
                    why = "is not " + std::to_string(per[r]) + " B per expert";
                else if (f->data_start() + t->offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(f->data_start() + t->offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                else if (t->offset > payload || bytes > payload - t->offset)
                    why = "runs past the end of the file (a truncated shard?)";
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: " + name + " in " + path + " " +
                          why + " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

// Plan v0.3 P6: the arena from the model's GGUF shards.  Each layer's gate, up and down tensors hold the 512
// experts one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.  Each role
// is read from its own file (native_experts.txt v4: a shard boundary can fall inside a layer; per role as in
// #255, gopinath87607).  The caller checks the spans first (check_experts_gguf).
// `unbuffered` (Windows, experts_unbuffered): each chunk's 4 KiB-aligned window is read with FILE_FLAG_NO_BUFFERING into
// an aligned buffer and scattered into the blobs - no copy through the file cache when the drive is read anyway.
LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst, const strata::kernels::cpu::ExpertLayout& lay,
                            int threads, bool unbuffered, const std::atomic<int>* ready, const PadMap* pad) {
    // where blob (l, e) goes in `dst`: packed (experts.bin) or the padded layout of pin by need
    auto dst_blob = [&lay, pad](int64_t l, int64_t e) -> uint64_t {
        return pad != nullptr ? pad->blob_off(l, e) : lay.blob_offset(l, e);
    };
    // `ready`: layer l is written only once *ready > l + 1 (a PinnedArena registering its slices meanwhile; the next
    // slice too, since its registration starts on the page that may hold this layer's tail)
    auto wait_ready = [ready](int64_t l) {
        if (ready != nullptr)
            while (ready->load(std::memory_order_acquire) <= l + 1) std::this_thread::yield();
    };
    LoadStats st;
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
#if defined(_WIN32)
    if (unbuffered) {
        uint64_t max_chunk = 0;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            max_chunk = std::max<uint64_t>(max_chunk, std::max<uint64_t>(fm.up_off, lay.bytes[(size_t) l] - fm.down_off) * 16);
        }
        std::mutex err_mu;
        std::string err;
        auto worker = [&]() {
            constexpr uint64_t kSector = 4096;
            const uint64_t cap = (max_chunk + 2 * kSector + kSector - 1) / kSector * kSector;
            uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, (size_t) cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            HANDLE h = INVALID_HANDLE_VALUE;
            std::string open_name;
            auto fail = [&](const std::string& what) {
                std::lock_guard<std::mutex> g(err_mu);
                if (err.empty()) err = what;
                bad = true;
            };
            if (buf == nullptr) fail("cannot allocate a read buffer");
            for (;;) {
                const int64_t l = next.fetch_add(1);
                if (l >= lay.n_layers || bad) break;
                wait_ready(l);
                const auto& fm = lay.fmt[(size_t) l];
                const uint64_t blob = lay.bytes[(size_t) l];
                const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
                const uint64_t at[3] = {0, fm.up_off, fm.down_off};
                for (int r = 0; r < 3 && !bad; ++r) {
                    // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                    const std::string name = expert_gguf_file(gguf, lay, l, r);
                    if (name != open_name) {
                        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
                        const int wide = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, nullptr, 0);
                        std::vector<wchar_t> w((size_t) std::max(wide, 1), L'\0');
                        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, w.data(), wide);
                        h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                        if (h == INVALID_HANDLE_VALUE) {
                            fail("cannot open " + name + " (error " + std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        open_name = name;
                    }
                    const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                    const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                    const uint64_t chunk = per[r] * 16;           // 16 experts per read
                    for (uint64_t done = 0; done < total; done += chunk) {
                        const uint64_t n = std::min<uint64_t>(chunk, total - done);
                        const uint64_t a0 = (src + done) / kSector * kSector;
                        const uint64_t a1 = (src + done + n + kSector - 1) / kSector * kSector;
                        OVERLAPPED ov{};
                        ov.Offset = (DWORD) a0;
                        ov.OffsetHigh = (DWORD) (a0 >> 32);
                        DWORD got = 0;
                        // the window may run past the end of the file: only the tensor's own bytes have to arrive
                        if (!ReadFile(h, buf, (DWORD) (a1 - a0), &got, &ov) || (uint64_t) got < src + done - a0 + n) {
                            fail("short unbuffered read of layer " + std::to_string(l) + " in " + name + " (error " +
                                 std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        const uint8_t* q = buf + (src + done - a0);
                        for (uint64_t k = 0; k < n / per[r]; ++k) {
                            const uint64_t e = done / per[r] + k;
                            std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], q + k * per[r], (size_t) per[r]);
                        }
                    }
                }
            }
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
        };
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        if (bad) {
            st.seconds = -1.0;
            st.ok = false;
            st.error = err.empty() ? "unreadable shard while reading the experts from the GGUF" : err;
            return st;
        }
        st.bytes = lay.total;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return st;
    }
#else
    (void) unbuffered;
#endif
    auto worker = [&]() {
        // #230: `fread` on a `FILE*`, as load_experts_ranges (#89): MSVC's `std::ifstream::read` splits a request
        // into 4095-byte freads, which took this path to 0.02 GiB/s on a Windows install without experts.bin.
        // The guard closes the handle on every return.
        struct Closer {
            FILE* f = nullptr;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } file;
        std::string open_name;
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            wait_ready(l);
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                const std::string name = expert_gguf_file(gguf, lay, l, r);
                if (name != open_name) {
                    if (file.f != nullptr) std::fclose(file.f);
                    file.f = std::fopen(name.c_str(), "rb");
                    if (file.f == nullptr) { bad = true; return; }
                    open_name = name;
                }
                FILE* const f = file.f;
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                const uint64_t chunk = per[r] * 16;           // 16 experts per read
                buf.resize((size_t) chunk);
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, total - done);
                    // 64-bit seek: a shard is tens of GB
                    if (STRATA_FSEEK64(f, src + done) != 0) { bad = true; return; }
                    if (std::fread(buf.data(), 1, (size_t) n, f) != (size_t) n) { bad = true; return; }
                    for (uint64_t k = 0; k < n / per[r]; ++k) {
                        const uint64_t e = done / per[r] + k;
                        std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], buf.data() + k * per[r], (size_t) per[r]);
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
    st.bytes = lay.total;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, uint64_t max_pinned_bytes,
                             const std::string& shared_arena_file) {
    close();
    const std::string path = pack_dir + "/experts.bin";
    // plan v0.3 P6: the layout (canonical, or a native pack's per-layer blobs) was loaded by the driver
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.gguf_off.empty() && !gguf_.empty();
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    if (from_gguf) {
        // every (file, offset) of native_experts.txt must be the tensor it claims, of the pack's type and
        // dimensions and inside its file - before the allocation, so a pack of another model or a truncated
        // shard is a message rather than an arena of plausible wrong experts
        if (!check_experts_gguf(gguf_, lay, err)) { err = "ArenaExpertSource: " + err; return false; }
    } else {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = (uint64_t) f.tellg();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: STRATA_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // STRATA_ARENA_MMAP=1 (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
#if defined(_WIN32)
    static const bool arena_mmap = false;   // POSIX mmap/madvise: Linux only for now
#else
    static const bool arena_mmap = [] { const char* v = std::getenv("STRATA_ARENA_MMAP"); return v && v[0] == '1'; }();
    if (arena_mmap) {
        const uint64_t file_bytes = want + (uint64_t) blob;
        uint64_t have = 0;
        {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (f) have = (uint64_t) f.tellg();
        }
        if (have == file_bytes) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
            map_ = v;
            map_bytes_ = file_bytes;
            base_ = (const uint8_t*) v;
            pinned_bytes_ = 0;
            dev_slice_.clear();
            slice_bytes_ = 0;
            ranges_ = false;
            blobs_ = n_layers * n_expert;
            n_expert_ = n_expert;
            reads_ = 0;
            note_ = "mapped read-only from " + path + " (STRATA_ARENA_MMAP: not locked, not pinned)";
            gib_per_s_ = 0.0;
            load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
            record_inputs(path, gguf_, lay, from_gguf);   // session files: the mapped experts.bin is a model input
            return true;
        }
    }
#endif

    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    ram_warning_.clear();
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (detail::HostMemory hm; shared_arena_file.empty() && detail::host_available_memory(hm)) {
        const uint64_t need = want + (uint64_t) blob;
        const double gib = 1073741824.0;
        char buf[512];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            std::snprintf(buf, sizeof buf,
                          "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short): the load "
                          "may swap or be stopped by the OS. Close other programs (or wait for an engine that is "
                          "still exiting), or run with less RAM: --mmap-experts with --resident-budget-gib N",
                          (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib);
            ram_warning_ = buf;
        }
    }

    uint64_t pack_hash = 0;
    if (!shared_arena_file.empty() &&
        !shared_arena_pack_hash(pack_dir, path, gguf_, lay, pack_hash, err)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.blob_bytes(l) * (uint64_t) n_expert);
    }
    bounds.push_back(want);
    // Pin by need: the arena gets a page-aligned blob STRIDE (blob rounded up to 4 KiB, ~+0.15 %), so every blob starts
    // on a page and any set of blobs can be registered exactly (a canonical blob is 337.5 pages: packed, an isolated
    // blob could never be registered without its neighbours' bytes).  Not with the mapped arena file (STRATA_ARENA_MMAP
    // writes experts.bin from the arena).  The file offsets (loff) stay packed; only the destination moves.
    padded_ = false;
    pad_ = PadMap{};
    if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {   // (a shared arena file has one layout for every process: the packed one)
        padded_ = true;
        uint64_t at = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t b = lay.blob_bytes(l), s = (b + 4095) & ~(uint64_t) 4095;
            pad_.dst_off.push_back(at);
            pad_.blob.push_back(b);
            pad_.stride.push_back(s);
            at += s * (uint64_t) n_expert;
        }
        pad_.total = at;
    }
    const uint64_t arena_bytes = padded_ ? pad_.total : want;   // the spare blob below comes on top, as before
    // Pin by need: the pairs set_pin_priority gave, as byte ranges in priority order.  Neighbours (adjacent blobs) merge
    // into one range that takes the best rank of its members, so the hottest experts are registered first and the
    // number of cudaHostRegister calls stays far below the number of pairs.
    std::vector<std::pair<uint64_t, uint64_t>> need_ranges;
    const bool by_need = padded_;
    if (by_need) {
        // every blob starts on a page and owns its whole stride (pad included), so a run of adjacent blobs is one exact
        // range: [first start, last start + stride).  The best rank of a run's members is its priority.
        struct Ext { uint64_t off, len; size_t rank; int tier; };
        std::vector<Ext> ex;
        ex.reserve(pin_pairs_.size());
        std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
        for (size_t i = 0; i < pin_pairs_.size(); ++i) {
            const int64_t l = pin_pairs_[i].first, e = pin_pairs_[i].second;
            if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || seen[(size_t) (l * n_expert + e)]) continue;
            seen[(size_t) (l * n_expert + e)] = 1;
            ex.push_back({arena_off(l, e), pad_.stride[(size_t) l], i, i < pin_first_ ? 0 : 1});
        }
        std::sort(ex.begin(), ex.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
        std::vector<Ext> merged;
        for (const Ext& x : ex) {
            if (!merged.empty() && merged.back().off + merged.back().len == x.off && merged.back().tier == x.tier) {
                merged.back().len += x.len;
                merged.back().rank = std::min(merged.back().rank, x.rank);
            } else {
                merged.push_back(x);
            }
        }
        std::stable_sort(merged.begin(), merged.end(), [](const Ext& a, const Ext& b) { return a.rank < b.rank; });
        for (const Ext& x : merged) need_ranges.emplace_back(x.off, x.len);
    }
    // #285: on Windows the per-layer registration runs on a thread ahead of the readers, which wait for their
    // layer's slice (the whole arena registered before the load cost ~2.5 s at 33 GiB of 4 KB pages, not hidden).
    // Only where the whole arena would be registered: no cap (STRATA_ARENA_PIN_GIB, multi-GPU), no shared arena.
    // Linux keeps the whole-arena pin (#253). OPT-IN (STRATA_DEFERRED_REGISTER=1): on the RTX 5070 / Windows the
    // arena registered per layer before it is filled decoded ~10% slower than the old order (whole-arena try, sliced
    // fallback after the load) with identical output; the start-time gain does not pay for that.
#ifdef _WIN32
    const char* defer_env = std::getenv("STRATA_DEFERRED_REGISTER");
    const bool deferred = !by_need && max_pinned_bytes == 0 && arena_pin_cap_gib() == -1 && shared_arena_file.empty() &&
                          (defer_env != nullptr && defer_env[0] != 0 && defer_env[0] != '0');
#else
    const bool deferred = false;
#endif
    PinnedArena* a = by_need ? new PinnedArena(arena_bytes + (uint64_t) blob, PinnedArena::ByNeed{}, need_ranges,
                                               max_pinned_bytes, shared_arena_file, pack_hash)
                   : deferred ? new PinnedArena(want + (uint64_t) blob, bounds, PinnedArena::Deferred{})
                              : new PinnedArena(want + (uint64_t) blob, bounds, max_pinned_bytes,
                                                shared_arena_file, pack_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // #285: unbuffered when the drive is read anyway and the file cache could not keep the experts for the next
    // start either (a 64 GB PC); otherwise the buffered readers, which a warm restart serves from the cache
    std::vector<std::string> files;
    if (from_gguf) {
        for (int64_t l = 0; l < n_layers; ++l)
            for (int r = 0; r < 3; ++r) {
                const std::string f = expert_gguf_file(gguf_, lay, l, r);
                if (std::find(files.begin(), files.end(), f) == files.end()) files.push_back(f);
            }
    } else {
        files.push_back(path);
    }
    std::string why;
    const bool unbuffered = experts_unbuffered(files, want + (uint64_t) blob, why);
    const int readers = unbuffered ? std::max(threads, 16) : threads;   // 16 keep a PCIe 5 drive's queue full
    LoadStats st;
    std::atomic<int> ready{0};
    std::thread reg;
    if (deferred) {
        int dev = 0;
        cudaGetDevice(&dev);
        reg = std::thread([a, &ready, dev] {
            cudaSetDevice(dev);
            a->register_slices(ready);
        });
    }
    const std::atomic<int>* rp = deferred ? &ready : nullptr;
    if (from_gguf) {
        st = load_experts_gguf(gguf_, a->data(), lay, readers, unbuffered, rp, padded_ ? &pad_ : nullptr);
    } else {
        if (unbuffered && !padded_) st = load_experts_direct(path, a->data(), loff, lbytes, readers, /*chunk=*/8u << 20, rp);
        if (!unbuffered || padded_ || (!st.ok && st.error.empty()))   // unaligned ranges / the padded layout: the buffered reader
            st = load_experts_ranges(path, a->data(), loff, lbytes, threads, /*chunk=*/8u << 20, rp, padded_ ? &pad_ : nullptr);
    }
    if (reg.joinable()) reg.join();
    std::fprintf(stderr, "strata generate: expert arena read %s (%s)\n", unbuffered ? "unbuffered" : "through the file cache",
                 why.c_str());
    if (!st.ok) {
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        delete a;
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    if (std::getenv("STRATA_VERIFY_ARENA") != nullptr) {   // tests: the loaded arena's checksum, any loader
        std::fprintf(stderr, "strata generate: expert arena checksum %016llx (%.2f GiB)\n",
                     (unsigned long long) fnv1a64(a->data(), want), (double) want / (1ull << 30));
    }
    // the first start: write experts.bin for the mapped starts after this one - only when the drive has room for it
    // and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as before
    std::error_code space_ec;
    const uint64_t free_disk = arena_mmap && from_gguf ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = !space_ec && free_disk >= want + (uint64_t) blob + (2ull << 30);
    if (arena_mmap && from_gguf && !room)
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) (want + (uint64_t) blob) / 1073741824.0);
    if (arena_mmap && from_gguf && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr && std::fwrite(a->data(), 1, (size_t) want, f) == (size_t) want;
        if (ok) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) {
            std::error_code ec;   // replaces an existing file on Windows too (std::rename does not; issue #8)
            std::filesystem::rename(tmp, path, ec);
            ok = !ec;
        }
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    pin_start_.clear(); pin_end_.clear(); pin_dev_.clear(); layer_pcie_.clear();
    ranges_ = false;
    if (a->by_need) {
        // device alias of each registered range's start (device_alias adds the blob's distance from it); one
        // refusal drops the whole table: no PCIe share rather than a wrong pointer
        ranges_ = true;
        for (const auto& r : a->pin_ranges) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + r.first), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                ranges_ = false;
                break;
            }
            pin_start_.push_back(r.first);
            pin_end_.push_back(r.first + r.second);
            pin_dev_.push_back((const uint8_t*) d);
        }
        if (!ranges_) {
            pin_start_.clear(); pin_end_.clear(); pin_dev_.clear();
            pinned_bytes_ = 0;
        } else {
            layer_pcie_.assign((size_t) n_layers, 0);
            n_expert_ = n_expert;   // pinned() reads it; the common tail below sets the same value
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert && !layer_pcie_[(size_t) l]; ++e)
                    layer_pcie_[(size_t) l] = pinned(l, e) ? 1 : 0;
        }
    } else if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = st.gib_per_second();
    load_seconds_ = st.seconds;
    load_read_s_ = st.read_seconds;
    load_copy_s_ = st.copy_seconds;
    record_inputs(path, gguf_, lay, from_gguf);
    return true;
}

void ArenaExpertSource::close() {
#if !defined(_WIN32)
    if (map_ != nullptr) munmap(map_, (size_t) map_bytes_);
#endif
    map_ = nullptr;
    map_bytes_ = 0;
    inputs_.clear();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t off = lay.blob_offset(layer, expert) & ~(uint64_t) 4095;
    const uint64_t end = lay.blob_offset(layer, expert) + lay.blob_bytes(layer);
    madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_WILLNEED);
#endif
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
    return 0;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t off = (lay.blob_offset(layer, expert) + 4095) & ~(uint64_t) 4095;
    const uint64_t end = (lay.blob_offset(layer, expert) + lay.blob_bytes(layer)) & ~(uint64_t) 4095;
    if (end <= off) return 0;
    if (madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_DONTNEED) != 0) return 0;
    return end - off;
#endif
}

int64_t ArenaExpertSource::pin_range_of(uint64_t off, uint64_t len) const {
    // last range starting at or before the blob; it must also end after it (a blob is inside ONE range: merged
    // neighbours are contiguous, and a blob split by a trimmed page is reported unpinned - the safe answer)
    const auto it = std::upper_bound(pin_start_.begin(), pin_start_.end(), off);
    if (it == pin_start_.begin()) return -1;
    const size_t i = (size_t) (it - pin_start_.begin()) - 1;
    return off + len <= pin_end_[i] ? (int64_t) i : -1;
}

uint64_t ArenaExpertSource::arena_off(int64_t layer, int64_t expert) const {
    return padded_ ? pad_.blob_off(layer, expert) : strata::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

bool ArenaExpertSource::pcie_layer(int64_t layer) const {
    if (!ranges_) return device_alias(layer, 0) != nullptr;   // the prefix rule (ExpertSource's default)
    return layer >= 0 && (size_t) layer < layer_pcie_.size() && layer_pcie_[(size_t) layer] != 0;
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (ranges_) return pin_range_of(arena_off(layer, expert), lay.blob_bytes(layer)) >= 0;   // the whole blob inside ONE registered range
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (ranges_) {   // pin by need: the range's device base + the blob's offset inside it
        if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
        const auto& rl = strata::kernels::cpu::expert_layout();
        const uint64_t off = arena_off(layer, expert);
        const int64_t i = pin_range_of(off, rl.blob_bytes(layer));
        return i < 0 ? nullptr : pin_dev_[(size_t) i] + (off - pin_start_[(size_t) i]);
    }
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * lay.blob_bytes(layer);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    reads_.fetch_add(1, std::memory_order_relaxed);
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + arena_off(layer, expert);
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    return base_ + arena_off(layer, expert);   // (the padded layout of pin by need too)
}

}  // namespace strata::core

// ---- Foresight swap space (see include/strata/core/foresight_swap.hpp) ------------------------------------------
namespace strata::core {

bool ForesightSwap::init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                         const std::vector<int>& devices, std::string& err) {
    slots = slots_per_layer;
    n_layers = layers;
    n_expert = experts;
    const size_t ns = (size_t) (layers * slots);
    slot.reset(new Slot[ns]);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    layer_card = card_of_layer;
    layer_dev.resize((size_t) layers);
    card_dev = devices;
    card_stream.assign(devices.size(), nullptr);
    card_mem.assign(devices.size(), nullptr);
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t c = 0; c < devices.size(); ++c) {
        uint64_t bytes = 0;
        for (int64_t l = 0; l < layers; ++l)
            if (card_of_layer[(size_t) l] == (int) c) bytes += (uint64_t) slots * (uint64_t) lay.blob_bytes(l);
        if (bytes == 0) continue;
        const OnDevice on(devices[c]);
        cudaStream_t s = nullptr;
        if (cudaMalloc(&card_mem[c], bytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB on CUDA" + std::to_string(devices[c]) +
                  " (raise --vram-reserve-mib by about that much)";
            return false;
        }
        card_stream[c] = s;
        uint64_t off = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (card_of_layer[(size_t) l] != (int) c) continue;
            layer_dev[(size_t) l] = devices[c];
            const uint64_t bb = (uint64_t) lay.blob_bytes(l);
            for (int s2 = 0; s2 < slots; ++s2) {
                Slot& sl = slot[(size_t) (l * slots + s2)];
                sl.dptr = (unsigned long long) ((uint8_t*) card_mem[c] + off);
                sl.bytes = bb;
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create the copy events";
                    return false;
                }
                sl.ev = ev;
                off += bb;
            }
        }
    }
    if (ring) {   // STRATA_RING: the filler threads read the file tier themselves (one card: checked by foresight_swap_from_env)
        for (int t = 0; t < ring_threads; ++t) ring_fillers_.emplace_back([this, t] { ring_fill_loop(t); });
        return true;
    }
    filler_ = std::thread([this] { fill_loop(); });
    return true;
}

ForesightSwap::~ForesightSwap() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (filler_.joinable()) filler_.join();
    for (auto& t : ring_fillers_)
        if (t.joinable()) t.join();
    for (size_t c = 0; c < card_dev.size(); ++c) {
        const OnDevice on(card_dev[c]);
        if (card_stream[c]) cudaStreamSynchronize((cudaStream_t) card_stream[c]);
        if (card_mem[c]) cudaFree(card_mem[c]);
        if (card_stream[c]) cudaStreamDestroy((cudaStream_t) card_stream[c]);
    }
    if (slot)
        for (int64_t i = 0; i < n_layers * slots; ++i)
            if (slot[(size_t) i].ev) cudaEventDestroy((cudaEvent_t) slot[(size_t) i].ev);
}

void ForesightSwap::fill_loop() {
    int cur_dev = -1;
    for (;;) {
        int64_t idx;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            idx = queue_.front();
            queue_.pop_front();
        }
        Slot& sl = slot[(size_t) idx];
        const int64_t l = idx / slots;
        const int dev = layer_dev[(size_t) l];
        if (dev != cur_dev) { cudaSetDevice(dev); cur_dev = dev; }
        cudaStream_t s = (cudaStream_t) card_stream[(size_t) layer_card[(size_t) l]];
        if (cudaMemcpyAsync((void*) sl.dptr, sl.src, sl.bytes, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
            cudaGetLastError();
            if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: a copy failed - swap space off\n");
            continue;   // never marked issued: the slot is never used
        }
        sl.issued.store(true, std::memory_order_release);
    }
}

// STRATA_RING: one filler thread.  It reads a slot's expert from the file tier (page cache, or the drive) into one of its own pinned
// buffers, queues the copy into the slot and, behind it on the same stream, sets the expert's byte in the router's ring table.  A
// buffer is reused once its copy has finished (four per thread, so the reads run ahead of the copies).
void ForesightSwap::ring_fill_loop(int t) {
    constexpr int kBufs = 4;
    const int dev = card_dev[0];
    cudaSetDevice(dev);
    cudaStream_t s = (cudaStream_t) card_stream[0];
    const size_t mb = (size_t) strata::kernels::cpu::expert_layout().max_blob;
    uint8_t* buf[kBufs] = {};
    cudaEvent_t bev[kBufs] = {};
    bool ok = true;
    for (int i = 0; i < kBufs && ok; ++i) {
        void* p = nullptr;
        ok = cudaHostAlloc(&p, mb, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&bev[i], cudaEventDisableTiming) == cudaSuccess;
        buf[i] = (uint8_t*) p;
    }
    if (!ok) {
        cudaGetLastError();
        if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: look-ahead ring: filler %d cannot allocate its pinned buffers - ring off\n", t);
    }
    int next = 0;
    for (;;) {
        int64_t idx;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) break;
            idx = queue_.front();
            queue_.pop_front();
        }
        Slot& sl = slot[(size_t) idx];
        const int64_t l = idx / slots;
        const int32_t e = sl.expert;   // fixed while the slot is loading and not issued (request_locked skips such slots)
        bool good = ok && !failed.load(std::memory_order_relaxed) && sl.from != nullptr && e >= 0;
        // STRATA_RING_DIRECT=1: a blob already in a page-locked RAM segment is the DMA's source (no staging copy). The read is bracketed
        // until bev[next] fires below, so a give-back cannot unlock the segment under it. Off (default): the staging copy as before.
        const uint8_t* src = nullptr;
        bool direct = false;
        if (good && ring_direct) {
            sl.from->pinned_read_begin();
            src = sl.from->pinned_blob(l, e);
            direct = src != nullptr;
            if (!direct) sl.from->pinned_read_end();
        }
        if (good && !direct) {
            cudaEventSynchronize(bev[next]);   // this buffer's previous copy has finished
            good = sl.from->copy_blob(l, e, buf[next]);
            if (!good) ring_read_fail.fetch_add(1, std::memory_order_relaxed);
            src = buf[next];
        }
        if (good)
            good = cudaMemcpyAsync((void*) sl.dptr, src, sl.bytes, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                   cudaEventRecord(bev[next], s) == cudaSuccess && cudaEventRecord((cudaEvent_t) sl.ev, s) == cudaSuccess &&
                   cudaMemsetAsync(ready_dev + (size_t) (l * n_expert + e), 1, 1, s) == cudaSuccess;
        if (direct) {   // the DMA may still read the segment: it finishes before the bracket closes (and before the buffer index moves on)
            cudaEventSynchronize(bev[next]);
            sl.from->pinned_read_end();
            if (good) ring_direct_reads.fetch_add(1, std::memory_order_relaxed);
            else cudaGetLastError();
        }
        if (!good) {   // not read or not queued: the slot goes back to empty (never marked issued, so never used)
            cudaGetLastError();
            std::lock_guard<std::mutex> smu_lk(smu_);
            if (e >= 0 && where[(size_t) (l * n_expert + e)] == (int16_t) (idx % slots)) where[(size_t) (l * n_expert + e)] = -1;
            sl.expert = -1;
            sl.loading = false;
            sl.ready = false;
            sl.last_ref = 0;
            continue;
        }
        sl.issued.store(true, std::memory_order_release);
        ring_reads.fetch_add(1, std::memory_order_relaxed);
        next = (next + 1) % kBufs;
    }
    for (int i = 0; i < kBufs; ++i) {
        if (bev[i]) { cudaEventSynchronize(bev[i]); cudaEventDestroy(bev[i]); }
        if (buf[i]) cudaFreeHost(buf[i]);
    }
}

bool ForesightSwap::fetch_now(ExpertSource* src, int64_t layer, int32_t expert, unsigned long long& ptr) {
    if (!ring || src == nullptr || failed.load(std::memory_order_relaxed) || layer < 0 || layer >= n_layers || expert < 0 ||
        expert >= n_expert)
        return false;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t key = (size_t) (layer * n_expert + expert);
    const int c = layer_card[(size_t) layer];
    bool queued_now = false;
    int s;
    {
        std::lock_guard<std::mutex> smu_lk(smu_);
        const uint64_t now = completed.load(std::memory_order_acquire);
        s = where[key];
        if (s < 0) {   // not on its way: take a slot of the layer (the router of this layer has run: its flags can change)
            int best = -1;
            uint64_t best_ref = ~0ull;
            double best_score = std::numeric_limits<double>::infinity();
            for (int q = 0; q < slots; ++q) {
                Slot& sl = slot[(size_t) (layer * slots + q)];
                if (sl.loading) {
                    if (!sl.issued.load(std::memory_order_acquire)) continue;
                    const cudaError_t qe = cudaEventQuery((cudaEvent_t) sl.ev);
                    if (qe != cudaSuccess) { if (qe != cudaErrorNotReady) cudaGetLastError(); continue; }
                    sl.loading = false;
                    sl.ready = true;
                }
                if (sl.expert < 0) { best = q; break; }
                if (host_res != nullptr && host_res[(size_t) (layer * n_expert + sl.expert)] >= 0) { best = q; break; }
                if (sl.last_ref + (uint64_t) depth > now) continue;   // a plan of the last windows may still read it
                if (ring_cost) {   // STRATA_RING_COST: the lowest c_l / (1 + age) goes first (the slots of a layer share its c_l)
                    const double sc = evict_score(layer, sl.last_ref, now);
                    if (sc < best_score) { best_score = sc; best = q; }
                    continue;
                }
                if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = q; }
            }
            if (best < 0) { ++now_none; return false; }
            Slot& sl = slot[(size_t) (layer * slots + best)];
            cudaStream_t cs = (cudaStream_t) card_stream[(size_t) c];
            if (sl.expert >= 0) {
                where[(size_t) (layer * n_expert + sl.expert)] = -1;
                if (cudaMemsetAsync(ready_dev + (size_t) (layer * n_expert + sl.expert), 0, 1, cs) != cudaSuccess) {
                    cudaGetLastError();
                    ++now_none;
                    return false;
                }
            }
            sl.expert = expert;
            sl.ready = false;
            sl.loading = true;
            sl.issued.store(false, std::memory_order_relaxed);
            sl.src = nullptr;
            sl.from = src;
            sl.last_ref = now;
            where[key] = (int16_t) best;
            ++copies;
            s = best;
            queued_now = true;
            {
                std::lock_guard<std::mutex> lk(mu_);
                queue_.push_front(layer * slots + best);   // before the predictions: this one is waited for
            }
            cv_.notify_one();
        }
    }
    Slot& sl = slot[(size_t) (layer * slots + s)];
    // No wait at the plan: the filler reads the file and queues the copy, the copy finishes on the card's stream.  A copy that has not
    // landed is left alone (it may serve a later window) and this expert is a CPU miss for this plan, exactly as without the ring.
    if (!sl.issued.load(std::memory_order_acquire)) {   // the filler has not queued it yet
        std::lock_guard<std::mutex> smu_lk(smu_);
        if (sl.expert != expert || failed.load(std::memory_order_relaxed)) ++now_none;   // (the filler gave the slot back)
        return false;
    }
    const cudaError_t qe = cudaEventQuery((cudaEvent_t) sl.ev);
    if (qe != cudaSuccess) {   // cudaErrorNotReady: in flight.  Any other error: also "not landed" (the sticky error is cleared)
        if (qe != cudaErrorNotReady) cudaGetLastError();
        std::lock_guard<std::mutex> smu_lk(smu_);
        if (sl.expert != expert) ++now_none;
        return false;
    }
    {
        std::lock_guard<std::mutex> smu_lk(smu_);
        if (sl.expert != expert) { ++now_none; return false; }
        sl.ready = true;
        sl.loading = false;
        sl.last_ref = completed.load(std::memory_order_acquire);
        ptr = sl.dptr;
        ++hits;
        ++now_hits;
        ++ring_taken;
        if (!queued_now) ++now_waited;
        now_wait_us += (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

void ForesightSwap::ring_skip_plan() {
    std::lock_guard<std::mutex> smu_lk(smu_);
    ++ring_skipped;
}

// STRATA_RING_COST (opt-in, with the ring): per-layer live cost c_l, written by the dispatch thread where the CPU computes its misses
// (expert_pool_dispatch_multi, decode windows) and read without a lock by the ring's guesses and evictions.
void ForesightSwap::cost_setup(int64_t layers) {
    const size_t n = (size_t) (layers > 0 ? layers : 0);
    cost_ema_ = std::vector<std::atomic<double>>(n);
    cost_eff_ = std::vector<std::atomic<double>>(n);
    cost_n_ = std::vector<std::atomic<uint32_t>>(n);
    for (auto& a : cost_ema_) a.store(0.0, std::memory_order_relaxed);
    for (auto& a : cost_eff_) a.store(1.0, std::memory_order_relaxed);
    for (auto& a : cost_n_) a.store(0, std::memory_order_relaxed);
    cost_min_.store(1.0, std::memory_order_relaxed);
    cost_max_.store(1.0, std::memory_order_relaxed);
}

void ForesightSwap::ring_cost_sample(int64_t layer, double us_per_mb) {
    if (!ring_cost || layer < 0 || (size_t) layer >= cost_n_.size() || !std::isfinite(us_per_mb) || us_per_mb < 0.0) return;
    auto& ema = cost_ema_[(size_t) layer];
    auto& n = cost_n_[(size_t) layer];
    const uint32_t k = n.load(std::memory_order_relaxed);
    const double prev = ema.load(std::memory_order_relaxed);
    ema.store(k == 0 ? us_per_mb : prev + 0.05 * (us_per_mb - prev), std::memory_order_relaxed);   // alpha 0.05
    n.store(k + 1, std::memory_order_relaxed);
    cost_refresh();
}

void ForesightSwap::cost_refresh() {
    constexpr uint32_t kMinSamples = 32;
    std::vector<double> measured;
    for (size_t l = 0; l < cost_n_.size(); ++l)
        if (cost_n_[l].load(std::memory_order_relaxed) >= kMinSamples) measured.push_back(cost_ema_[l].load(std::memory_order_relaxed));
    double med = 1.0;   // no layer measured yet: 1.0
    if (!measured.empty()) {
        std::sort(measured.begin(), measured.end());
        const size_t m = measured.size();
        med = m % 2 ? measured[m / 2] : 0.5 * (measured[m / 2 - 1] + measured[m / 2]);
    }
    double lo = 0.0, hi = 0.0;
    for (size_t l = 0; l < cost_eff_.size(); ++l) {
        const bool ok = cost_n_[l].load(std::memory_order_relaxed) >= kMinSamples;
        const double c = ok ? cost_ema_[l].load(std::memory_order_relaxed) : med;
        cost_eff_[l].store(c, std::memory_order_relaxed);
        if (l == 0 || c < lo) lo = c;
        if (l == 0 || c > hi) hi = c;
    }
    if (!cost_eff_.empty()) {
        cost_min_.store(lo, std::memory_order_relaxed);
        cost_max_.store(hi, std::memory_order_relaxed);
    }
}

double ForesightSwap::ring_cost_of(int64_t layer) const {
    if (!ring_cost || layer < 0 || (size_t) layer >= cost_eff_.size()) return 1.0;
    return cost_eff_[(size_t) layer].load(std::memory_order_relaxed);
}

int ForesightSwap::ring_depth(int64_t layer, int base) const {
    if (!ring_cost) return base;
    const double lo = cost_min_.load(std::memory_order_relaxed), hi = cost_max_.load(std::memory_order_relaxed);
    if (!(hi > lo)) return base;
    const double f = std::min(std::max((ring_cost_of(layer) - lo) / (hi - lo), 0.0), 1.0);
    return base + (int) std::lround(f * std::max(0.0, ring_cost_extra));
}

double ForesightSwap::evict_score(int64_t layer, uint64_t last_ref, uint64_t now) const {
    const uint64_t age = last_ref < now ? now - last_ref : 0;
    return ring_cost_of(layer) / (1.0 + (double) age);
}

bool ForesightSwap::take(int64_t layer, int32_t expert, unsigned long long& ptr) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[(size_t) (layer * n_expert + expert)];
    if (s < 0) return false;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) { ++pending; return false; }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) cudaGetLastError();
            ++pending;
            return false;
        }
        sl.ready = true;
        sl.loading = false;
        if (verify) {   // test mode: the bytes the GPU will read must be the expert's own
            std::vector<uint8_t> back((size_t) sl.bytes), want_b;
            const uint8_t* want = sl.src;
            if (want == nullptr && sl.from != nullptr) {   // STRATA_RING: the expert's bytes read again from the file tier
                want_b.resize((size_t) sl.bytes);
                if (sl.from->copy_blob(layer, expert, want_b.data())) want = want_b.data();
            }
            const OnDevice on(layer_dev[(size_t) layer]);
            const bool same = want != nullptr &&
                              cudaMemcpy(back.data(), (const void*) sl.dptr, (size_t) sl.bytes, cudaMemcpyDeviceToHost) ==
                                  cudaSuccess && std::memcmp(back.data(), want, (size_t) sl.bytes) == 0;
            if (same) ++verify_ok;
            else {
                cudaGetLastError();
                ++verify_bad;
                sl.ready = false;                           // never serve it
                where[(size_t) (layer * n_expert + expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
    if (ring) ++ring_taken;
    return true;
}

void ForesightSwap::hold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const size_t key = (size_t) (layer * n_expert + expert);
    const int s = where[key];
    where[key] = kHeld;
    if (s < 0) return;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    sl.expert = kDropped;   // `loading` and `last_ref` stay: a copy in flight and a window that read it are waited for
    sl.ready = false;
    ++dropped;
}

void ForesightSwap::unhold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int16_t& w = where[(size_t) (layer * n_expert + expert)];
    if (w == kHeld) w = -1;
}

void ForesightSwap::note_miss(ExpertSource* src, int64_t layer, int32_t expert) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, true);
}

void ForesightSwap::request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted_copy) {
    if (failed.load(std::memory_order_relaxed)) return;
    // With the RAM tier the ring copies only experts the tier holds (RAM -> VRAM); one that is not in RAM is left to the
    // look-ahead's promotion (NVMe -> RAM), so the drive never reads the same expert twice.  STRATA_RING_RAM_ONLY=0: any.
    static const bool ram_only = [] { const char* v = std::getenv("STRATA_RING_RAM_ONLY"); return v == nullptr || v[0] != '0'; }();
    if (ram_only)
        if (auto* fsrc = dynamic_cast<FileExpertSource*>(src); fsrc != nullptr && fsrc->complement_ready() && !fsrc->has_resident(layer, expert))
            return;
    const size_t key = (size_t) (layer * n_expert + expert);
    if (where[key] != -1) return;                       // already on its way, or held by an exchange (#2134)
    const uint64_t now = completed.load(std::memory_order_acquire);
    if (admit > 1 && !predicted_copy) {
        if (now > miss_at[key] + 4) miss_cnt[key] = 0;
        miss_at[key] = now;
        if (miss_cnt[key] < 255) ++miss_cnt[key];
        if (miss_cnt[key] < admit) return;
    }
    const int c = layer_card[(size_t) layer];
    if (card_round[(size_t) c] != now) { card_round[(size_t) c] = now; card_used[(size_t) c] = 0; }
    if (card_used[(size_t) c] >= budget) { ++over_budget; return; }
    if (src == nullptr) return;
    if (ring) {
        // the router of layer `layer` may already have read the ring flags once the pool is past layer - 2: a slot of it is
        // then refilled only when it is empty or the cache holds its expert (the router finds that one in the cache)
        const int64_t cur = at_layer.load(std::memory_order_acquire);
        if (layer <= cur) { ++ring_too_late; return; }
        const bool may_evict = layer >= cur + 2;
        int best = -1;
        uint64_t best_ref = ~0ull;
        double best_score = std::numeric_limits<double>::infinity();
        bool fresh_only = true;
        for (int s = 0; s < slots; ++s) {
            Slot& sl = slot[(size_t) (layer * slots + s)];
            if (sl.loading) {   // in flight: never taken; landed: an ordinary candidate
                if (!sl.issued.load(std::memory_order_acquire)) continue;
                const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
                if (q != cudaSuccess) { if (q != cudaErrorNotReady) cudaGetLastError(); continue; }
                sl.loading = false;
                sl.ready = true;
            }
            if (sl.expert < 0) { best = s; break; }
            if (host_res != nullptr && host_res[(size_t) (layer * n_expert + sl.expert)] >= 0) { best = s; break; }   // a copy the cache holds too
            if (!may_evict) continue;
            if (sl.last_ref >= now) continue;   // asked for (or predicted) in this window
            fresh_only = false;
            if (ring_cost) {   // STRATA_RING_COST: the lowest c_l / (1 + age) goes first (the slots of a layer share its c_l)
                const double sc = evict_score(layer, sl.last_ref, now);
                if (sc < best_score) { best_score = sc; best = s; }
                continue;
            }
            if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = s; }
        }
        if (best < 0) {
            if (!may_evict) ++ring_guarded;
            else if (fresh_only) ++ring_all_fresh;
            else ++busy;
            return;
        }
        Slot& sl = slot[(size_t) (layer * slots + best)];
        cudaStream_t cs = (cudaStream_t) card_stream[(size_t) c];
        if (sl.expert >= 0) {
            where[(size_t) (layer * n_expert + sl.expert)] = -1;
            // the old expert leaves the router's table before the new copy lands in its place (same stream, queued first)
            if (cudaMemsetAsync(ready_dev + (size_t) (layer * n_expert + sl.expert), 0, 1, cs) != cudaSuccess) {
                cudaGetLastError();
                if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: look-ahead ring: a flag clear failed - ring off\n");
                return;
            }
        }
        sl.expert = expert;
        sl.ready = false;
        sl.loading = true;
        sl.issued.store(false, std::memory_order_relaxed);
        sl.src = nullptr;
        sl.from = src;
        sl.last_ref = now;
        where[key] = (int16_t) best;
        ++card_used[(size_t) c];
        ++copies;
        if (predicted_copy) ++predicted;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(layer * slots + best);
        }
        cv_.notify_one();
        return;
    }
    if (!src->pinned(layer, expert)) return;   // async copies need the pinned arena
    const uint8_t* b = src->blob(layer, expert);
    if (b == nullptr) return;
    int best = -1;
    uint64_t best_ref = ~0ull;
    for (int s = 0; s < slots; ++s) {   // an empty slot, else the one used longest ago that no window can still read
        Slot& sl = slot[(size_t) (layer * slots + s)];
        if (sl.loading) {   // copied in but never asked for since: landed long ago -> an ordinary candidate
            if (sl.last_ref + (uint64_t) depth > now || !sl.issued.load(std::memory_order_acquire)) continue;
            const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
            if (q != cudaSuccess) { if (q != cudaErrorNotReady) cudaGetLastError(); continue; }
            sl.loading = false;
            sl.ready = true;
        }
        if (sl.expert == -1) { best = s; break; }      // never used (a dropped slot, kDropped, waits like a used one)
        if (sl.last_ref + (uint64_t) depth > now) continue;
        if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = s; }
    }
    if (best < 0) { ++busy; return; }
    Slot& sl = slot[(size_t) (layer * slots + best)];
    if (sl.expert >= 0) where[(size_t) (layer * n_expert + sl.expert)] = -1;
    sl.expert = expert;
    sl.ready = false;
    sl.loading = true;
    sl.issued.store(false, std::memory_order_relaxed);
    sl.src = b;
    sl.last_ref = now;
    where[key] = (int16_t) best;
    ++card_used[(size_t) c];
    ++copies;
    if (predicted_copy) ++predicted;
    {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(layer * slots + best);
    }
    cv_.notify_one();
}

std::string ForesightSwap::report() const {
    std::lock_guard<std::mutex> smu_lk(const_cast<std::mutex&>(smu_));
    char buf[320];
    std::snprintf(buf, sizeof buf, "foresight swap: %llu experts served from the swap space, %llu copies (%llu from the "
                                   "router look-ahead), %llu not landed yet, %llu no free slot, %llu over budget%s",
                  (unsigned long long) hits, (unsigned long long) copies, (unsigned long long) predicted,
                  (unsigned long long) pending, (unsigned long long) busy, (unsigned long long) over_budget, verify ? "" : "");
    std::string r = buf;
    if (ring) {
        std::snprintf(buf, sizeof buf, "; look-ahead ring: %llu read from the file tier (%llu failed), %llu predictions too late "
                                       "(layer already routed), %llu refused (next layer, no free slot), %llu refused (all slots this window's)",
                      (unsigned long long) ring_reads.load(), (unsigned long long) ring_read_fail.load(),
                      (unsigned long long) ring_too_late, (unsigned long long) ring_guarded, (unsigned long long) ring_all_fresh);
        r += buf;
        if (ring_direct) {
            std::snprintf(buf, sizeof buf, "; direct from pinned RAM %llu", (unsigned long long) ring_direct_reads.load());
            r += buf;
        }
        std::snprintf(buf, sizeof buf, "; ring: taken %llu (landed), skipped %llu (not landed at plan, CPU), %llu no slot "
                                       "(cumulative since start; the plan never waits)",
                      (unsigned long long) ring_taken, (unsigned long long) ring_skipped, (unsigned long long) now_none);
        r += buf;
        if (ring_cost) {
            std::snprintf(buf, sizeof buf, "; cost %.2f..%.2f us/MB", cost_min_.load(std::memory_order_relaxed),
                          cost_max_.load(std::memory_order_relaxed));
            r += buf;
        }
    }
    if (dropped > 0) r += ", " + std::to_string(dropped) + " dropped by exchanges";
    if (verify) r += ", verified " + std::to_string(verify_ok) + " ok / " + std::to_string(verify_bad) + " BAD";
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const char* v = std::getenv("STRATA_FS_SLOTS");
    const char* rv = std::getenv("STRATA_RING");
    const bool ring = rv != nullptr && std::atoi(rv) != 0;
    const int slots = v ? std::atoi(v) : ring ? 8 : 0;
    if (slots <= 0) return nullptr;
    if (ring && (devices.size() != 1 || strata::kernels::route_ring_ptr() == nullptr)) {
        std::fprintf(stderr, "strata serve: look-ahead ring: %s - swap space off\n",
                     devices.size() != 1 ? "one GPU only" : "the router's ring table is missing (needs STRATA_ROUTE_RESIDENT)");
        return nullptr;
    }
    if (const char* dp = std::getenv("STRATA_VERIFY_DEVICE_PLAN"); dp && std::atoi(dp) != 0) {
        std::fprintf(stderr, "strata serve: foresight swap: off beside STRATA_VERIFY_DEVICE_PLAN (the device would plan "
                             "resident layers without the host)\n");
        return nullptr;
    }
    auto* f = new ForesightSwap();
    auto env_int = [](const char* name, int def, int lo) { const char* e = std::getenv(name); const int x = e ? std::atoi(e) : def; return x < lo ? lo : x; };
    f->ring = ring;
    f->ring_wait = !(rv != nullptr && std::atoi(rv) == 2);
    f->ready_dev = ring ? strata::kernels::route_ring_ptr() : nullptr;
    f->ring_threads = std::min(16, env_int("STRATA_RING_THREADS", 4, 1));
    if (ring && std::getenv("STRATA_FS_DEPTH") == nullptr) f->depth = 2;   // one GPU, no pipelined windows: a plan is done with its slots by the next window
    f->budget = env_int("STRATA_FS_BUDGET", ring ? 1024 : 32, 1);
    f->admit = env_int("STRATA_FS_ADMIT", 1, 1);
    f->depth = env_int("STRATA_FS_DEPTH", ring ? 2 : 4, 2);
    f->verify = env_int("STRATA_FS_VERIFY", 0, 0) != 0;
    const char* rc = std::getenv("STRATA_RING_COST");   // STRATA_RING_COST=1: the ring's copies and evictions by each layer's live CPU cost
    f->ring_cost = ring && rc != nullptr && std::atoi(rc) != 0;
    const char* rd = std::getenv("STRATA_RING_DIRECT");   // STRATA_RING_DIRECT=1: copies from a page-locked RAM blob are DMA'd from it (default off)
    f->ring_direct = ring && rd != nullptr && std::atoi(rd) != 0;
    if (const char* ce = std::getenv("STRATA_RING_COST_EXTRA")) f->ring_cost_extra = std::max(0.0, std::atof(ce));
    std::string err;
    if (!f->init(std::min(slots, 64), layers, experts, card_of_layer, devices, err)) {
        std::fprintf(stderr, "strata serve: foresight swap: %s - swap space off\n", err.c_str());
        delete f;
        return nullptr;
    }
    if (f->ring_cost) f->cost_setup(layers);
    std::fprintf(stderr, "strata serve: foresight swap: %d slots per layer on %zu card(s), up to %d copies per card and "
                         "window, admit after %d miss(es), reuse after %d windows%s\n",
                 f->slots, devices.size(), f->budget, f->admit, f->depth,
                 ring ? (f->ring_wait ? " - LOOK-AHEAD RING: predicted experts read from the file tier, a late one waited for (no CPU)"
                                 : " - LOOK-AHEAD RING (hybrid): predicted experts read from the file tier, a late one left to the CPU")
                 : "");
    if (ring)
        std::fprintf(stderr, "strata serve: look-ahead ring: %d filler threads%s%s\n", f->ring_threads,
                     f->ring_cost ? ", cost-weighted (live CPU us/MB per layer)" : "",
                     f->ring_direct ? ", direct from page-locked RAM (STRATA_RING_DIRECT=1)" : "");
    return f;
}

}  // namespace strata::core
