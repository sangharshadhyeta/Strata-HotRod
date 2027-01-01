// Donor experts on the tiers: VRAM slots for donor experts.  A pick whose expert is in a slot is computed on the card, every
// other pick on the CPU pool from the donor RAM tier.  After a window the most used donor experts take the least used slots,
// by the same decayed-use rule as the host's VRAM swaps; the copy runs on its own stream into the spare slot, so no
// computation waits for it.  7 slots per donor pool row: 6 the router may run and 1 spare.
// The room is reserved before the host's expert cache is sized, so the host's cache gets that much smaller.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::qdh {

struct DonorBlob;

constexpr int kDonorSlotsPerRow = 7;   ///< 6 run + 1 spare (the owner's rule; the step-40 default)
constexpr int kDonorK = 8;             ///< entries per row in the scratch buffers (the donor runs up to 6)
constexpr int kDonorRows = 16;         ///< window rows one card launch takes; a larger window runs as chunks of 16

/// Allocates `n_slots` slots of blob_bytes.  false (nothing kept): no device memory.  Called once, before the cache sizing.
bool donor_slots_reserve(int n_slots, size_t blob_bytes);
/// The usage rule's two values: the host cache's --adapt-decay and --adapt-min-gain.
void donor_slots_set_rule(float decay, float min_gain);
/// Step 42's card-resident mode: a launch that misses its bounded wait loses only that window's card picks; the
/// slots and the card path stay on for later windows.  Off (the step-40/41 default): the first timeout turns the
/// whole card path off and the rest of the run is CPU-only.
void donor_slots_set_resident(bool on);

struct DonorGpuPick {
    int slot = -1, row = 0, k = 0;
    float* out = nullptr;   ///< [n_embd] host
};

class DonorSlots {
public:
    static DonorSlots* get();   ///< null: nothing reserved, or the card path failed
    /// The slot holding (donor layer, expert) with its copy landed, else -1.
    int slot(int64_t donor_layer, int64_t expert);
    /// Allocates the card path's working buffers for one donor shape.  Call at row open, before any window: an allocation
    /// while a window's GPU waits on the host can block on that wait.  false: no memory; the card path is off.
    bool prepare(int n_embd, int n_ff);
    /// Launches the picks' gate/up and down on the card.  x: [n_rows][n_embd] host, the rows' mapped inputs.  false: not taken.
    bool launch(int gu_type, int d_type, size_t up_off, size_t down_off, int n_embd, int n_ff, const float* x, int n_rows,
                const std::vector<DonorGpuPick>& picks);
    /// Waits for the launched work and writes each pick's output.  false: it did not finish; the card path is off from now.
    bool finish();
    /// Whether the card-resident mode is on (step 42): chunks of any window size take the card, and a slow
    /// window loses only its card picks instead of turning the whole path off.
    bool resident() const { return S.resident; }
    /// One use of (donor layer, expert) by the router.
    void note(int64_t donor_layer, int64_t expert);
    /// Whether (donor layer, expert) is hot enough to take a slot now; if so the slot to copy into, else -1.
    int choose(int64_t donor_layer, int64_t expert) const;
    /// Starts the copy of the expert's blob into `slot` (spare stream).  The slot is used once the copy has landed.
    void admit(int slot, int64_t donor_layer, int64_t expert, std::shared_ptr<const DonorBlob> blob, size_t bytes);
    /// The copies that may still start now (one spare per 7 slots).
    int copies_free();
    void decay();

    struct Stats {
        uint64_t gpu_picks = 0, copies = 0, evictions = 0, timeouts = 0, lost_picks = 0, launches = 0;
        double launch_ms = 0.0, wait_ms = 0.0;
        int slots = 0, filled = 0;
    };
    Stats stats() const;
};

}  // namespace strata::qdh
