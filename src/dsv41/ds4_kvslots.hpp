// Strata. src/dsv41/ds4_kvslots.hpp - the ownership ledger of --kv-grow for DeepSeek: which granule of a card's VRAM arena holds
// an expert and which holds K/V cells.  Pure host code, no GPU: it says what a move may do and what an inconsistency is.
// It does NOT move any memory.  The engine does not use it yet (docs/KV-GROW-ds.md, "Next"): giving a resident expert slot
// back to the K/V touches the per-layer arrays, vram_tab, card_n, xptr, the ring and the lend arena, and is not built.
//
// Granules are the unit a slot can be given back in (a chunk of the arena, a whole number of expert slots or K/V pages).
// Each granule is Free, Expert(id) or Kv(pool).  Every move is checked; a refused move changes nothing and says why.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::ds4::kvslots {

enum class Kind : uint8_t { Free = 0, Expert = 1, Kv = 2 };

struct Owner {
    Kind kind = Kind::Free;
    int64_t id = -1;   ///< Expert: the expert's id (layer * n_exp + expert); Kv: the K/V pool; Free: -1
    bool operator==(const Owner& o) const { return kind == o.kind && id == o.id; }
};

class Ledger {
public:
    explicit Ledger(int64_t granules) : own_(granules < 0 ? 0 : (size_t) granules) {}

    int64_t size() const { return (int64_t) own_.size(); }
    Owner owner(int64_t g) const { return ok(g) ? own_[(size_t) g] : Owner{}; }

    /// Gives granule g to an expert (it must be free).  Refuses otherwise.
    bool assign_expert(int64_t g, int64_t expert, std::string& why) {
        if (!ok(g)) return refuse(why, "granule " + std::to_string(g) + " is out of range");
        if (own_[(size_t) g].kind != Kind::Free)
            return refuse(why, "granule " + std::to_string(g) + " is not free (owned by kind " +
                                   std::to_string((int) own_[(size_t) g].kind) + ")");
        own_[(size_t) g] = Owner{Kind::Expert, expert};
        return true;
    }

    /// Gives granule g to K/V pool `pool`.  The granule must be free or an expert whose id is `evict` (the caller moved it out
    /// first, so evict must be the expert that owns it).  Refuses a granule the K/V already holds.
    bool give_to_kv(int64_t g, int64_t pool, int64_t evict, std::string& why) {
        if (!ok(g)) return refuse(why, "granule " + std::to_string(g) + " is out of range");
        const Owner& cur = own_[(size_t) g];
        if (cur.kind == Kind::Kv) return refuse(why, "granule " + std::to_string(g) + " is already K/V (pool " + std::to_string(cur.id) + ")");
        if (cur.kind == Kind::Expert && cur.id != evict)
            return refuse(why, "granule " + std::to_string(g) + " holds expert " + std::to_string(cur.id) +
                                   ", not the expert named for eviction (" + std::to_string(evict) + ")");
        own_[(size_t) g] = Owner{Kind::Kv, pool};
        return true;
    }

    /// Takes granule g back from K/V pool `pool` (it must be that pool's) and frees it.
    bool release_kv(int64_t g, int64_t pool, std::string& why) {
        if (!ok(g)) return refuse(why, "granule " + std::to_string(g) + " is out of range");
        const Owner& cur = own_[(size_t) g];
        if (cur.kind != Kind::Kv) return refuse(why, "granule " + std::to_string(g) + " is not K/V");
        if (cur.id != pool) return refuse(why, "granule " + std::to_string(g) + " belongs to pool " + std::to_string(cur.id) +
                                                    ", not " + std::to_string(pool));
        own_[(size_t) g] = Owner{};
        return true;
    }

    /// Frees an expert's granule (the expert leaves the card).  It must hold that expert.
    bool release_expert(int64_t g, int64_t expert, std::string& why) {
        if (!ok(g)) return refuse(why, "granule " + std::to_string(g) + " is out of range");
        const Owner& cur = own_[(size_t) g];
        if (cur.kind != Kind::Expert || cur.id != expert)
            return refuse(why, "granule " + std::to_string(g) + " does not hold expert " + std::to_string(expert));
        own_[(size_t) g] = Owner{};
        return true;
    }

    int64_t count(Kind k, int64_t id = -2) const {
        int64_t n = 0;
        for (const Owner& o : own_)
            if (o.kind == k && (id == -2 || o.id == id)) ++n;
        return n;
    }

    /// The invariants, as a list of violations (empty when consistent).  Every granule has exactly one owner by construction;
    /// what can break is the counts the engine keeps beside the ledger: `expect_experts` and `expect_kv` are what it believes.
    std::vector<std::string> check(int64_t expect_experts, int64_t expect_kv) const {
        std::vector<std::string> v;
        const int64_t e = count(Kind::Expert), k = count(Kind::Kv);
        if (e != expect_experts)
            v.push_back("experts on the card: ledger has " + std::to_string(e) + ", the engine believes " + std::to_string(expect_experts));
        if (k != expect_kv)
            v.push_back("K/V granules: ledger has " + std::to_string(k) + ", the engine believes " + std::to_string(expect_kv));
        if (e + k + count(Kind::Free) != size())
            v.push_back("granules do not add up to the arena size");
        return v;
    }

private:
    bool ok(int64_t g) const { return g >= 0 && g < size(); }
    static bool refuse(std::string& why, const std::string& what) {
        why = what;
        return false;
    }
    std::vector<Owner> own_;
};

}  // namespace strata::ds4::kvslots
