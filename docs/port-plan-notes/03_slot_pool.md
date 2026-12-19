# 03 - One common VRAM expert-slot pool (Qwen4 host + DeepSeek V4.1 donor)

Read-only analysis. Repos read: /home/Projects/hotrod/Strata-living-ds (Qwen, "Q:"), /home/Projects/hotrod/Strata-ds/src/dsv41 (DeepSeek, "D:").
Labels: (code) = read from source; (doc) = read from a doc, not re-measured; (H) = hypothesis / my estimate; (user) = figure given in the task, not checked.
Units: GB = 1e9 bytes, MiB = 2^20. Qwen page 1.1 MiB = 1.153e6 B (user figure).

## 1. Today: how each side allocates, indexes, fills, frees expert slots

### Qwen (Q)
- Allocation: one arena, uniform blob per slot. `ExpertCache::open` does one cudaMalloc of n_slots*blob (Q: src/core/expert_cache.cpp:602-668, cudaMalloc at :652). `open_sized` allows per-slot sizes (expert_cache.hpp:127). (code)
- Segmented mode (--vram-elastic, default segment 512 MiB): VMM reserve + per-segment map (expert_cache.cpp:428-479, segment size from `set_segment_bytes`, expert_cache.hpp:161). Shrink unmaps tail segments; grow maps them back (expert_cache.cpp:515-579). (code)
- Index: residency table `(layer, expert) -> slot`, `residency_[layer*n_expert+expert]` (expert_cache.cpp:770-774; header :189-191). Layers 48 x 512 experts per the header's own text (expert_cache.hpp:9). (code; see open item on expert count.)
- Fill: admit() hands out slots from one counter `next_free_` and NEVER evicts (expert_cache.cpp:775-792; header :192-196, the "deliberate" comment). Per-layer quota mode exists (set_per_layer_admission, expert_cache.hpp:206-223, expert_cache.cpp:782-786). Fill copies from the host arena: fill_slot / _blocking / _queued (expert_cache.hpp:232-246). (code)
- Free: no eviction. The only free is the VRAM command shrink (generate.cpp:14502-14600): it takes the tail slots, sets host_res[] to kNotResident (generate.cpp:~14553-14560), remembers them in vram_evicted, and on grow refills them, preferring the layer's most-routed miss (generate.cpp:~14575-14600, usage from drive.d.usage). Floor = 128 slots + the prompt loan's 256-token chunk (generate.cpp:~14528-14534). (code)
- Swaps: the adaptive tier swaps experts in place; `replace()` publishes a same-layer replacement (expert_cache.hpp:197-201). (code)
- Stand-ins: route-resident routing biases picks toward resident experts (STRATA_ROUTE_RESIDENT margin, verify.cpp:145, :501-504). The look-ahead learner's VRAM claim refuses ranks at/after the stand-in floor (expert_source.cpp:2948-2954, la_vram_claim). (code)

### DeepSeek (D)
- Allocation: PER LAYER arrays. Each layer gets `n_slots` slots of `unit(x)` bytes (ds4_model.cu:8782-8806, cudaMalloc per layer at :8806). `unit = blob` (or `hblob` for tensor-parallel members) (ds4_model.cu:2864). Under --kv-grow the per-layer arrays are carved from ONE VMM range (the "arena") with 256-byte alignment (ds4_model.cu:8736-8770; ds4_kvgrow.hpp:79-90). (code)
- Budget at load: `budget = (free VRAM - reserve - uma_extra) * o.vram_experts` per device group (ds4_model.cu:8649-8650); then `frac = budget_t / want` and `n_vram = floor(frac * n_exp)` per layer (ds4_model.cu:8650-8693). DS4_PLACE_BY_MISS / _BY_VALUE alter the split (ds4_model.cu:8700-8720 region). (code)
- Spare slot: a layer with >= 2 slots keeps one slot as `spare_vram` for swaps: `n_vram = n_slots - 1` (ds4_model.cu:8782-8789). (code)
- Index: `l.slot[expert] -> slot in layer or -1` (struct Layer ds4_model.cu:1080-1090; fill at :8791 `l.slot[order[i]] = i`). Kernels address `vram_base + slot*unit` (set_vm, ds4_model.cu:8385-8390, slot_addr). (code)
- Fill: at load (hottest-first by profile, ds4_model.cu:8790-8800 order array). Then swap-in through the spare slot (ds4_model.cu:11529-11664; slot table set at :12477). The expert ring (ring_buf, ring_n slots) is a SEPARATE allocation taken from what is left (ds4_model.cu:12700-12720: `fit = (fr - keep)/stride`). DS4_LEND (lend_base arena, ds4_model.cu:7144-7171) and DS4_LEND_RING (ds4_model.cu:12800-12830) reuse the chunk arena's slots as ring slots. (code)
- Free: kv-grow cut evicts/moves per layer by heat (kvgrow_move plan_cut, ds4_kvgrow_move.hpp:55-103; kvg_evict ds4_model.cu:6474, kvg_move :6525, shrink :6740-6762 unmaps arena chunks from the top). Quiesce first: kvg_quiesce waits for swaps, 10 s cap (ds4_model.cu:6419-6431). (code)
- Dense ring (DS4_DENSE_RING=K): two slots of the largest streamed layer image, cudaMalloc'd after load (ds4_model.cu:8106-8122), counted in d.weights (:8117). (code)
- Stand-ins and learner: a stand-in can only use a card-held expert; the stand-in failure table is bucketed by `card_n[layer]` (the layer's card-held count) (ds4_model.cu:~1792-1800). Stand-in pool estimates: ds4_standin_pool.hpp (port of Q's standin_pool). (code)
- Virtual slots (chunked prompt path): `vs_pin` = VRAM slot, or n_slots + CPU place (ds4_model.cu:16079-16089). Recomputed only on that path; a hand-off that changes n_slots must recompute it. (code)

### What the two sides have in common / differ
- Both: VMM ranges exist (Q: expert_cache.cpp:428; D: strata/core/vmm.hpp via ds4_model.cu:40, kvgrow arena ds4_model.cu:8736). Granularity on CUDA is 2 MiB chunks (Q: src/core/vmm.cpp:206 comment; D: ds4_kvgrow_move.hpp:16 chunks_for). (code)
- Q slot = one expert, uniform, fully global, no eviction. D slot = per-layer array, layer-local index, has a spare slot, is heat-evicted. Different address models: Q `base + slot*blob`, D `layer.vram_base + slot*unit`.
- Q has no separate ring/lend/dense-ring allocations; D has four (ring, LEND arena, LEND_RING, dense ring) plus the kv-grow arena. These are the fixed-first VRAM users the pool must absorb.

## 2. Proposal: ONE common slot arena

### 2a. Slot unit
- PAGE = one Qwen expert blob, 1.153e6 B (1.1 MiB, user). Pool = a count of pages.
- A DS expert = 9 pages = 10.38e6 B (since 9 x 1.153e6 = 10.38e6 >= 10.3e6 (user); 0.8% slack). If the DS blob is really 9.8 MB (doc: doc HOTROD-DSV41-PORT.md:105 says "10.3 MB"; KV-GROW-ds.md:22 says 9.8 MB), 9 pages still fit with 6% slack. (H on which blob is right; the engine's unit(l) is the truth at load.)
- Physical grant grain: VMM 2 MiB chunks (granularity; Q vmm.cpp:206, D ds4_kvgrow_move.hpp:16). Do NOT use 512 MiB for the pool: 512 MiB is 466 Qwen pages and 52 DS slots, so a hand-off can strand up to 512 MiB (4.3% of the card). Keep Q's 512 MiB segments only as the current --vram-elastic default. (H on the cost of ~6,000 maps of 2 MiB; measure.)
- Pages straddle chunks: fine, the pool is byte-addressed (a DS slot = 9 consecutive pages, possibly across a chunk edge). Q's slot_offset is `s*blob` already (expert_cache.hpp:263), so a page index is a byte offset.

### 2b. Layout: two regions in one VMM reservation
- One reservation `[0, P)` pages. Region Q = pages [0, qTop) holding Q's slots as today (`base + page*blob`, no change to Q kernels).
- Region D = pages [qTop, P). DS layer arrays must be contiguous per layer for `vram_base + slot*unit` (ds4_model.cu:8806, 8385). So DS keeps one array per layer, laid out in region D. Shrinking D = dropping whole layer arrays or shrinking every array; this needs the same per-layer re-layout that kvg_move does (ds4_kvgrow_move.hpp:55) OR a slot-major layout (band s = all layers' slot s) with per-layer pointer = band_base(s) + layer*unit (kernel address change, see risk 1).
- Hand-off = move the boundary qTop. Only the tail of the outgoing region is unmapped; only the head of the incoming is mapped. Same shape as Q's shrink (expert_cache.cpp:515) and D's kv-grow tail unmap (ds4_model.cu:6760-6762).

### 2c. Per-model slot table
- Q: unchanged residency_ (expert_cache.cpp:770); slot ids are page ids inside [0, qTop). The per-layer quota (expert_cache.cpp:782-786) is the natural "few slots" fallback.
- D: l.slot[expert] (ds4_model.cu:1080) stays layer-local; add the band/region map: (layer, slot) -> page = regionD_base + f(layer, slot). Keep spare_vram per layer (ds4_model.cu:8785).
- The ring, LEND arena and dense ring become POOL CLIENTS (pages granted to them), not fixed-first allocations (ds4_model.cu:12700-12720 fit-to-what-is-left goes away).

### 2d. API (new, one owner object; name illustrative)
- `grant(model, npages)` / `revoke(model, npages)` - change a region boundary; returns the pages actually mapped (driver may refuse, as expert_cache.cpp:548-579 already does).
- `minimum(model)`: pages the model keeps: Q = 48 (one per layer) + 128 (prompt floor, generate.cpp:~14528-14534) = 176 pages; D = 60 layers x 1 slot x 9 pages = 540 pages (layers count from docs: 15,360 experts = 60 x 256, HOTROD-DSV41-PORT.md:26; the stand-in floor of 1 slot/layer is (H): D stand-ins need a card-held expert in the layer, ds4_model.cu:~1792).
- `state()`: per model: slots, pages, bytes, card_n per layer (D) / residency fill (Q).
- Engine-side: a `handoff(to)` that runs quiesce -> revoke -> grant -> fill (section 2e).

### 2e. Hand-off order (no restart)
1. Stop the decoding model's in-flight work: D: kvg_quiesce-style wait for swaps (ds4_model.cu:6419); ring fills and LEND/LEND_RING fills stop (ring_x_on, ds4_model.cu:1997; ring thread). Q: adapt_quiesce + ver.wait_commit (generate.cpp:14520-14523). Any fill in flight into a page being revoked is the race (risk 1).
2. Revoke from the outgoing model: tail pages first; its residency rows cleared (Q: host_res -> kNotResident, res_upload; D: l.slot[e] = -1, card_n[layer] -= 1, as kvg_evict does at ds4_model.cu:6474-6500). No write-back: weights are read-only copies in RAM/file.
3. Grant to the incoming model: map its region's new pages (chunks of 2 MiB).
4. Fill in this order: (a) the incoming model's minimum set (its stand-in floor: one per layer), so it can decode at once with stand-ins; (b) its hottest experts by profile (D: order array, ds4_model.cu:8790-8800; Q: drive.d.usage, generate.cpp grow path); (c) the rest. Fills are async and queued (Q: fill_slot_queued, expert_cache.hpp:243); sync once at the end.
5. Resume the incoming model; its learner and stand-in tables are re-read (section 2f).
Measured-or-not: none of this is measured; (H) the fill is bounded by the source bandwidth: RAM if the expert is in RAM, else NVMe (memory note: NVMe ~2.9 GB/s Gen3 ceiling, Qwen decode NVMe-bound). At 3 GB of pool that is ~1 s from NVMe, more if D's experts are not in RAM.

### 2f. Stand-ins and the look-ahead learner with few slots
- Q: route-resident stand-ins use the residency table (verify.cpp:145-150). With few slots, more picks miss, so the stand-in floor (STRATA_ROUTE_RESIDENT_RANKS, default 6-9, generate.cpp:~4609-4616) covers less. The learner's VRAM claim already skips ranks at/after the stand-in floor (expert_source.cpp:2953-2954); it should also read the Q page count (a fewer-slot pool = fewer claimable cells). (H: whether the learned look-ahead keeps its gain at 2k pages is untested.)
- D: the stand-in failure table is bucketed by card_n (ds4_model.cu:~1792-1800). A hand-off that changes card_n moves the bucket; the learner re-learns per bucket, and the fallback is the layer's pooled EMA (`tail_pool`) while a bucket has < 16 samples. So D's learner already adapts to slot count changes, but its buckets must be re-read after a hand-off, not reset. (code for the bucket; H for the learning speed.)
- The look-ahead learner's predictions index experts, not slots: no change needed on the prediction side.
- Minimum: with D at 1 slot per layer, a D pick outside that slot goes to the CPU lane. That is slow but correct (the CPU lane exists for every expert: ds4_model.cu:1082, Layer::host). (code for CPU lane; H for the speed.)

## 3. VRAM budget (11.9 GB usable, user). Fixed costs first.

Fixed terms (all resident in both states):
- Q dense ~1.2 GB (user; not re-checked).
- Q K/V: 3.35 GiB at 262K = 3.60 GB (doc KV-GROW-ds.md:90, which quotes Q); at 32K ~0.45 GB (H: linear in context). With --vram-elastic the whole K/V is in VRAM (VRAM_ELASTIC.md:125; --kv-grow is off).
- D dense: 5.86 GB full (user) OR 1.99 GB with DS4_DENSE_RING K=5 (user). Doc says 6.2 GB dense (HOTROD-DSV41-PORT.md:26). (open: which is the current number)
- D K/V: 0.494 GB at 262K, 0.062 GB at 32K (KV-GROW-ds.md:120-122). (doc)
- D ring/dense-ring slots: 2 x largest streamed image (ds4_model.cu:8106-8118). Size unknown: 0.4 GB used as a placeholder (H).
- CUDA context, buffers, prompt loan floor, misc: 1.0 GB (H, placeholder; the VRAM command floor is 128 slots + a 256-token loan, generate.cpp:~14528).

Fixed (262K, ring K=5) = 1.2 + 3.60 + 1.99 + 0.49 + 0.4 + 1.0 = 8.68 GB.
Fixed (32K, ring K=5) = 1.2 + 0.45 + 1.99 + 0.06 + 0.4 + 1.0 = 5.10 GB.

Pool total = 11.9 - fixed:
- 262K: 3.22 GB = 2,790 pages.
- 32K: 6.80 GB = 5,897 pages.

A. Qwen decoding, DS minimum:
- DS min = 60 x 9 pages = 540 pages (0.62 GB).
- 262K: Qwen max = 2,790 - 540 = 2,250 pages (2.6 GB) = ~2,250 Qwen experts (of 24,576 = 48 x 512). The measured best (4,105 slots, expert_cache.hpp:13-14) needs ~5.4 GB, which is not available at 262K with a dense ring.
- 32K: Qwen max = 5,897 - 540 = 5,357 pages (~6.2 GB), close to the measured 4,105 slots but above it.

B. DeepSeek decoding, Qwen minimum:
- Qwen min = 176 pages (0.20 GB).
- 262K: DS max = (2,790 - 176) / 9 = 290 slots (4.8 per layer; 3.0 GB). Today's DS card holds 270 slots (HOTROD-DSV41-PORT.md:26), so this is a small gain at 262K.
- 32K: DS max = (5,897 - 176) / 9 = 635 slots (10.6 per layer; 6.6 GB).

C. Dense-full check (no ring, 5.86 GB):
- 262K: 1.2 + 3.60 + 5.86 + 0.49 + 1.0 = 12.15 GB > 11.9 GB even with an empty pool. The dense ring (or a smaller context) is required for both models resident at 262K.
- 32K: 1.2 + 0.45 + 5.86 + 0.06 + 1.0 = 8.57 GB; pool 3.33 GB = 2,890 pages; DS max = (2,890-176)/9 = 301 slots; Qwen max (Qwen decoding) = 2,350 pages. The dense ring saving (3.9 GB, about 3,400 pages) is what makes room for DS slots at 32K with dense-full not used.

Note: the arithmetic uses 1 GB = 1e9. In GiB terms the numbers move by ~7%.

## 4. Risks and open decisions

Hardest risk (1): a revoke or hand-off while a fill or swap is in flight writes into pages being unmapped or reassigned. D already has this class of bug: the ring free vs same-layer swap stale-write race (memory note project_ring_swap_stale_write_race, 30 Nov; docs/RING-SWAP-RACE-ds.md exists in Strata-ds/docs). The hand-off must quiesce everything that writes into the pool first (kvg_quiesce pattern, ds4_model.cu:6419; ring_x_on, ds4_model.cu:1997), and it needs one owner of the page map.

Other risks:
2. DS address model: `vram_base + slot*unit` per layer (ds4_model.cu:8806, 8385). A common region needs either per-layer re-layout on every resize (kvg_move cost) or slot-major bands with a per-layer pointer table (kernel change in ds4_iq.cu / ds4_kernels.cu, not read here). (H on cost.)
3. Q no-eviction admit (expert_cache.cpp:790). A pool that shrinks needs a victim choice. Precedent: plan_cut's heat rule (ds4_kvgrow_move.hpp:55) and Q's shrink-tail rule. Choosing wrong evicts the hot set.
4. Two code bases. Q is Strata-living-ds, D is Strata-ds (separate repos). "One engine" means one of them takes the other's pool code. Not decided.
5. Fixed-first allocations: ring (ds4_model.cu:12700-12720), LEND arena (ds4_model.cu:7144-7171), dense ring (ds4_model.cu:8106-8122), and the vision tower's reserve (ds4_model.cu:12700 comment) must all become pool clients or be counted as fixed. Each change is a VRAM-fit change.
6. Learner state: D's stand-in buckets key on card_n (ds4_model.cu:~1792); Q's claims key on ranks (expert_source.cpp:2953). A hand-off that changes the count must keep, not reset, the learned state (memory: learned state must not be deleted, feedback_tests_must_not_delete_learned_state).
7. Virtual slots vs_pin (ds4_model.cu:16079-16089) and DS4_LEND_RING's slot numbering must follow n_slots after a hand-off.
8. Expert-size and count mismatches (open, must be checked on the live engines, not here):
   - Q expert: 1.1 MiB (user) vs 5413 MiB / 4105 slots = 1.32 MiB (expert_cache.hpp:13-14, an older Qwen3.6 measurement).
   - Q experts per layer: 512 (expert_cache.hpp:9) vs "256 experts" in docs/MODELS.md:266 (model unnamed there).
   - D expert: 10.3 MB (user; HOTROD-DSV41-PORT.md:105) vs 9.8 MB (KV-GROW-ds.md:22, 126).
   - D dense: 5.86 GB (user) vs 6.2 GB (HOTROD-DSV41-PORT.md:26).
   Each changes the page count and the fit by 5-15%.
9. Open decisions:
   a. Slot unit: PAGE = Q blob with DS = 9 pages (proposed) vs a separate DS arena of 10.3 MB slots and a byte-level pool.
   b. Grain: 2 MiB VMM chunks (proposed) vs 512 MiB (Q's current default).
   c. Q K/V: fixed (as today with --vram-elastic) vs in the pool (a context-size trade; at 262K it costs 3.6 GB, about 3,100 pages).
   d. D dense ring always on at 262K (required by budget C) vs a choice.
   e. Minimums: Q 48 pages + 128 floor; D 1 slot per layer (proposed) vs 2 (the spare slot needs >= 2 slots per layer, ds4_model.cu:8782-8786).
   f. Eviction policy for the pool (heat, LFU or LRU) and whether D's profile order seeds it.
   g. Whether the hand-off waits for the outgoing model's in-flight request, or refuses (Q refuses while batch slots decode: generate.cpp VRAM command checks).
