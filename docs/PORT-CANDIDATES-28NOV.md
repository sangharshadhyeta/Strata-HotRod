# Main features not yet on the DeepSeek branch (28 November 2026)

Method: `git log --cherry-pick` of main (`next`) against `upstream-dsv41` found 671 commits with no equal patch.
192 were set aside by the files they touch (docs 174, Inkling/Edge0 14, tests 3, Intel 1). Six Haiku agents went through
the other 479 and judged each against the DeepSeek code. Per-commit rows with evidence:
`port-candidates-28nov/review_*.tsv`.

| Verdict | Commits |
|---|---|
| Candidate (DeepSeek lacks it) | 173 |
| DeepSeek already has it | 110 |
| Docs, version, test-only | 73 |
| Not applicable | 59 |
| Replaced later on main | 43 |
| Measured as no gain in its latest form | 21 |

**How far to trust this.** Many verdicts come from commit messages and searches, not full diffs, and nothing was run.
"Checked" below means I read the DeepSeek code myself. Every speed figure is from the Qwen or Edge0 engine, not DeepSeek.
Several commits often make one feature: the 173 candidates are about 75 entries (sections 1-3 and 5).

**Done since this list was made:** R1 (`f89b0f1a5`), R2 (`c4364340a`), R3 (`d97b81b34`, without the prompt-cache hunks), R4
(`6981ee68e`) and Q5 (the rank floor).

## 1. Speed

| # | Feature | Measured on main | Size | Commits | Note |
|---|---|---|---|---|---|
| S1 | Stand-ins while reading the prompt | Qwen, 76-118 token prompts: 1.3-1.8 s against 2.3-2.8 s | medium | 52724784c, bea6fadbe | Checked: DeepSeek applies stand-ins to decode tokens only |
| S2 | Rank-weighted expert placement | Qwen, 131K: mean +7.5%, drive waits -45% / -16% | small | c5f1d87c1, fc5c3107e | Checked: DeepSeek places by plain pick counts |
| S3 | Placement learned from use | Edge0, 3060: short prompts 14.6 to 20.0 tok/s, code 16.3 to 18.2 | small | 2d0fca7d1, b8b351c2d | Overlaps S2 |
| S4 | Router look-ahead while reading the prompt | Qwen, 150-260 tokens: 8.4-10.8 s to 3.8-5.8 s | medium | 070aec1aa | DeepSeek queues some experts early on long prompts; prompts under 96 tokens take another path (84 tokens took 11.5 s today) |
| S5 | Prompt read concurrency | Qwen, 2,000 tokens: 29.4-30.2 s to 20.0-21.0 s | small | 588c3ef61 | DeepSeek has its own reader; needs checking first |
| S6 | Cross-layer swap | Qwen: 22.7 against 21.4 tok/s, one run | medium | 22f967028, 9818c9981, 9f56e6ebb, 3d28ebbd0 | |
| S7 | Placement by which layers miss | Qwen: VRAM hits 72% to 80%, speed not shown | medium | f243869f7, 444e4bbff, d6ea24943 | |
| S8 | Double slots | not measured; also fixes a fault | medium | db643e0ce, 9279a5e90, eb8762752 | |
| S9 | Second-pass swaps of replaced experts | not measured here | medium | ed5a34188, 485564d0f, cb04d589b | |
| S10 | Masking, later work: masked experts leave RAM first, swap among resident ones | Qwen: drive reads -20%, decode not faster | small-medium | 12c375a34, 927f00485, 6f3c36b21, 987f8bae6 | DeepSeek has `DS4_MASK=learn`; an unmerged branch `ds-mask-resident` exists |
| S11 | Learner records inside the combine step | Qwen: the separate steps cost 7.5% of decode | medium | cc12cf892 | |
| S12 | Router, mask, stand-in and learner in one step | not measured | medium | 27a18889b, 8c22af6f0 | |
| S13 | Read-ahead order and learner timing | Qwen: about +2% for the order | small | 655acb19c, d88ed4ff6, db8a29093, 5025cb55f, b3185dc05, 74218bc23 | |
| S14 | Stand-in strictness per request | Qwen: +50-150% with ranks 6-9, answers read as correct | medium | 6e8596f26 | Trades exactness; per-part version gave no gain and was removed |
| S15 | Smaller server items | e.g. status lock 650 ms to 19 ms over 80k tokens | small | c7900d7b9, 0d9f4ce49, b6f73c09a, 98ee5db22 | |

## 2. Quality (stand-ins and skipping)

| # | Feature | What it does | Size | Commits |
|---|---|---|---|---|
| Q1 | Substitute-fit learner | Learns a correction per stand-in pair from the layer input. DeepSeek has one number per pair | large | 4cae18ee8, 3f50a53f2, 42fe932ad, 2d8124cd4, 850ddf078, b919a6db8, 7c567e0dd, d8bcc6f7b, 9883ee5dc, fb9b44242, b7bd02f5b, aa797a106, d3b34a33a, 31db99611 |
| Q2 | Per-layer thresholds and budget (RCO-style) | Stricter where a skip or stand-in costs more | medium | 7fb4a7fc5, 80b2a3dfc, ee14a3a91, 7bfa736b3, c39063d2b, 20e4f763d |
| Q3 | Per-layer learning | Measures each layer's cost of a skip from real work | large | 6cd16415c |
| Q4 | Low-rank copies of skipped experts | A rough copy instead of nothing; no speed or quality win shown yet | large | acb434a95, 6f6c97618 |
| Q5 | Rank floor for weight skipping | Checked: DeepSeek's skip can drop a top-ranked pick | small | ea7bb8743, f576b124d |
| Q6 | Re-check improvements | Gating, paired tests, saved state, margins | medium | 8d788837a, 625c19635, ae47f36fd, f4dcc9ddd, 43d803f24, 5839758f1, 6fa52a9c5, 1757a7d3f, 79b879653, 4e0b5d18d |
| Q7 | Smaller rules | Weight floor, rank-distance gate, per-size budgets, rollback (never run live) | small to large | 890990bbb, 6e18f9e72, 9b8e3aef5, 6264cfc4b |

## 3. Reliability and security

| # | Feature | Size | Commits | Note |
|---|---|---|---|---|
| R1 | Model-file header check can overflow | one line | f89b0f1a5 | Checked: still on DeepSeek |
| R2 | A request with no end event gives a silent empty answer | small | c4364340a | Checked: missing |
| R3 | Picture requests can deadlock with parallel requests | small | d97b81b34 | |
| R4 | Misleading restart advice after an engine death | small | 6981ee68e | |
| R5 | Calibration: wait for a killed engine, check the chosen set | small | f2ca48756, 5336e50a5, fd6f1af18, 0e45d4d50 | |
| R6 | Installer fixes | small | cf94822b7, 075732b18 | |
| R7 | Unsure, need reading first | small to medium | 82a103375, 49c3ccfdd, d5de3f455, d5d97f50b, ac1ade5f2, 7b0d56469, ad5831c81, 33529ca80, 0243d82ac, 5dd25e4a9, 8e1f42c98, 566ea9da1, 274cc4eb4, 76cc18915 | |

## 4. Set aside

- Drafter work: DeepSeek runs Maya-XS here without a drafter.
- Prompt cache kept on disk: one agent listed it as missing, but DeepSeek keeps conversations in its own slot folder.
  Only whether it covers the same next-turn case is open.
- Flip re-check off: faster on Qwen, but slower on DeepSeek on 9 November (4.6-6.3 against 5.1-8.1 tok/s). It stays on.
- Online tuner: a tie on main (25.6 against 25.4 tok/s).

## Suggested order

1. R1-R4 and Q5: small and certain.
2. S2 and S3: small, with the largest measured gains for their size.
3. S1, S4 and S5: prompt reading.
4. S10, S6, S7: what stays on the card and in RAM.
5. Q2, then Q1: the large quality pieces.

Each speed item needs alternated runs on Maya-XS; a single run varies by about 7%. This is several days of work, not one evening.

## 5. The other 71 candidate commits

Not grouped into the rows above. Feature names are the agents' own; none of these was checked by me.

| Feature | Commits (date) | First commit's subject | Value, as judged |
|---|---|---|---|
| aux cpu copy threads | 2ff83b676 (10-19) | prompt copy threads leave the host's CPU; page-cache counter counts copy decisions only | speed; not measured in commit; small |
| budget with re-check off | 7cf5e8d71 (11-09), 95a924b02 (11-09) | re-check off: the learned stand-in budget is a fixed bound (default); the stand-in learner's scale and risk fa | reliability: open tail broke JSON and code (24 Oct, Qwen); small |
| calibration feature step | bfc274bd0 (11-21) | calibration reaches our defaults: it runs by default, trains the learners on this PC, and measures our feature | speed; commit: video review on a 24 GB card decode 103 -> 87 tok/s with defaults fitted to a 12 GB card; size large |
| calibration opt-in switches measured on/off | 88b35a26e (11-21) | calibration: opt-in bit-exact switches are measured the other way round (STRATA_POOL_DEP); docs for the featur | speed; commit: STRATA_POOL_DEP on 3060 15.4/19.7/23.1/15.9 off vs 16.8/18.8/23.5/16.3 on (tie; the switch stays opt-in); size medium |
| calibration pcie share default | c3e3cc03c (11-21) | calibration: the PCIe share's default is the engine's own (PcieAuto / STRATA_PCIE_BALANCE); a fixed share must | reliability: a wrong default would be written as a fixed share; small |
| co-prefill | 22d59d0fe (11-21), 13866bd4e (11-21), 2f0a4fa9e (11-21) | co-prefill (opt-in STRATA_COPREFILL=1, --batch without --batch-mtp): short waiting prompts read into their slo | speed: one run only (3 prompts, 217 tokens in 2.84 s); medium |
| demand-first file reads | 3fd9890cb (10-19), b3f6d2fad (10-19) | file tier: STRATA_IO_DEMAND_FIRST (demand reads before read-ahead), STRATA_FILL_POOL (persistent fill helpers) | speed; not measured in commit; small |
| direct read merge gap | aef850fa9 (10-19) | read_direct (Linux): STRATA_DIRECT_MERGE_GAP_KIB merge gap; direct reads requested vs read counter | speed; not measured in commit; small |
| disk prompt cache | 9c2b3d218 (10-10), e4c3cfdc8 (10-11), 13a1a7b96 (10-19), 8d4e280f3 (10-19), 2a4513f01 (10-20), f41cc6cb8 (10-21), a9f81cf4d (10-22), 602b130d2 (11-08) | Prefill port 1: solid's disk prompt cache on top of Strata's save/restore - saved after a long read, restored  | speed; Qwen 10 Oct: 23.7 s -> 1.75 s after a restart (commit msg); size medium |
| drafter expert slots | 8423fd685 (10-31), f61106f18 (10-31), cb59a8130 (10-31), 8df38c1d6 (10-31) | mtp: STRATA_MTP_SLOTS=<n> (opt-in): n drafter experts on the GPU, a rank 0-1 miss loads its expert, other miss | speed; Qwen 31 Oct: drafter slots 256 + exact RAM misses kept as opt-in, not the Qwen default (project note); medium; UNSURE on gain |
| drafter zero-copy misses | 5e13e762c (10-31) | mtp: STRATA_MTP_ZC=1 (opt-in, with STRATA_MTP_SLOTS): a drafter miss is computed exactly from pinned RAM (zero | speed; Qwen 31 Oct opt-in with slots (project note); medium; UNSURE on gain |
| elastic k/v (kv-grow) | 549052fbb (10-11) | --kv-grow is ON by default (the elastic K/V; a rig that cannot use it falls back silently unless --kv-grow was | usability/memory; 131k context measured on main (Oct 11); medium |
| gated shared-expert combine | 0ae3618a5 (11-22) | CUDA: the gated shared-expert combine rounds its product on its own | quality (1 ulp per output); small |
| gpu look-ahead default | 2865379e8 (10-11), de9284327 (10-20) | Look-ahead ring: the look-ahead as a GPU graph node (STRATA_RING_GPU, default on with the ring): layers +1 and | speed; retest after optimisation; small |
| inkling dspark drafter and draft policy | 4e104035d (11-22) | inkling2: DSpark drafter (mtp.safetensors), taps, conv rollback, speculative greedy serving with Qwen's DraftP | speed; no number in the commit (subject says measured); size medium |
| k/v streaming draft window | 90c352284 (11-15) | hotrod-edge0: with K/V streaming on, the draft head's window is the resident cells; soft same-group stand-in p | speed: Edge0 on RTX 3060: 13.2-13.5 -> 15.39 tok/s with the window at resident cells; small-medium |
| kept-rows swap counting | 8a58556ed (10-10) | SPEC 20: MTP, swap budget, pcie-frac, thinking-on read, small cache measured; swap grace (T6) and kept-rows co | speed; not measured in commit; small |
| layer served stats | e3cf91d7f (11-24), 6ba8fc118 (11-28) | STRATA_LAYER_STATS=1 (opt-in diagnostic): per depth band, how the routed picks were served (VRAM hit / PCIe /  | usability; small |
| layer thresholds | 0170a408c (11-23) | System-driven weight rule is the default (skips STRATA_LAYER_SHARE of the missed tail picks, default 0.5, spre | quality; medium |
| layer-major expert map | 553e755c0 (10-19) | prefill: layer-major expert map borrowed from the prompt loan (STRATA_PREFILL_LM_MAP_MIB, default 700) | speed; not measured in commit; small |
| learner exact-pick weight | f619a814f (11-07) | Defaults: STRATA_MASK=learn (when route-resident stand-ins are configured; =0 off) and STRATA_LA_EXACT_W=4; re | quality or speed; unmeasured (Qwen 30 Oct: 33.6/31.4 vs off 31.2/35.9, a draw, per f63dbe924); small; retest after optimisation |
| learner save cadence | f3062fd40 (11-06) | generate: the look-ahead learners' save + stats line at most every 2 minutes, not after every request (6 Nov o | speed; Qwen 6 Nov overhead audit: device sync, reads and multi-MB file per request (commit msg; no number); small |
| learner state writes | 9a5a15ce4 (11-24) | F-05: learner state files are written whole or not at all, and a short file is rejected as a whole | reliability; small |
| look-ahead edge skip | 824bfd49d (10-24) | stand-in tuning kept per model fingerprint (standin-tune-<fp>.txt); look-ahead edge skip off by default | speed; small |
| look-ahead promotion into ram tier | eba710222 (10-20), bab606575 (10-20) | engine: RAM tier on by default in files mode; the look-ahead promotes its predictions into the tier | speed; main default since 10-20 (Qwen); medium |
| look-ahead ring | f4f231d60 (10-11) | Look-ahead ring: rank 0-1 never gets a stand-in (floor 2-9); an expert whose predicted copy is late is read in | quality; not measured here; small |
| mask test persisted state | 640c7c585 (11-07) | mask learn: table version 4 keeps the mask test's progress (step, direction state, unconfirmed win) | reliability (a restart loses the test's progress); small |
| need-only read-ahead | 5cd390e69 (10-24) | STRATA_LA_TAIL_READ=2: ranks below lo take the predicted stand-in test too (only picks that will be computed e | speed (no number in commit); small |
| online tuner | da38fb80e (11-21) | online tuner: two measures, no weights - a candidate must win on one measure and not lose on the other | speed: not measured; medium |
| pcie early fetch | 87d096f0b (11-23) | PCIe early fetch on by default (CUDA); STRATA_PCIE_STATS diagnostics; opt-in promotion by miss score and a rea | speed; small |
| predictor prefill and cross-request learning | 450bcbab8 (10-24) | predictor replays: weight decay, prefill topic learning, cross-request transfer, leads 3/4/6 + cascade | speed; offline replay on Qwen traces only (no engine tok/s): decode-only 76.5, +prefill 77.7 (d=2, lo3); frozen on later requests 71.3 vs 61 |
| prefill mmq margin and serve stop bound | 32fe2a3df (11-13) | upstream ports 13 Nov (1): the prompt MMQ row table's over-read margin, and the serve stop bound | reliability: upstream: 4 of 16 continuations fell back without it, 0 of 16 with it (upstream numbers); small |
| prefill swap round | d82d53321 (11-21) | swap round: lent experts are never candidates, the balance's keep factors apply to the VRAM round, an opt-in p | speed (unmeasured); medium |
| probabilistic draft acceptance | 529124d3e (10-17) | Probabilistic draft acceptance on by default (STRATA_SPEC_PROB=0 / --no-spec-prob-accept turn it off; --spec-p | speed; greedy 57.6 vs 57.6 tok/s (Qwen, 17 Oct, byte-identical); sampled gain not in commit; medium |
| prompt tail refill | fd41f7174 (10-20) | engine: prompt-informed decode start; session saves get RAM from the tier; learned VRAM reserve; ring non-bloc | speed; 8.5k answer 53.2 -> 55.5 tok/s, 45k 41.5 -> 40.8 (noise), 20 Oct, Qwen; small |
| quality audit | e4c267e46 (11-23) | Per-request tail rule keys and tools/quality_audit.py: a cheap per-model quality table | quality; small |
| ram floor guard | 4dd73df79 (10-20) | RAM guard: the margin is a start's recurring (second-largest) drop and corrects itself both ways | reliability; 8.5 GiB stayed parked over 210 questions before the fix (Qwen, 20 Oct); small |
| ram floor route rule | 59a5f750a (10-20), d923be38b (10-20) | route: STRATA_ROUTE_RAM_FLOOR (opt-in) - a rank 0-1 pick missing from VRAM stays exact only when its expert is | quality; not measured for speed; small |
| residency map monitor | 835fc5faf (10-11) | Monitor: experts-in-VRAM residency map (engine snapshot file, /metrics residency, canvas card) | usability; not measured; medium |
| resident experts budget | eee678bcb (10-10) | T17: --resident-experts (budget from MemAvailable at start) on IQ3_S is slower and leaves the machine nearly o | reliability; retest after optimisation (main 987548ce2, 1a55fc378, f04ab568f changed the RAM margin and the Windows path); size medium |
| risk concentration counter | 021c2aca6 (11-09) | substitute-fit: swap risk concentration counter (STRATA_MASK=learn), request-end line | usability: request-end diagnostic; small |
| router gemv and top-10 fusion | 58c8be77c (10-19) | router: STRATA_ROUTER_FUSED=1 fuses the 512 x 10 router GEMV and top-10 into one launch | speed; unmeasured; small |
| stand-in mask | 60705912b (10-10) | T19: stand-in mask shows no gain in an interleaved A/B (control spread 6.6 tok/s); stays off | speed; retest after optimisation (main 83457d7b3, 987f8bae6, 8d788837a); size medium |
| storage profile | 44220ff73 (11-21) | storage profile: the file tier says where every expert lives and whether any read from the files can ever be n | usability: diagnostic for the scheduler; small |
| substitute fit learner | c969216c0 (11-09), 23df84228 (11-09), d67a0a6d4 (11-09) | subfit_fit --dump N: the first N records as stored (tag, layer, e, s, rank, w, norms of x, y_s, y_e), no pack  | usability (dumps the first N stored records for checking); size small |
| substitute fit shadow samples | 870e32b4b (11-09), 9514498fe (11-09), 7af6bdb47 (11-09) | substitute-fit stage 2: shadow samples and the fallback ladder | quality; large |
| substitution | 7a57808b8 (10-10) | SPEC 20 9h: substitution with MTP+lookahead+per-layer+pcie 1.0 (no gain); pending 18 | speed; SPEC 20 9h no gain (10 Oct); medium |
| tail read adapt | 93a0cf911 (11-08) | read-ahead dispatch: host time measured and printed; STRATA_TAIL_ADAPT (opt-in, default off) restricts the tai | speed: unmeasured (commit says so); small |
| web speed readouts | a3333b86e (10-17) | web: the Experts-in-VRAM map as square cells (one 32x16 block per layer, tiled 8 across); the answer's footer  | usability; size small |
