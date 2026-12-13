# QDH Phase 2 — the 35B host with QFN experts on demand

*Plan, 14 Dec 2026. Revises Phase 2 of the README (QDH v0.5 → v0.6). Built from the correspondence study (and the five proposals in [qdh-proposals/](qdh-proposals/))
([SPEC-qdh-phase2.md](SPEC-qdh-phase2.md)) and five proposals (mapping, trigger, engine, evaluation, selection).
Nothing here runs on 8095 without the owner's go.*

## 1. The decisions (owner, 14 Dec)

- **Host: Qwen4-35B-A3B**, fully loaded, does the work at its own speed (110-140 tok/s on the RTX 3060).
- **Donor: Qwen3.8-Flash-Next (QFN).** Some of the host's routed picks are served by QFN experts, read on demand from QFN's
  pack. QFN is never fully loaded.
- **Neither model's weights are modified.** Everything learned (the maps between the two models, the mask, the escalation set)
  is a small side file beside the models, versioned and switchable off with one flag.
- **The goal:** the 35B's speed almost always, QFN's quality where it changes the answer.
- **The mask decides which experts are not needed**, over the combined pool (the host's experts and the mapped QFN experts),
  chosen by RCO-style selection and learned by GSQ-style soft gates, from the owner's own traffic only.
- Quality is read by hand; any wrong exact answer disqualifies a setting; degeneration and degradation are reported apart.

## 2. What we already know (measured)

| Fact | Value | Source |
| --- | --- | --- |
| Same tokenizer | ids 0..248319 in both | checked 13 Dec |
| Host shape | 2048 wide, 40 layers, 256 experts, top-8, 4 residual streams | qwen4exp |
| Donor shape | 2560 wide, 48 layers, 512 experts, top-10, expert FFN 640 | Qwen3.8 |
| One QFN expert | ~3.1 MB (77 GB for all) | the packs |
| One QFN expert read from the NVMe | ~1.1 ms (~925 reads/s ceiling) | engine proposal |
| Speed budget at 110 tok/s, 10% loss | ~0.9 ms per token | trigger proposal |
| Map cost, rank 256, both directions | ~0.5 of one QFN expert's compute, ~190 MB for 40 layer pairs | mapping proposal |

## 3. The design

1. **Layer correspondence and maps.** Each host layer that may call QFN experts is paired with the QFN layer whose MoE input
   it best predicts. A shared map per pair carries the host's MoE input into QFN's space and the QFN expert's output back,
   fitted in closed form (ridge, low rank) from recordings of both models on the same text; one gain per QFN expert. No
   training through either model. Used only on pairs that pass the alignment bar.
   *Fallback:* where a lone QFN expert misses its target (it expects context QFN's own attention mixed in), run one or two
   QFN layers with attention over that stretch, only for selected tokens.
2. **Selection: the mask over the combined pool (RCO + GSQ).** Per host layer the candidates are its 256 experts plus the
   mapped QFN experts of the paired layer, each with a cost (VRAM slot, RAM, SSD bytes per use, map compute). RCO-style
   selection keeps the experts that matter for the owner's traffic within the budget, minimising divergence from the
   reference, and masks the rest; GSQ-style (Gumbel-Softmax) soft gates are fitted layer by layer on recorded
   (input, router scores, output) and hardened into the mask. The engine's per-layer stand-in budgets (already a
   "pseudo-RCO") become the constraint side. Output: the mask in the engine's own format plus an escalation set (the QFN
   experts allowed per layer).
   *Two references, not one:* the mask over the host's own experts is fitted against the host's exact output (no answer may
   get worse than the 35B alone); the escalation set is fitted against QFN's full output on the cases where QFN is right
   and the 35B is not (measured against the 35B alone, a QFN expert could never score as an improvement). Today's engine
   already ranks experts by measured harm (`STRATA_MASK=learn`: KL from flip re-checks per use, mask-learn-<model>.bin);
   RCO adds the joint budget solve, GSQ only if the greedy solve misses its bar.
   *The two papers (read 14 Dec; [qdh-proposals/rco_gsq_paper.md](qdh-proposals/rco_gsq_paper.md)):* **RCO** = Helcig &
   Alistarh, "Model Compression with Exact Budget Constraints via Riemannian Manifolds", arXiv 2605.00649 - minimises the
   model's own loss with the cost budget met exactly; expert selection is one of its uses; it warns that per-group proxy
   objectives fail when groups interact, so the layer-local error must be checked against the whole model's loss before
   it is trusted. **GSQ** = Dadgarnia et al., "GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via
   Gumbel-Softmax Sampling", arXiv 2604.18556 - low-bit weight values (Kimi-K2.5 experts at 2 bits); it fits expert
   precision (fewer bits for rarely used experts, the repack) more than expert choice. The engine comment at
   expert_source.hpp ~777 that calls 2604.18556 "RCO-GSQ" mislabels it.
3. **When QFN is used (the trigger).** First trigger: per pick, from the engine's existing risk score (router weight ×
   score gap), computed on the GPU inside the decode window; the threshold learned from held-out flips (90% bounds). Later:
   per token (uncertain next token) and per request (requested depth - not yet wired to the engine).
4. **Engine execution.** A second expert source and cache on QFN's pack; the QFN expert's mapped output added as an extra
   weighted row after the host's combine (as the shared expert is), so the fast top-8 combine is untouched; the pick
   predicted a few layers ahead and read ahead - a read that has not landed gets weight 0, a window never waits; no host call
   inside a window; ~70% of the path reuses existing code, ~1,500 new lines.

## 4. Steps, each with a stop/go bar

| # | Step | Needs | Go when |
| --- | --- | --- | --- |
| 1 | **Correspondence:** record both models' MoE inputs on the same ~16K tokens (`STRATA_ROUTER_TRACE` + prefill records, our engine, one run per model), fit the maps (`tools/qdh/align.py`) | 2 engine runs (~4 GB + ~2.6 GB) | held-out R² both ways above the bar on enough layer pairs (proposed 0.5; null < 0.05) |
| 2 | **Offline expert probe** (`tools/qdh/expert_probe.py`): mapped host input → QFN expert(s) → mapped back, vs the host's own MoE output; also with QFN's real input, to measure what the input map loses | step 1 | cosine and relative error clearly better than "no expert" (proposed top-1 cos ≥ 0.8) |
| 3 | **Expert registry** (schema of QDH_COMPONENTS §4.1): both models' experts, roles host/donor, lifecycle states, deltas, stand-in pairs | — | self-tests pass |
| 4 | **Selection on one layer** (RCO + GSQ, offline) from router traces and cold-expert samples (capture E) | capture E run | the mask + escalation set beat the host alone on the layer's reconstruction at equal budget |
| 5 | **Engine milestone:** one layer pair, one fixed QFN expert, fixed map | build | weight 0 = bit-identical to the host alone; matches the offline reference; graphs replay; answers exact |
| 6 | **Trigger** (per pick) on the milestone path | step 5 | escalation share and speed within budget; flips caught |
| 7 | **Evaluation:** a panel where QFN beats the 35B (found by running both, kept on a held-out half); host alone vs QFN alone vs hybrid; drift probe vs the host; canary | steps 5-6 | answers changed wrong→right, none right→wrong; speed within the agreed loss |

Numeric bars marked "proposed" are set with the owner before the first run.

## 5. Branches and state

- `living-model` — this plan, the README, the capture server side.
- `qdh-phase2` (now on today's code) — SPEC-qdh-phase2.md, align.py, expert_probe.py (self-tests pass).
- `capture-e` — cold-expert samples (input, output; stand-in id being added): feeds step 4. Engine test leg pending.
- `capture-d` — router samples (top-32 scores): parked for the trigger and later phases.

## 6. Open decisions

- The numeric bars (alignment R², probe cosine, escalation share, speed loss).
- Idle-time preference ranking by an external reward model, or fully self-supervised learning (regenerations and objective
  outcomes only; the owner's note asks for a mistake signal from the weights, not a harness).
- The direction beyond two sizes (owner's note): any number of active experts per token, ideally chosen by a trained router.
  Phase 2's per-pick escalation is the first case of it.
