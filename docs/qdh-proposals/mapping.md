# QDH: mapping Qwen4-35B spaces to QFN experts

Status: design proposal, read-only. No code, builds, engine runs or downloads.

Sources: the QDH README is `/home/Projects/hotrod/Strata-living/README.md` (branch `living-model-q4`), read at Part II §3-5 and Part III §8-9; the brief's facts; `docs/DESIGN-living-model.md` and `SPEC.md` (HC = 4 streams, no layer norm, IMRoPE n_rot 64, base 1e7).

Direction conflict: the README makes QFN the host and the 35B a donor whose experts are adapted toward QFN's functional capability (§3.3, §5). The brief makes the 35B the host and QFN the donor. The maps below serve the brief. Under the README's direction, the same maps would be fitted the other way (35B -> QFN); M_out is approximately the pseudo-inverse of M_in only when the fit is near-orthogonal, so fit both directions and measure. Confirm which direction is intended.

README constraints this proposal meets: §8 (similarity is evidence, not proof; use held-out data and output comparisons, not weight distance); §9 (avoid naive averaging of unaligned weights; alignment by representations, which is (a)); §3.2 (verify layer correspondence, which the CKA step does). Neuron/channel permutation alignment (§9) does not transfer across widths (2048 vs 2560, 640-wide expert FFN), so it is not an option here; it applies only within QFN-to-QFN comparisons.

## Setup and the interface to fix first

- Host: d=2048, 40 layers, 256 experts top-8. QFN: d=2560, 48 layers, 512 experts top-10, expert FFN 640.
- Interface: the vector each model feeds its MoE after HC pre-mix, before the MoE RMSNorm (h for host, q for QFN). Map h -> q, run the QFN expert, map back, scale by a gate.
- Keep QFN's RMSNorm gain inside the expert; fit maps on per-dim standardised vectors, then re-apply the scale.
- Pair layers by CKA on the recordings (40 -> 48, roughly j ~ 1.2 l), not by index.

## Options

**(a) Per-layer-pair linear maps, input and output.** Learned: M_in (2048->2560) and M_out (2560->2048) per layer pair, shared by all QFN experts in that layer. Ridge closed form, or orthogonal/semi-orthogonal Procrustes (SVD of the cross-covariance) after standardisation; Procrustes keeps norms and fits well when the models are near-isometric in the top directions. Data: the recordings, teacher-forced on identical token sequences; pairs (h_t, q_t) at every token. No backprop. Cost: one M_in per token per layer (shared across picks) plus M_out: about 2 x 5.2M MACs, which is about 2.1x one QFN expert (3 x 2560 x 640 = 4.9M MACs). Bytes: full fp16 maps are ~10.5 MB each, more than a Q4 QFN expert (~2.8 MB), so they need Q8 or low rank, and the side file grows with layers. Risks: massive-activation dimensions dominate MSE (whiten); context-dependent QFN attention caps fidelity; HC collapse discards streams 2-4.

**(b) Low-rank maps.** Same learning as (a), then truncated SVD or a factored fit (A: 2048->r, B: r->2560), chosen by held-out error. At r=256 the two maps total ~2.4M MACs (~0.5 of an expert) and ~4.7 MB fp16 per layer pair. Risk: the tail of the spectrum is where rare-token information lives; the loss must be measured on rare-token positions, not averaged.

**(c) Shared anchor space (relative representations, Moschella et al., ICLR 2023).** Represent each state by cosine similarities to a shared anchor set. Invariant to isometry and rescaling, but QFN experts need real coordinates, so a fitted decoder returns. Use as a diagnostic, not the transport.

**(d) Block stitching: map to QFN layer j, run a short QFN block (attention + MoE, 1-2 layers), map back.** Learned: the input map as in (a), plus the output map; the block's own weights are unchanged. Why it may be needed: QFN experts were trained on QFN's attention-mixed state, which the host residual lacks, so (a) reaches only the linearly predictable part of q. Stitch where CKA is high. Cost: QFN K/V for every context token at the stitched layers, i.e. a QFN forward over the prefix, growing with context; limit to 1-2 layers and gate per token. Risk: IMRoPE positions must match QFN exactly.

**(e) Expert-output-only mapping with a learned gate.** Input map as in (a); the expert output is mapped to host space and scaled by g. Learned: M_out, and g per expert per layer, which is a scalar least-squares fit g = <y_map, y_tgt> / <y_map, y_map>. Cheapest. It is (a) with the gate explicit and inherits its risks, plus router-weight scale mismatch.

## Choice of target (matters for every option)

Fit on (i) QFN's own expert output on the same input (local fidelity); accept on (ii) the 35B's logit change relative to QFN's full run. Fitting on (ii) needs backprop through the 35B, which is excluded.

## Fidelity risks

- RMSNorm gain mismatch (normalise, re-apply QFN gain); massive-activation dimensions (whiten).
- HC collapse ignores streams 2-4; a per-stream variant (8192 -> 10240) if (a) fails.
- Depth mismatch 40 vs 48: some layers have no good pair.
- Context-dependent QFN attention: the main ceiling for (a), (b), (e).

## Recommendation

**Primary: (a) + (e).** Per-layer-pair shared maps fit in closed form on the recordings (ridge, whitened, low-rank at r chosen by held-out error), plus a per-expert scalar gate. Cheap, no backprop, bytes and FLOPs small. Only layer pairs whose CKA is high are enabled.

**Fallback: (d) for the layer pairs where (a) misses the target.** Limit to 1 QFN layer, gate it per token, and accept the prefix K/V cost on those layers only.

Reject (c) as the transport; keep it as a diagnostic.

## Offline measurement before any engine work

1. Record both models teacher-forced on the same tokens (the correspondence agent's set), split by time. Store per token h, q, and each QFN expert's input and output on its routed positions.
2. Fit M_in per pair; report held-out R^2 and normalised MSE of q from h, per dimension and on rare-token positions.
3. Decompose expert error: (A) oracle q -> expert -> M_out versus (B) h -> M_in -> expert -> M_out. The A-to-B gap is the input-map cost; A's error is the output-map cost.
4. Baselines: mean output, and the host's own expert under the same routing.
5. Only then: next-token KL of the 35B with the gated contribution against QFN-full and host-only, on a fixed panel.

**First experiment:** layer pairs chosen by CKA at 4 depths (about 1/4, 1/2, 3/4, end). Ridge M_in and M_out at ranks 128/256/full. Pass criteria are set in advance: held-out R^2 of q from h, the A/B gap, and the panel KL. If R^2 is low at the depths tested, run (d) with one QFN layer on those pairs offline before deciding.

## Literature, with uncertainty flagged

- CKA (Kornblith et al. 2019) and SVCCA (Raghu et al. 2017): pairing only.
- Lenc & Vedaldi (2015) and Bansal et al. (NeurIPS 2021): linear stitches work best where layers are similar. Exact table values not checked.
- Relative representations (Moschella et al., ICLR 2023): as described in (c).
- Linear mode connectivity and Git Re-Basin: need a shared init or permutation alignment; not applicable here.
- Sparse upcycling (Komatsuzaki et al. 2022) and Branch-Train-MiX (Sukhbaatar et al. 2024): merge experts within one model family and train the router; no cross-size map. Prior art for the router only.
- FuseLLM (Wan et al. 2024): token-level alignment across LLMs; fallback idea for the output side, details unverified.
- LoRA-adapter mapping across models: no specific matching paper known; unverified.
