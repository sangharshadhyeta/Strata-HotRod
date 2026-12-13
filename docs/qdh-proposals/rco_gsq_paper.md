# RCO / GSQ source check for the QDH selection proposal

Research only, 14 Dec 2026. Quotes are from the fetched sources; "(inferred)" marks my reasoning.

## 1. The cited id is GSQ, not RCO-GSQ

- **arXiv 2604.18556**: "GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling". Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtic, Maximilian Kleinegger, Dan Alistarh. Submitted 20 Apr 2026 (v1). The abstract page shows a v3 revised 10 Nov 2026, which I did not reconcile.
- The paper does not define RCO. It cites RCO once: "Using RCO [34] to search per-layer bit assignments on Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct."
- **RCO** is a separate paper: Michael Helcig and Dan Alistarh, "Model Compression with Exact Budget Constraints via Riemannian Manifolds", arXiv 2605.00649 (1 May 2026; v3 27 Sep 2026). The abstract says the problem is assigning one of K options to each of N groups under a total cost budget, with applications to mixed-precision quantization, non-uniform pruning, and expert selection.
- The engine comment's "RCO-GSQ, arXiv 2604.18556" is therefore a mis-citation (inferred). The bit-allocation idea it borrows belongs to RCO, not to the GSQ paper.

## 2. What the sources define

**GSQ (2604.18556)**
- Objective: find quantized weights minimising the squared Frobenius gap between layer or block output under quantized and original weights.
- Constraint: each weight equals a shared scale times a grid value. For b > 2, each coordinate picks one of five shifts (-2 to +2) from its initial grid index, clipped.
- Algorithm 1: independent Gumbel noise per candidate, softmax of (logit x kappa + noise)/tau, return the probability-weighted sum of candidate values.
- Algorithm 2 (ternary): sample soft mask and sign per coordinate, form scale x mask x sign, take the reconstruction-loss gradient, and after training threshold the logits at zero.
- Symmetric, group size 128. The paper does not describe a subset or expert selection; its MoE use is quantising Kimi-K2.5's non-shared expert weights.

**RCO (2605.00649)**
- Objective: the model loss, which "depends on all the assignments jointly and does not decompose across groups" (abstract). Combinatorial solvers therefore optimise proxy objectives.
- Constraint: a total cost budget. Under softmax relaxation it defines a smooth Riemannian manifold in logit space. RCO enforces the expected budget exactly at every iterate. Discrete feasibility uses budget-constrained dynamic programming.
- How GSQ uses it (2604.18556, Sec. 3.5 as reported by the fetch): a categorical over five bit-widths per layer; each Gumbel sample is projected by a multiple-choice knapsack; KL to the unquantised model on calibration text is backpropagated. 600 steps, 4 samples, one seed. (I did not read Sec. 3.5 in full; this comes from a secondhand summary of the HTML text.)

## 3. Measured numbers

**GSQ paper (Llama-3.1 zero-shot average accuracy, 8B / 70B):**
- FP16: 73.71 / 78.99.
- QTIP 2.00 bpp: 69.88 / 77.25. GSQ 2.13 bpp: 68.55 / 75.57. EfficientQAT 2.25 bpp: 63.79 / 71.43.
- GSQ 3.13 bpp: 72.32 / 77.99, against QTIP 3.00: 72.81 / 78.17.
- Speed on 70B with L40s: BF16 60.3 TPS; 2-bit 374.0 TPS (6.20x).

**Kimi-K2.5 (base 4.5 bpp vs GSQ 2.13 bpp):** GPQA Diamond 89.29 to 76.57. LiveCodeBench 61.37 to 69.37. AIME25 95.33 to 93.00. The paper attributes the GPQA drop to math/code-skewed OpenThoughts calibration data.

**Qwen3-8B GGUF Q2_K:** average 50.03 (Unsloth) to 56.28 (GSQ).

**RCO:** I could not read the numbers. The abstract says only that it "matches or exceeds state-of-the-art" on synthetic and LLM tasks.

## 4. Mapping to our selection step

**Proposal Sec. 2 (per-layer knapsack, greedy warm start).**
- Confirmed: a per-layer budget with an exact knapsack is the structure RCO's own paper uses for expert selection (its MCKP projection in the GSQ paper).
- Contradicted, in part: RCO's point is that the model loss does not decompose across groups and that proxy objectives are the weakness. The proposal's D_l is a per-layer additive proxy, and it says greedy may be suboptimal when substitutes interact. The RCO argument supports that caveat and says the greedy warm start is not enough.
- Not addressed: the paper's RCO has one scalar budget. The proposal's coupled VRAM and SSD constraints are an extension (inferred).

**Proposal Sec. 3 (Gumbel gates per candidate).**
- Confirmed: Gumbel-softmax relaxation with a temperature anneal is GSQ's Algorithm 1.
- Contradicted, in order: in the paper GSQ quantises the weights and RCO then picks widths. The proposal has GSQ's gates feed RCO's knapsack. That ordering is the proposal's, not the paper's (inferred).
- The subset gate with top-K cap is not in either source.

**Harm-ranked mask (MLRN, STRATA_MASK=learn).** RCO argues for a budget held exactly, rather than a fixed share p. That supports the proposal's replacing the share with a knapsack. The MLRN per-expert KL harm is the kind of marginal estimate RCO needs (inferred).

**Per-layer budgets.** Engine comment: tail-skip multiplier tau_l = tau x m_l with m_l proportional to 1/sensitivity_l. The paper gives no 1/sensitivity rule. RCO allocates by optimising the loss under the exact budget. The comment's "RCO-GSQ" label does not describe the code.

**Reference choice.** Both sources measure against the unquantised model's output on calibration data. This matches the proposal's 35B reference. The Kimi GPQA drop is a warning that calibration skew matters, which supports using the user's own traffic.

## 5. Not confirmed

- RCO's experimental numbers and expert-selection results (only the abstract was read).
- The v3 revision dates of both papers.
- The paper's appendices D, J and K (text truncated).
