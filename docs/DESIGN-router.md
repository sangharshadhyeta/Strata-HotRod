# The router — design as of 14 Dec 2026

*One page to argue over before anything is built. It records the owner's decisions, what was measured, what is reused,
and what is still open. Companion to [PLAN-qdh-phase2.md](PLAN-qdh-phase2.md) (§3c-3e hold the measurements) and
[METHOD-qdh-phase2.md](METHOD-qdh-phase2.md) (the rules every piece of work follows).*

## 1. The target

**The router should not be blind to what the model is doing** - within the current reply first, then across the
conversation. Today each layer's router sees one vector, the current token's state at that layer, and nothing else.

## 2. Decisions (owner)

1. **A new router is trained.** It replaces the model's own router; it is not a patch on it.
2. **It knows the conversation history** - by reading its own past *through the model's own attention*, with **no new
   stored data** (no record of past picks kept beside the cache, no table of ours).
3. **It may point to the donor's experts** as well as the host's. When the host cannot offer a new direction, the
   donor's experts are where it looks.
4. **It is also the one predicting router**: the same module says what to load before it is needed and commits the
   selection ("unified predictive routing" of the README).
5. **No model weights are trained.** The experts, the attention and recurrent layers, the donor: all frozen. Only the
   router learns.
6. **Repurpose what the pipeline already has** - the picking, swapping and promotion machinery, the look-ahead learner
   - rather than build beside it. New code only where something is truly missing.
7. Not a mechanical controller (no state machine, thresholds or hand-set actions) and not a reference table compared
   by likeness.
8. Model agnostic: any two models of the Qwen Next family as host and donor, either role, by file and shape.
9. **A single router across all layers** - one routing intelligence for the whole stack, not a better router in each
   layer. Today every layer routes alone, knowing nothing of what the other layers chose for the same token.

## 3. What exists and what it becomes

| Exists in the engine today | What it does now | In this design |
| --- | --- | --- |
| The model's router (one matrix per layer, no bias) | commits the top-k experts from the current token's state | the starting point: the new router begins as an exact copy of it |
| Look-ahead learner (trained live in the engine, held-out check, saved per model; label = the real router's scores) | predicts, from the current state, the experts later layers will want; drives loading only | **the module that is grown into the router**: same form, same training loop, same file |
| Read-ahead, promotion into VRAM, swaps, the profile | act on the look-ahead's predictions | unchanged: they act on the new router's "load ahead" output |
| Stand-in rule and its guards | serves a pick that is not present by something close | unchanged: the fallback when a committed pick is not there |
| The layer's mixing step (attention with its K/V cache in one layer of four, the recurrent state in the other three) | brings the past into the token's state; the router sees only the sum | the router's view of the past: it reads what the mixing step brought in, as an input of its own |
| The donor row (`STRATA_QDH_ROW`, built 14 Dec) and the maps between two models | adds one mapped donor expert's output to a layer | the way a donor expert, once chosen by the router, enters a layer |
| Sample log, idle-time evaluation | record and evaluate an expert's output on a real input without touching serving | where training examples come from (forward only) |

## 3a. How far today's learner is from this (owner, 14 Dec: "just a very early stage of what we are trying to build")

The look-ahead learner is the scaffold, not the router. What carries over is the plumbing around it: training live in
the engine, the held-out check, the per-model file, and the loading machinery that already acts on its output. The
model itself is small and narrow:

| | Today's look-ahead learner | The router being designed |
| --- | --- | --- |
| What it is | one small linear map per pair of layers | a routing model in its own right |
| What it sees | the current token's state at one layer | that, and the past through the model's mixing step, within the reply and then the conversation |
| How far it looks | 1, 2 or 4 layers ahead, inside one token | along the route through the layers and across the tokens to come |
| Scope | each layer pair by itself | one routing intelligence for the whole stack |
| What it decides | nothing: it only says what to fetch | what to load ahead and which experts are used |
| What it can choose from | the host's experts | the host's and the donor's |
| What it learns | to imitate the model's own router | first that; then to choose better than it |

So the steps of §9 are the first rungs, each a real step toward the right-hand column, and none of them is the
destination. The shape of the routing model itself (how large, one for all layers or one per layer with shared state,
how it reads the past) is not designed yet: §8.

## 4. The design

**Inputs** (per layer, per token):
- the token's state at this layer, as today;
- what this layer's mixing step brought in from the past, kept apart from the rest. Because the router is a plain
  multiplication, the router applied to what attention retrieved *is* its own past scores weighted by what the model
  finds relevant now - nothing has to be stored for that.

**Outputs**:
- *commit*: scores over the host's experts and, when a donor is configured, the donor's; the top-k are used;
- *load ahead*: the experts later layers (and later tokens) will want, handed to the existing loading machinery.

**One router for the stack (decision 9) - what that has to mean in practice.** Each layer has its own experts, so the
scores for layer 12 and for layer 30 are different lists; a single router therefore has two parts:
- *a shared part* that runs at every layer of a token and carries a state from layer to layer: the route taken so far
  for this token. It is what makes the layers' decisions one decision. This state lives only for the token being
  computed; nothing is kept from it afterwards (the past across tokens still comes only through the model's mixing
  step, decision 2);
- *a head per layer* that turns the shared part into scores over that layer's experts (and the donor's). The heads
  begin as the model's own per-layer router matrices.
It can only know the layers already computed: at layer l it has the states and its own choices of layers 0..l, and
what it says about later layers is a prediction - which is exactly the "load ahead" output.
A plain fact to keep in view: the model's own router at layer l is fully determined by that layer's state, so the
route so far adds nothing to *imitating* it. Its value is for the two things imitation does not cover: predicting
the later layers in time to load them, and, later, choosing better than the original.

**Start state**: an exact copy of the model's router, the history input and the donor outputs at zero. On the first
day it decides exactly as the original does; everything it learns is a measurable change from that baseline. Switched
off, the engine runs the model's own router: nothing is lost.

## 4a. What others have done (read on 14 Dec 2026; the reports are in /mnt/nvme/strata-data/qdh/router/papers/)

"(summary)" marks a figure that the reports took from a model-written summary, not from the paper text.

| Work | What it does | What it means for this design |
| --- | --- | --- |
| **Attention-Aware Routing, AAR** (arXiv 2609.20974, "Coupling Routing and Attention in MoEs"). **Closest match found.** HTML v1 read; the PDF could not be read | on a pretrained model the router gets one extra input: the current token's attention weights over the last M positions, averaged over heads (best M = 20). Gate alpha = sigmoid(G_l [h \|\| w~]); logits = beta0 * standard logits + B(alpha * attention term); "standard routing is recovered when alpha = 0". Trained: the router and the small gate only; experts, attention and embeddings frozen; plain next-token loss, backpropagated through the frozen model; 220K Tulu-3 samples, about 4 GPU hours on the 7B. Models: OLMoE (layers 9-15), Qwen1.5-MoE (14-17), a 40-layer 35B-total / 3B-active model at full-attention layers 23, 27, 31. Numbers: GSM8K 51.99 -> 55.36 over routing-only tuning on OLMoE; MATH-500 14.00 -> 16.64 (OLMoE) and 78.47 -> 79.60 (35B, spreads overlap); other tasks within noise, some slightly down. Applied after fine-tuning only (per the report) | same family as this design: a pretrained model, frozen experts, a router that reads its own attention, and a start equal to standard routing (alpha = 0). Different in five ways: (a) the input is where attention LOOKED (its weights over positions), not what it brought in from the past (§4); (b) the modules sit at chosen mid/late layers; (c) training backpropagates through the frozen model for the plain LM loss; (d) no commit and no load-ahead; (e) no donor experts. Lessons in 4b, L14 to L17 |
| Layerwise Recurrent Router, RMoE (arXiv 2408.06793) | a projector per layer to 128 wide, then a GRU shared by the layers of one token; the router scores that state, while the experts still compute on the layer's input. Trained from scratch; about 3.5M extra parameters on a 0.91B model (Table 3) | the shared part, with a state carried from layer to layer, is a published design. Enwik8 BPC 1.116 (RMoE) vs 1.128 (SMoE), Table 1; without passing the state 1.123 and with the state detached 1.133 (Table 4). Cross-layer mutual information is shown only as a heat map (Fig. 3), with no number |
| GMoE (ACL 2026) | a GRU shared across layers; a routing head per layer that passes routing logits on; global experts shared across layers and one local expert per layer. Trained from scratch on The Pile | the same split as §4: one shared part, one head per layer. Ablation (Table 4, Pile PPL base 10.39): without logit propagation +0.95; without the router's hidden state +0.48; without the local expert +1.13. These come from the PDF (group E report); the README-only reading did not have them |
| Omni-Router (arXiv 2507.05724) | one matrix, softmax(X W_shared), for all layers; no state; speech recognition, from scratch | sharing by one matrix. The gains are on speech; no frozen-model result |
| Path-Constrained MoE, PathMoE (arXiv 2603.18297) | router parameters shared within blocks of B consecutive layers; no state; from scratch at 0.9B and 16B | sharing in blocks, between one matrix and one per layer. Consecutive-layer routing correlation 85.6% vs 62% (Table 3); restricting to 100 paths 48.18 vs 48.71 (Table 8); larger scale untested |
| Tying the Loop (arXiv 2606.16825) | routers are NOT shared; expert weights are shared across groups of g layers; from scratch | not the sharing in §4. Its intro says tying the router across consecutive layers "barely affects loss". Cross-loop top-1 agreement: 0.785 with all tied, 0.155 with attention tied, 0.087 with experts tied (Table 2) |
| Beyond the Previous Layer (arXiv 2609.17940) | measurement only: no router trained. Probes on frozen OLMoE-1B-7B and JetMoE-8B predict a layer's native logits from earlier layers' picks (not from their hidden states) | at OLMoE L12, R^2 goes from 0.59879 (k=1) to 0.66544 (k=11) (Table 2); the MLP probe goes from 0.21111 (recent only) to 0.38249 with history (Table 3). A learned policy on it gave no reliable NLL gain (Sec 4). Supports keeping the route so far for prediction (§4) |
| HeRo (arXiv 2609.08189) | not an MoE: a layer-skipping router with a history over depth, on a frozen Llama-3.1-8B; routers and adapters trained on Tulu-3 SFT | removing the history head degrades results (Table 3); 100.24% retention at 26.87% of parameters skipped (Table 1). A sign that depth history helps on a frozen model, in another task |
| Pre-gated MoE (KAIST/MSR; no arXiv id in the reports) | the pre-gate of block N picks the experts of block N+1, so they can load while block N runs; the first MoE block keeps its own gate. The pre-gate is trained during fine-tuning, not on a frozen model (Sec IV-B) | changes what is routed, and the model is trained with it. SQuAD EM pairs differ by 0.5 to 0.8 points (Table II); accuracy falls as the pre-gate looks further ahead (Fig. 13) |
| CommitMoE (AAAI 2026) | search summary only: a commit router on the same state predicts the next layer's routing, and execution commits with no fallback | NOT READ: no open copy was found. Its training and frozen status are unverified. The claimed 1.3x to 9.4x speed-up and "maintaining model quality" are unchecked summary text |
| SpecPrefetch (arXiv 2607.24787) | a low-rank adapter per adjacent layer pair, z = B A x, nominates the next layer's experts; the frozen model's router still decides. Trained offline by KL to the frozen router (Sec 3.2, 3.4) | the form of LAL1. Prediction errors "affect inference efficiency rather than model outputs". ExpertRecall@4 48.83 vs ProMoE 48.45 (GSM8K, Table 1). Code not yet released |
| APEX (arXiv 2608.11688) | a predictor before the attention block, for the same layer; linear plus softmax per layer, mirroring the router; the LLM is frozen; KL to the router (Eq. 10); offline, 10 min to 1 h (summary) | prefetch mode keeps the router. Its stall-free mode commits "high-scoring prefetched substitutes" with no fallback: -0.5 to -0.8 points on Granite-1B, Granite-3B and DeepSeek-16B, and -4.2 on Phi-7B at top-2 (PPL 6.27 to 7.47; Table IV, summary). Simulation only |
| AdapMoE (arXiv 2408.10284) | the next layer's own gate applied to this layer's activations, 2 to 3 layers ahead; the first layer uses a small predictive gate on the previous token's last-layer activation; no fine-tuning | adaptive gating commits a variable number of experts (25% fewer activations, abstract). Its intro warns that adaptive gating and Pre-gated MoE "will even cause accuracy degradation if directly deployed without finetuning" |
| Pre-attention expert prediction (arXiv 2511.10676) | predicts a layer's experts from the state after layer norm and before that layer's attention; a 2-layer MLP per layer; labels from the model's own router; 10M MMLU-derived samples; offline | exact match at the first layer: 93.03% (DeepSeek-V2-Lite), 94.69% (Qwen3-30B), 97.62% (Phi-mini-MoE). Quality not measured; misses load on demand. Bears on the split in §4 |
| FATE (arXiv 2502.12224) | the existing next-layer gate applied to the current gate input; no training | quality loss under 1% on the high-end PC; -1.8 MMLU and -1.75 GSM8K on the low-end (Table 3). Shallow layers predict worse |
| SiDA-MoE (arXiv 2310.18859) | offline 2-layer LSTM plus attention over the token sequence predicts all layers' experts; teacher is the trained routers, which stay out of the forward pass. Switch Transformers only | committed. Top-3 hit 91-99%; base-128 SST2 fidelity 93.57 to 87.04 (Sec 4.5). Reads past tokens through its own sequence module (4b, L9) |
| Read-ME (arXiv 2410.19123) | its own router: one transformer block (4 heads, width 512, 18.0M parameters) reads all tokens up to t with causal attention; the same router for every layer; experts pruned from dense Llama-2 | not frozen: router and experts alternate for 8 rounds on 1.04B tokens, with a KL to the dense model's neuron masks. A whole request is pre-routed before inference. Reads the past through its own module (4b, L9) |
| Millie 2 (arXiv 2611.41874) | a lookahead router reads the residual after layer l-1's mixer, through layer l's expert-input mixer. The destination router gets a rank-8 LoRA-style correction, W x + B(A x) (Eq. 3). The three-bit run freezes weights and router and trains only the adapters, to match routing over all 512 experts. Parent: Qwen3.8-Flash-Next | the commit is by the current router, scored over a resident pool: "a resident expert can run even when the early predictor did not nominate it" (Eq. 2). The pool "can omit experts the native router would have chosen", so the model is post-trained under the restriction (Sec 3.1). Cold loads per token per layer 5.10 to 1.45 at 32 residents with the release bias (App E, summary); ternary streamed experts about 0.9 points below unrestricted (Table 3) |
| ReMoE (arXiv 2605.27081) | a new router trained alone on a frozen MoE (DeepSeek-V2-Lite, about 7.9 h on one 80GB GPU, summary). P = softmax(h^T theta). Loss: CE, plus a KL trust term to the original router, plus a locality term; balance loss zero. Backpropagates through the frozen model. 100k OpenHermes samples, 2000 steps (summary) | the closest published case of committing with a new router on a frozen MoE. Expert reuse 27.3% to 34.5%; MMLU essentially unchanged; GSM8K and IFEval drop slightly; a CE-only control worsens reuse (summary) |
| Sticky Routing (arXiv 2607.08780) | gate logits from W_r h_t; a training-only consistency loss between consecutive tokens' gates (eq. 1); no router state; from scratch | switch rate 0.713 to 0.291 at lambda 0.5 (down to 59%); tiny scale, one seed, simulated cache (summary). A training-time lesson about the past, not an input (4b, L9) |
| R3 (arXiv 2510.11370) | RL training that replays the inference-time top-k mask; the router is not learned | two engines' routers differ on about 10% of choices per layer; 94% of tokens differ in at least one layer (Sec 3.2; Qwen3-30B-A3B, 48 layers, K=8 of 128). Bears on any "identical" test (4b, L8) |
| Router-only composition: MergeME (arXiv 2502.00997), CMI (arXiv 2411.02207), BTX (arXiv 2403.07816) | experts from different fine-tunes combined; the router alone trained on the adaptation data (MergeME, CMI), or a linear top-2 router per layer (BTX) | MergeME Table 1 averages: router-only 7.92, random routing 6.92, full fine-tuning 11.72. CMI: a plateau across tasks (Sec 4.2); a gap that grows with representational divergence (CKA) and depth (Sec 4.3); "not effective enough for this to be adopted in practice" (Sec 5). BTX Table 5: freezing experts and dropping the balance loss gives 34.7, the same as BTX (attention still trains) |
| "Bag of Tricks for Sparse MoE" (EMNLP 2025 Findings) | fine-tuning ablation: experts frozen (router trains), or router frozen | OLMoE: both trained 65.16, experts frozen 65.08, router frozen 65.15. DeepSeekMoE: 64.97, 64.29, 64.90 (Tables 4-5). Freezing experts in the second half "consistently results in inferior performance" (Sec 3.3.3); hallucination is worse (Tables 11-12) |
| GHC (arXiv 2611.31350) | four residual streams (n=4), mixed by gates; the router's projection widened from c to 4c inputs. "Forcibly splitting the router into independent sub-routers ... degrades performance" (Sec 4.3, paraphrase) | loss at 430M/50B: pre-norm 2.0713, IHC 2.0351, GHC 2.0161 (Table 1). The 4c router alone "gives no gain" in the MoE ablation (App E, summary). Bears on the four-stream read in §6 |
| AngelSpec (arXiv 2607.25852) | pattern only: drafters read frozen target hidden states and train on the target's own regenerated responses (Sec 3.5) | "high-think and no-think decoding induce different hidden-state and acceptance distributions" (Sec 3.5). A no-think drafter scores 4.79 to 3.29 under high-think evaluation (Table 6). Bears on 4b, L11 |
| MCF-MoE (arXiv 2607.16427) | cross-attention router: the query is a causal summary of the current layer's local context (top-k of r preceding positions); keys and values are the hidden states of the previous k = 3 layers, with layer embeddings | from scratch on small LMs; "transferred" to DeepSeek-MoE with freezing not stated. k = 8 is worse than k = 3. Reads earlier layers, not earlier tokens' picks; the authors say cross-layer alignment is "less reliable in very deep decoder-only models" |
| RoMA (arXiv 2511.07419), with Relative C3PO (arXiv 2504.07964) | router-only training on pretrained OLMoE, DeepSeekMoE and Qwen3-30B-A3B; experts frozen; 0.0095% of parameters. Loss = task CE + lambda * sum W_ij ‖r_i - r_j‖^2, pulling a sample's routing (last token, last five layers) toward that of similar samples the model answered correctly. Averages 67.6 -> 76.2, 66.6 -> 74.7, 74.0 -> 79.5; no inference cost. C3PO does a gradient-free pathway search at test time | the closest published case of training only the router of a frozen MoE toward an outcome, not a copy of the model. It does not commit a load-ahead and has no donor. Lessons 4b, L19 |
| Temporally Extended MoE (arXiv 2604.20156) | per-layer controller on gpt-oss-20b that reads h_t and the previous token's expert set, and decides keep or switch; trained with policy gradients on a self-distillation reward (log p_teacher - log p_student); the selection head is initialised from the router weights. Switch rate above 50% -> below 5%, up to 90% of base accuracy (snippet) | a training signal from the model's own probabilities, and a start from the router's weights. Keep-or-switch is about the previous token, not a donor choice. Lesson 4b, L20. The F search listed it under history across tokens |
| ExpertFlow (arXiv 2410.17954) | a T5-style encoder-decoder reads the prompt tokens before the first MoE layer and predicts all layers' routing in one pass; BCE over L x E; 30,000 triples; base frozen. "Over 90% in most in-domain cases", 5-10% lower cross-domain; accuracy falls with depth and expert count; one predictor per model and task | a frozen-model predictor that reads the prompt. It predicts; it does not commit, and it is a separate module of 7.21 MB |
| How Predictable Is Expert Routing (arXiv 2612.13265) | five signal families: recent routing, a router lens (later routers on an earlier hidden state), hidden states, attention, the next-token distribution. Predictors: ridge, streaming MLP, streaming Transformer over history, searched Transformer; fit on recorded activations of fixed checkpoints. Captured share 0.55 (N = 1), 0.39 (N = 2), 0.26 (N = 4), 0.35 (N = 16). "Neither extra training data nor greater model capacity closes the gap" (Sec 5) | the predicting half of this design, measured on history and attention signals. It does not commit, and it has no router of ours to compare with. Its cost result is the one that matters here: "our most accurate predictor cost more to run than it saved" (Sec 6.2). Lesson 4b, L18 |
| Routing responds to context (arXiv 2409.14107) | analysis of Switch Transformer routers; no new router and no training. SCWS similarity with the encoder rises 0.2773 -> 0.3785 with context | evidence that routing depends on context; nothing to build from |
| Local routing consistency (arXiv 2505.16056) | metrics (SRP, SCH oracle bounds), not a router. SCH oracle 90.55 vs LRU 67.04 | measures how consistent routing is across neighbouring tokens; no router proposed |
| HyperRouter (EMNLP 2023, arXiv 2312.07035) | a fixed hypernetwork maps a trainable per-layer embedding to the router matrix; trained jointly from scratch. enwik8 BPC at k = 1: 1.48 vs 7.20 for SMoE, as recorded in the F report (the SMoE figure looks implausible; not checked against the paper) | from scratch; a per-layer router generator. Not a frozen-model result |
| ERL (Findings EMNLP 2025, 2025.findings-emnlp.1282) (abstract only) | compares the original routing path with random perturbations; the gap is taken as the RL advantage; no reward model. Whether backpropagation runs through the model is not stated | the nearest training-method item for "no backprop through the model", but the abstract is all that was read |
| GLUE (arXiv 2512.22467) (snippet) | SPSA, forward-only, over the mixing coefficients of fixed experts; within 1.4% of full-gradient | forward-only training works on mixing coefficients, not on a router. Snippet only |
| Yuan 2.0-M32 attention router (arXiv 2405.17976) | NOT READ (the HTML returned 404 and the PDF was unreadable). Secondary sources only: attention over experts, not over tokens; test loss 2.109 vs 2.117; from scratch on 2000B tokens | not assessed; nothing in this design depends on it |

Where this design differs from these works, checked against the reports:
(1) It trains only the router, on a frozen model, forward only (§5), and commits its picks. ReMoE does the first and the
third: it trains only the router of a frozen MoE and commits its picks. But it backpropagates through the frozen model and
adds a KL trust term to the original router. The frozen-model predictors (SpecPrefetch, APEX, AdapMoE, Millie 2) leave the
commit to the model's own router, or to a pool that router scores. The group C report found that none of the router-training
methods it read is forward-only.
(2) The past across tokens as a router input, read through the model's own mixing step. Read-ME and SiDA-MoE read past tokens,
but through a sequence module of their own. AdapMoE's first-layer gate reads the previous token's last-layer activation.
Sticky and ReMoE use the past only in a loss term. None of the works reads what the model's own mixing step wrote from the
past. AAR is the nearest: it reads the model's attention weights over the last M positions, which is where attention looked,
not what it brought in (see 4a'). AAR's input is a different quantity, so this difference still stands.
(3) A second model's experts among the choices. MergeME, CMI and BTX already combine experts from different models with
router-only training, so this is not new. What the reports do not show is a router that chooses between a host's experts
and a donor's on a frozen host (our inference).

## 4a'. Closest published match per part of the design

The closest work for each part of §2 and §4, checked against the reports in F and G. "Not found in 6 queries" means the
search for that part ran six queries (F, part 2) and returned no match. Snippet-only and abstract-only items are marked.

| Part of the design | Closest work (with id) | What matches | What does not | Found / partly / not found |
| --- | --- | --- | --- | --- |
| The router reads the past through the model's own mixing step (§4, decision 2) | AAR (arXiv 2609.20974). Next: HCE-MoE 2505.12007 (snippet), MoEZip 2610.30206 (snippet), Graph-of-tokens SMoE 2505.00792 (snippet) | AAR: a pretrained model, the past read through its own attention, the router sits on a frozen model. It is the nearest match to this part. The other three read attention in a snippet only | AAR reads the attention weights (where attention looked over the last M = 20 positions), not what attention wrote. HCE-MoE combines the attention output with the input, which is closer in what it reads, but was seen only in a snippet. The F search for "what attention wrote" was not found exactly | Partly |
| One router for the stack, with a route state carried across layers (§4, decision 9) | RMoE (arXiv 2408.06793) and GMoE (ACL 2026): a GRU shared across layers, with a head per layer. Omni-Router (arXiv 2507.05724): one matrix for all layers, no state | the shared part carrying a state from layer to layer, with a head per layer (GMoE), is the same split as §4 | RMoE and GMoE are trained from scratch; no frozen-model result. Omni-Router has no state. F search (ii) on a pretrained model: not found in 6 queries | Partly (from scratch only) |
| History across tokens, on a pretrained model (§2 decision 2) | AAR (arXiv 2609.20974): a window of the attention weights over the last 20 positions. Also Temporally Extended MoE (arXiv 2604.20156), a controller over tokens on gpt-oss-20b | AAR: pretrained model, frozen experts, the past read over tokens. Temporally Extended MoE reads h_t and the previous token's expert set | AAR reads a window of weights, not the mixing output. Temporally Extended MoE reads the previous token's expert set, not the history of states. The F search (ii) reported "not found in 6 queries", but that search did not list AAR, which fits this part | Partly (AAR, the weights form only) |
| The predicting router that also commits (§2 decision 4) | Millie 2 (arXiv 2611.41874): a lookahead router that reads the residual after layer l-1's mixer; the commit by the current router over a resident pool; a rank-8 correction. SpecPrefetch (arXiv 2607.24787): a low-rank predictor, with the frozen router still deciding. ExpertFlow (arXiv 2410.17954): predicts all layers from the prompt | Millie 2 has a lookahead input and a commit; the low-rank correction matches the form of LAL1 (§4b, L2). SpecPrefetch uses the same rank-correction form | Millie 2's commit is by the current router over a pool, not the commit and load-ahead from one module as in §4. The pool "can omit experts the native router would have chosen", so the model was post-trained under that restriction. SpecPrefetch does not commit. ExpertFlow does not commit | Partly |
| Only the router is trained; the model is frozen (§2 decision 5) | ReMoE (arXiv 2605.27081): a new router alone on a frozen MoE. RoMA (arXiv 2511.07419): router-only on frozen OLMoE, DeepSeekMoE and Qwen3-30B-A3B. MergeME (arXiv 2502.00997), CMI (arXiv 2411.02207), BTX (arXiv 2403.07816): router-only over experts from other fine-tunes | the training scope is the same: a new router, everything else frozen | ReMoE backpropagates through the frozen model and adds a KL trust term to the original router. RoMA's loss pulls routing toward correctly answered similar samples, so its target is the outcome, not a copy. Router-only composition plateaus (§4b, L6) | Found |
| Training without backpropagation through the model (§5) | TempMoE, Temporally Extended MoE (arXiv 2604.20156): policy gradients on a reward from the original model's probabilities. GLUE (arXiv 2512.22467) (snippet): SPSA, forward-only, over mixing coefficients. ERL (Findings EMNLP 2025) (abstract only): backpropagation not stated. C3PO (arXiv 2504.07964): test-time gradient-free pathway search | forward-only signals exist: a reward from the model's own probabilities (TempMoE), and SPSA over fixed experts' mixing coefficients (GLUE) | No published router is trained forward-only on a frozen model with a history input. TempMoE is a keep-or-switch controller; the report does not say whether the model is backpropagated. GLUE is over mixing coefficients, not a router. ERL's full method was not read. C3PO works at test time, not in training | Partly |
| Donor experts chosen at serving time, on a frozen host (§2 decision 3, §4 outputs) | None found. Nearest: MergeME, CMI, BTX (router-only training over experts from other fine-tunes). Also Branch-Train-Stitch (arXiv 2502.00075), Symphony-MoE (arXiv 2509.18542), MoFE (arXiv 2503.06491), Nexus (arXiv 2408.15901), KALAVAI, MoErging survey (arXiv 2408.07057), Mixture of Thoughts (arXiv 2509.21164), SmallTalk LM (arXiv 2410.03529) | experts from different models are combined, and the combination is trained with a router (MergeME, CMI, BTX) | Each one trains a router or stitches layers; none chooses a donor's expert at serving time on a frozen host. CMI shows a plateau and a gap that grows with divergence; MergeME's router-only average is 7.92 against 11.72 for full fine-tuning (§4b, L6). KALAVAI uses 500 routing steps (F report) | Not found in 6 queries |

## 4b. Lessons from prior work

| Lesson | Source | What it changes in this design |
| --- | --- | --- |
| **L1.** A predicted choice committed on a frozen model loses accuracy; committing a prediction without fine-tuning degrades quality. | APEX stall-free, Table IV (summary): -0.5 to -0.8 points on three models, -4.2 on Phi-7B at top-2. AdapMoE intro warning. Millie 2 Sec 3.1: the pool "can omit experts the native router would have chosen" | (inference) The commit stays with the layer's own router, scored from its own state; "load ahead" stays a nomination. A module that commits starts as an exact copy (§9 step 3). Touches owner decision 4 |
| **L2.** On a frozen model, the predictor that works is the model's router plus a low-rank correction, W x + B(A x), distilled from the router. | SpecPrefetch Sec 3.2, 3.4 (z = B A x, KL to the frozen router). Millie 2 Eq. 3 (rank 8; matches routing over 512 experts). APEX: a linear head with KL to the router (Eq. 10), the same training with another form | (inference) LAL1 is already this form: slot 0 = the target layer's plain router applied to x; slots 1-3 = rank 4/8/16 corrections, pred = p0 + B(A x), trained live (code: src/kernels/cuda/native_router.cu:2924-2945; inventory in /mnt/nvme/strata-data/qdh/router/inventory_lal1.md). It differs in its loss: centred MSE over the true top-32 plus a hinge, not KL. Grow LAL1 rather than add a module |
| **L3.** The lookahead input that works is the residual after layer l-1's mixer, read through layer l's expert-input mixer. | Millie 2 Sec 3.1 ("lookahead admission") | (inference) The load-ahead input can be the previous layer's post-mixer state read through the next layer's gate, which is ready before layer l runs. The commit still reads layer l's own state; Millie 2's final router re-reads the updated residual at layer l |
| **L4.** Earlier layers' picks add predictive power for a layer's native logits on frozen models, but a learned policy on them gave no NLL gain. | 2609.17940 Table 2 (OLMoE L12, R^2 0.59879 at k=1, 0.66544 at k=11) and Sec 4. Trained from scratch: GMoE Table 4, without the router hidden state +0.48 PPL, without logit propagation +0.95 (Pile base 10.39) | (inference) The route so far serves prediction (load ahead), as §4 says. The R^2 gain is for logits from picks, not from the state. "Imitation value nil" follows from the NLL result, not from the R^2 data |
| **L5.** Router-only training on frozen experts is close to full training on OLMoE, but not on DeepSeekMoE; hallucination is worse with experts frozen. | "Bag of Tricks for Sparse MoE", Table 4: OLMoE 65.16 both trained vs 65.08 experts frozen; Table 5: DeepSeekMoE 64.97 vs 64.29; Sec 3.3.3; Tables 11-12 | (inference) Decision 5 (no weights trained) gives up the experts' own adaptation. The cost is model-dependent, so it has to be measured on the host and the donor, not assumed |
| **L6.** Composing experts from different models with a router alone plateaus, and gets worse as the models diverge. | MergeME Table 1 averages: router-only 7.92, random 6.92, full 11.72. CMI Sec 4.2 (plateau), Sec 4.3 (divergence, depth distance), Sec 5 ("not effective enough") | (inference) A donor expert needs a divergence check before a router is asked to use it. A host-only result says little about donors |
| **L7.** A KL trust term to the original router let ReMoE change its picks on a frozen MoE with MMLU essentially unchanged; a CE-only control worsens reuse (summary). | ReMoE 2605.27081 Sec 4, eq. 3; results from the summary: GSM8K and IFEval drop slightly | (inference) The start-copy rule (§4) plays the role of the trust term. Keep a KL to the start copy in any trained version |
| **L8.** Two engines' routers differ on about 10% of choices per layer, and 94% of tokens differ in at least one layer. | R3 2510.11370 Sec 3.2 (Qwen3-30B-A3B, 48 layers, K=8 of 128) | (inference) The "identical to the original" test in §9 step 3 must compare raw scores, with a stated tolerance. Matching picks can hide drift |
| **L9.** None of the works reads what the model's own mixing step wrote from the past; AAR (L14) reads attention weights instead. Read-ME and SiDA-MoE use a sequence module they train; Sticky and ReMoE use the past only in a loss. | Read-ME Sec 2.3 (causal attention over tokens up to t); SiDA-MoE (2-layer LSTM plus attention, offline); Sticky Sec 2.1 eq. 1 ("most efficiently instilled at training time", summary); ReMoE eq. 2 | (inference) The mixing-step read of the past is not shown by any of these. It stays a measured question (§8.1, §8.3) |
| **L10.** A committed predictor's misses cost a load: first-layer exact match was 93.03% to 97.62%; a cold expert read delays decoding when still pending at the end of the window. | Pre-attention 2511.10676 Sec 4.2 (exact match); about 7% mispredicted and an emergency load of 5.6-8.3 ms per expert (summary). Millie 2 Sec 4.7; cold loads per token per layer 5.10 to 1.45 at 32 residents with the release bias (App E, summary) | (inference) The stand-in rule stays the fallback for a miss. Judge load-ahead by cold reads avoided, as well as by accuracy |
| **L11.** High-think and no-think decoding induce different hidden-state distributions; a drafter trained for one scored 4.79 to 3.29 under the other. | AngelSpec Sec 3.5; Table 6 | (inference) Recordings from the prompt path may not match the states at decode time. Check the decode-time distribution before trusting prompt-path recordings (§8.5) |
| **L12.** Widening the router's input to all four streams (4c -> E) gave no gain in GHC's MoE ablation. | GHC 2611.31350 App E (summary); Sec 4.3 on splitting the router | (inference) Keep the router's input as the single blend of §6; widen it only after a measured gain |
| **L13.** A router shared across layers costs little loss when trained from scratch; with experts tied, cross-loop top-1 agreement is low (0.087). | Tying the Loop 2606.16825: intro; Table 2 (all-tie 0.785, attention-tie 0.155, expert-tie 0.087) | (inference) This supports one router for the stack (owner decision 9) only as a from-scratch result. No frozen-model number supports it |
| **L14.** AAR's attention-weight window works at about 20 positions: best M = 20, worse at 128 and 512; attention autocorrelation is gone by lag ~20. | AAR 2609.20974, window ablation (G report item 1; F item 7) | (our inference) The attention-weight arm of §9 step 2 starts at M = 20. Our mixing-step input is not a window, so this bears only on that arm. A long window adds noise, so the arm should be kept short unless measured otherwise |
| **L15.** AAR applies its attention term at mid and late layers only. Using all layers costs MMLU -2.1 (biology -4.5, philosophy -3.2). | AAR, all-layer ablation (G report item 1: "mid/late layers only is the working setting") | (our inference) The history input should be tested on a chosen set of layers, and the set measured on the host, not all layers by default. §4 currently says "per layer" |
| **L16.** In AAR, the gate at zero recovers standard routing. | AAR gate definition, alpha = sigmoid(G_l [h \|\| w~]) (G report item 1) | (our inference) This is the same start rule as §4 (an exact copy at the start). The two designs agree on it; it is not a new finding for ours |
| **L17.** AAR's long generations: on wrong GSM8K answers, rambling falls 5.63% -> 4.29%, and P99 length 8513 -> 7242. On wrong-to-correct cases, P99 length falls 7306 -> 1036 ("the model commits to an answer sooner"). | AAR long-generation results (G report item 1) | (our inference) Any history-input test should report output length and rambling, not accuracy alone. §1 is about the conversation, so a length effect would be a result in its own right |
| **L18.** Predicting routing from history has a ceiling: "neither extra training data nor greater model capacity closes the gap" (Sec 5). Captured share 0.55 (N = 1), 0.39 (N = 2), 0.26 (N = 4), 0.35 (N = 16). "Our most accurate predictor cost more to run than it saved" (Sec 6.2). Modelled caching gain over LRU/LFU: 12-14% at 25 GB/s, 2-5% at 200 GB/s. | 2612.13265 Secs 5, 5.1, 6.2 (F report item 4) | (our inference) The load-ahead output (§4) has to be judged by its cost and by the cold reads it avoids, not by prediction accuracy alone. A bigger history model is not the answer by itself |
| **L19.** Routing trained toward an outcome target (pulled toward that of similar samples the model answered correctly, with the task loss kept) raised averages 67.6 -> 76.2, 66.6 -> 74.7 and 74.0 -> 79.5, with no inference cost. The report does not say which average goes with which model, in the order listed. | RoMA 2511.07419 (G report item 3) | (our inference) An outcome target beyond copying the model is a candidate for §8.4. It needs the result of a reply, which the engine has only at the end of the reply, so it belongs to a later step than the first one in §9 |
| **L20.** A per-layer controller was trained with policy gradients and a reward taken from the original model's own probabilities (log p_teacher - log p_student). Its selection head starts from the router's weights. Switch rate above 50% -> below 5%, up to 90% of base accuracy (snippet). | Temporally Extended MoE 2604.20156 (G report item 4). The report does not say whether the frozen model is backpropagated | (our inference) A training signal from the model's own probabilities, with a head that starts from the router, is a candidate for the training of §5 and for the start rule. It chooses keep or switch, not donor experts, so it bears on method and start only |

**Established by a paper:** the Lesson and Source columns, L1 to L20. Figures marked (summary) come from model-written
summaries in the reports and were not checked against the paper text.

**Our inference (no paper states it):** the commit stays with the layer's own router (L1, which touches owner decision 4);
growing LAL1 rather than adding a module (L2); the load-ahead input from the previous layer's post-mixer state (L3); reading
the route so far as prediction only (L4); a divergence check on donor pairs (L6); a raw-score test for "identical" (L8);
decode-time recordings (L11); no widening of the stream input without a measured gain (L12); the shared-router evidence being
from scratch only (L13); the AAR window of 20 as the first value for the attention-weight arm (L14); a layer subset to test
(L15); a length check next to accuracy (L17); judging load-ahead by cost as well as accuracy (L18); an outcome target as a
candidate for §8.4 (L19); a training signal from the model's own probabilities as a candidate (L20).

Dropped, with reasons: Omni-Router and PathMoE throughput and balance numbers (speech, or pre-training only); the Qwen3-Next
blog and Demons in the Detail (no mechanism; abstract only); TT-LoRA MoE (task-level routing, not per token); HeRo beyond its
4a row (not an MoE); FATE's loss figures (training-free; kept in 4a only); CommitMoE figures (paper not read); R3's GRPO results
(reinforcement learning, not inference).

## 5. Training

- Only the router's parameters change. The teacher is the frozen model itself.
- **Training signal (owner, 14 Dec 2026):** taken from the published router-only methods on frozen models, as set out in
  [DESIGN-living-model.md](DESIGN-living-model.md) §3.2. AAR (arXiv 2609.20974) is the primary; RoMA (arXiv 2511.07419),
  Temporally Extended MoE (arXiv 2604.20156) and ReMoE's KL trust term (arXiv 2605.27081) are alternatives under comparison.
  The comparison is pending; the choice is the owner's.
- **First stage: imitation.** The router starts as an exact copy of the model's router and first learns the model's own
  routing - the look-ahead learner's existing target. This needs no decision about what "better" means, and the history
  input earns its place only if it improves prediction on held-out text.
- **Forward only (under review, not decided here).** The engine cannot push an error back through the model, and a model of
  this size cannot be trained on this card. The published signals named above do not fit that: the group C report found
  that every router-training method it read backpropagates (at least into the gate), and Temporally Extended MoE uses policy
  gradients. Whether the engine can run them is open. Learning is layer by layer from what the engine computes anyway, as
  the look-ahead learner and the sample log already do.
- Hard rules, stated in [DESIGN-living-model.md](DESIGN-living-model.md) (§4, §6, §7): every change passes the gate; no reward
  of our own design; no serving overhead.
- The target for *pointing at the donor* and for *using the history to decide differently* is decided after that
  (§8).

## 6. What was measured (details in PLAN §3c-3e)

- The state holds "this thought was already had": one direction per layer separates it from new work on kinds of
  task never fitted on, with no token in common, from about layer 9 up, in both models on disk.
- The experts split on it, and that split is already in the router's matrix. So the router is not blind to *this* -
  it was never asked to act on it.
- Published material on the family agrees: the router scores "from the same token state"; it is trained by the
  language loss and a load-balancing loss; nothing in its training depends on its own past or on repetition.
- In the engine, the router's input is a per-token gated blend of four residual streams read after the mixing step
  wrote into them. The split "what the mixing step brought in / the rest" can be taken exactly with the blend's
  weights held at their real values; the past also influences those weights, which the split does not show.
- A token loop is a different thing from a thought had again: the direction does not fire in it.

## 7. Tried and rejected (not to be proposed again)

A fixed push on the routing along the "already had" direction (no gain, one wrong answer); a likeness-to-the-past
measure (flags honest step-by-step work); route periodicity as a signal; self-prediction with a record of past picks
(adds about one point); counters and summaries of ours as history inputs (0-5 points in earlier work).

## 8. Open

1. Does the mixing-step part of the router's input carry the past in a usable form? (The tap recording under way.)
2. From the weights alone: how strongly is each router wired to what the mixing step writes? (Being measured.)
3. Does the history input improve the prediction of the model's own routing, per layer, on held-out text?
4. The target beyond imitation: which published recipe (comparison pending, owner's choice; §5).
5. The decode path: there the engine folds the mixing step's write into the streams in place, so the split needs a
   kernel change (the prompt path has it).
6. The number of experts per token is fixed at build time in the kernels (8 or 10): a router that wants more or fewer
   needs kernel work.
7. Cost per token of the extra input and the wider output.
8. **The shape of the routing model** (one router for the stack is decided: §2.9, §4). Still open: how much
   capacity (today: one matrix per layer)? Does it only read what the model's mixing step retrieved, or does it also
   decide what to look back at? Where does it run so that its "load ahead" output arrives in time? §4b lists what the published work says that bears on this (L3, L4, L9); it decides none of these questions.

## 9. Order of work (each step gated by a test; nothing changes serving until its step passes)

1. Measure: the tap recording and the wiring from the weights (§8.1-2).
2. Offline: the look-ahead learner's form with the history input added, trained on recordings, held-out check (§8.3).
   The offline comparison also gets an AAR-form arm (attention-weight window, M = 20, as the extra input) beside the
   mixing-step arm, with the same target and held-out split. The attention weights are not recorded by any trace today,
   so this arm needs a recording change, which is to be asked before building.
3. Engine: the learned module allowed to commit, starting as a copy - must be identical to the original on raw
   scores before anything else is tried.
4. The history input live.
5. Donor experts as outputs, once the pipeline stages make a donor expert usable and a target is decided.

## 10. 15 Dec 2026: what the day's tests changed

Records: `Strata-qdh-stage/docs/RESULTS-hybrid-small-tests-15dec.md` (hybrid tests), `docs/STATUS-router.md` (backward path), raw data under
`/mnt/nvme/strata-data/qdh/gate/small/` and `/mnt/nvme/strata-data/qdh/router/{grad1,grad2}/`.

### 10.1 Measured today
- **Imitation cannot teach a router to read the past** (offline, held-out kinds): the mixing-step part as an extra input adds +0.0 to +0.3 points to predicting
  the model's own routing, the route so far under 1 point, 8 more ranks about +1; "already had" vs "new" is carried as well by the mixing part as by the rest of
  the state (97% / 96% in attention layers), not better. The model's routing was trained blind to the past, so imitating it cannot reward reading it. The target must
  be next-token loss (the matched paper's, arXiv 2609.20974) and therefore needs a gradient.
- **Backward path, stage A (last layer, layer 39, expert 162), engine finite difference through STRATA_ROUTER_DELTA, 20 prompts:** at alpha +-0.01 the measured loss
  change is +104.7 / -135.7 against the gradient's predicted +53.7 / -53.8 (sign right, size 2.0-2.5x). Smaller alphas (+-0.003, +-0.001) pending; the f32 check of the
  reconstructed head was killed at its 2 GB cap (exit 137) and has to be re-run with more memory. The torch head differs from the engine's own score by up to 8% on one
  text type (perplexity 37.5 vs 34.7), so the "measured" side must also be taken from the engine's own scorer, not only from the torch head.
- **Hybrid (35B host, QFN donor expert 37 mixed into layer 0 at weight 0.1, input-fitted maps):** the row applies (engine lines), costs about 8% speed (114 vs 124 tok/s),
  does no harm; d089 6/6 right with the row vs 4/7 without (not significant, p about 0.12); 12 hard questions: row on 7 right / 0 wrong, off 6 right (twice), a
  perturbation-only control (donor map row-permuted: same size, no alignment) 6 right; differences are inside the run-to-run spread. Five questions (d081-83, d091,
  d133: big-integer, modular, counting) are unfinished at 12,000 tokens in every arm. NOT shown: that the donor adds knowledge.
- **Engine repeatability:** in the serving regime the engine is not repeatable run to run; in the exact regime (stand-ins, mask, learners, layer-live, tuner off) it
  is bit-repeatable (pipeline lead, 15 Dec). Per-token comparisons must use the exact regime.

### 10.2 What it changes
1. **A gradient gate before any training.** No router is trained on the analytic gradient until it matches an independent forward-only measurement within a bar set
   in advance (proposed: ratio 0.9-1.1 at alphas where the curve is linear, both signs, on at least two layers). A router trained with a wrong gradient is a wrong router.
2. **The forward-only backstop is the independent check and the fallback.** Loss = the engine's own teacher-forced negative log-likelihood (quant_quality scorer),
   not the torch head. Directions: the existing rank-1 side files (RDL1, W' = W + alpha b v^T). Tests: (a) finite difference along the analytic direction vs the
   analytic prediction; (b) finite difference along random rank-1 directions vs the analytic directional derivative; (c) a few SPSA steps on a low-rank correction
   of one layer, held-out NLL going down. If the analytic path stays off, SPSA-style forward-only training of a low-rank correction is the route; it costs one
   engine evaluation (about 45 s per 20 prompts) per probe.
3. **Attention as a router input (the matched paper's form)** is tested offline first: STRATA_ROUTER_TRACE_ATTNW (rt-attn f0a7cbee7) records each attention layer's
   probabilities over the last M positions; the AAR form (g_attn = A^T [w || log(1+|DFT w|)], gate alpha = sigmoid(G [h || w]), original router kept, standard routing
   recovered at alpha = 0) is fitted on recordings against next-token loss once the gradient gate passes, and compared with our mixing-part input.
4. **The donor changes from "which expert, always" to "when, and how well mapped" (10.3).**

### 10.3 Teaching the system when to use the donor and how well it is mapped (forward-only, weights frozen)
- **Label, per token, from the scorer in the exact regime:** b_t = NLL_off(t) - NLL_on(t): positive where mixing the donor in made the model's own next token more
  likely. It needs only two teacher-forced passes of the same text (row off, row on) and is bit-reproducible in the exact regime. The perturbation-only control gives
  the distribution of b_t for a nudge with no donor information: the gate threshold must sit above that noise, per layer.
- **Gate:** a small head g(x_t, m_t) on the host state at the layer (recorded states exist: rtr2 recordings), trained to predict b_t (regression, then thresholded), output
  a weight in [0, w_max]; applies the donor row only where predicted gain exceeds cost (the row costs about 8% when always on, so the saving is the tokens it skips).
- **"How well it is mapped" is a measurable input m_t:** the round-trip error of the input map on this token (map host state to donor space and back, relative error),
  the donor expert's own router score for the mapped input, and whether the donor expert is resident. Where the map is poor the gain label is noise or negative, so the gate
  learns to stay off; where it is good and the donor expert is relevant, the label is positive.
- **Which donor expert:** the same label per candidate expert (NLL gain when that expert alone is mixed in) gives the targets for choosing among donor experts, i.e. the
  donor-router mode; the output-fitted return map (expert_probe return-map, running 15 Dec) decides how good the maps are before any of this is worth training.
- **Held-out evaluation:** text kinds not used for training; report gain on the tokens the gate selects against a random selection of the same size and against the
  always-on row; any exact-answer question that turns wrong disqualifies the setting (panel rule).
- **Later, end to end:** once the gradient gate (10.2.1) passes, the same gate can be trained on the next-token loss through the frozen model instead of the label.

## 11. A living router: where its labels come from without slowing serving (owner, 15 Dec: "values should come out of the system"; "speed is the only reason")

Rule: nothing that checks against "what it should have been" runs per token on the serving path. Speed (answer tok/s) is the objective, intelligence the constraint; a learned piece that costs more speed than it returns parks itself.

**Tier 0 - labels the engine already computes (cost zero).**
- the real router's logits at layer l (the look-ahead learner's label for the prediction made d layers earlier; LAL1 already trains this way);
- the verifier's exact logits on every speculative window (the exact distribution at several positions against the draft);
- the exact input/output of every cold-expert fetch (stand-in and subfit learners).
**Tier 1 - sampled exact checks under a fixed overhead budget.** An exact path (real router, exact experts) runs on a small sample of windows; the rate is set by an overhead budget (proposed <= 1% of window time, a setting) and spent where the estimator is most uncertain; as estimates settle the rate decays toward zero. (Today's stand-in re-check runs every window and costs 22-27%: it is the example of what not to do.)
**Tier 2 - idle time.** The idle exact pass re-scores the model's own replies with the exact path (replay in place, recurrent state snapshotted); logged router inputs of sampled windows are used for next-token-loss gradient steps (analytic once the gradient gate passes, otherwise forward-only SPSA); each proposal is accepted only if held-out NLL improves beyond the measured noise floor, else rolled back; every proposal, prediction, measurement and decision goes into a ledger (the record of progress).
**On the serving path itself: bounded change, not verification.** The learned router is the original matrix plus a low-rank correction (same GEMM cost); its effect on routing is capped by a trust region whose size comes from the ledger (largest nudge whose measured harm stays under the noise floor); the original router remains the fallback; delayed audits (Tier 2) and the harm signal decide whether the cap grows or shrinks.
**Constants come from the ledger:** calibration ratios (predicted vs measured effect, per layer and direction), step sizes (trust-region rule on that ratio), gate thresholds (noise floor from repeat runs and the perturbation-only control), window and rank choices (held-out score among a few candidates). The 15 Dec gradient discrepancy (measured/predicted about 1.7 in the linear regime) is the first ledger entry; it is explained, not multiplied away.
**Speed accounting:** each feature logs overhead (ms per window) and gain (tok/s, resident-pick rate, stall time); the engine's existing rule applies: a feature that does not pay parks itself. Better routing pays through resident picks (fewer stand-in errors at the same quality, hence more stand-ins allowed) and earlier loads.

### 10.4 Resolved (15 Dec, evening): the gradient gap is the top-k switches, not a wrong gradient
Agent a308 (rt-bwd `d34d871ed`, tools/router_grad/flip_analysis.py, outputs `router/flips/`) walked the base and perturbed traces of the 20 chunks (12,660 rows) in lockstep:
| alpha | rows whose top-8 set changed | expert 162 in / out | measured - plan gap | share of the gap on those rows |
| --- | --- | --- | --- | --- |
| +0.01 | 276 | 276 / 0 | +51.05 | 0.97 |
| -0.01 | 209 | 0 / 209 | -81.93 | 1.00 |
| +0.003 | 83 | 83 / 0 | +9.01 | 0.86 |
| -0.003 | 67 | 0 / 67 | -19.16 | 1.04 |
| +0.001 | 21 | 21 / 0 | +2.86 | 0.85 |
| -0.001 | 12 | 0 / 12 | -2.95 | 0.92 |
Every changed row is expert 162 entering or leaving (changed_not_E = 0). Orientation/scale (logit change at 162 vs realised dW.x: slope 0.99999-1.00001) and the write/combine path (recorded residual change vs the chain, max abs error 2e-5) are exact. **On the rows whose picks did not change, measured over predicted is 0.95-1.10 at all six nudges** (e.g. alpha -0.01: -24.3 measured vs -24.7 predicted): the smooth gradient is right.
Why the smooth gradient misses it: a non-picked expert has zero gradient (the renormalised weights only involve the picks), so it cannot see an expert entering; it sees only a few percent of a leaving expert's effect. Each entering row is worth about 0.18 nats and each leaving row 0.23-0.53 nats at expert 162; the flip count grows about linearly with alpha (21, 83, 276). The bulk of a router change's effect on the loss is therefore the JUMP term, and the analytic chain is not the whole objective.
**Consequences for training (decisions pending the owner):** (a) the analytic gradient is valid and validated for the smooth path: the gradient gate of 10.2.1 is met on non-flip rows (0.95-1.10) and not on the full loss; the gate must be stated per term (smooth / jump). (b) The jump term needs information the trace does not hold: the OUTPUT of the expert that would enter (a non-picked expert is never computed). Options: record the outputs of ranks 9-12 on near-boundary rows (cost: four more expert evaluations on the selected rows, offline), then the loss change of a flip is computed with the same CPU head; or a straight-through / score-function estimate; or the forward-only estimate (10.2.2), which includes flips by construction and is the honest end-to-end signal. (c) A router update should be sized by the flip count it causes (a trust region in flips per token), which is also the quantity that costs speed and quality in serving (stand-in picks are the same kind of event). (d) The random-direction result (measured about 80x the smooth prediction) is the same effect; flip_analysis.py has not been run on rand0 yet.

## 12. The jump term: what is recorded today (15 Dec, branch router-jump; inventory only, no engine change)

Scope: which switch writes which file, the record layouts, whether ranks 9-12 and the candidate experts' outputs exist, and which recorded files hold them. Every claim cites file:line on branch router-jump. Shapes of the existing files were read from record headers only (a seek-based scan, 2 GB cap; no bodies were loaded). Estimator: tools/router_grad/jump_term.py (section 12.6).

**12.1 Which switch writes what**

| artifact | written by | switch | writer (file:line) |
| --- | --- | --- | --- |
| router trace, decode rows (x bf16, ids) | engine | `STRATA_ROUTER_TRACE=<file>` (src/core/expert_source.cpp:7158) | `router_trace_write` (expert_source.cpp:7179), called at :7620 |
| router trace, prompt rows (pos, tok, x, ids) | engine | also `STRATA_ROUTER_TRACE_PREFILL=1` (:7153); sampling `STRATA_ROUTER_TRACE_PREFILL_EVERY`, default 4 (:7412) | `router_trace_prefill` (:7432), called at src/prefill/prefill.cpp:5019 |
| MIXPART (the mixing half of the MoE input) | engine | `STRATA_ROUTER_TRACE_MIXPART=1` (:7324) | `router_trace_mixpart` (:7328) |
| GRADL (router logits, picks, weights, pick outputs, shared expert, inject) | engine | `STRATA_ROUTER_TRACE_GRAD=1` (:7349), last layer only, prompt chunks only | `router_trace_gradl` (:7374), called at prefill.cpp:6551; logits copied at prefill.cpp:4978-4990 |
| GRADF (residual after the last layer) | engine | same | `router_trace_gradf` (:7397), called at prefill.cpp:6762 |
| RDL1 router delta | **read** by the engine, **written by Python only** | `STRATA_ROUTER_DELTA=<file>` (src/program/generate.cpp:8567) | writer tools/qdh/router_delta.py (MAGIC :33, layout :9); engine reader `router_delta_read_file` (src/core/weights.cpp:605), applier `apply_router_delta` (weights.cpp:618-660, one bf16 rounding per entry); format in include/strata/core/router_delta.hpp:7-17 |

No engine code writes RDL1. The RDL1 file is the perturbation, not a record of anything. The grad records are refused when the picks or the combine are changed (prefill.cpp:517-526, reasons: stand-ins, looped core, DBG route override, multi-GPU peer, latent experts). The switch toggles are registered in serve/engine_switches.py:393 (MIXPART) and :397 (GRAD); the router delta at :209.

**12.2 Record layouts** (`H` = n_embd, `k` = picks, `NE` = n_expert, `HC` = hc; the trace stores them, no constants are assumed; the reader is tools/predictor/trace_reader.py, layout in its docstring)

| record | header | body | bytes |
| --- | --- | --- | --- |
| decode window | u32 step, u16 layer, u8 n_tok, u8 k (expert_source.cpp:7179ff) | per token: u16[H] x (bf16), i16[k] ids (router's own top-k, rank order; comment expert_source.cpp:7121-7122) | 8 + n·(2H + 2k) |
| prompt (prefill) | u32 request, u16 0xFFFD, u16 layer, u16 n_tok, u8 k, u8 0 | per token: i32 pos, i32 tok, u16[H] x, i16[k] ids | 12 + n·(8 + 2H + 2k) |
| MIXPART | u32 request, u16 0xFFFC, u16 layer, u16 n_tok, u8 0, u8 0 | per token: i32 pos, i32 tok, u16[H] | 12 + n·(8 + 2H) |
| GRADL | 20 B: u32 request, u16 0xFFFB, u16 layer, u16 n_tok, u8 k, u8 0, u16 NE, u16 H, u16 HC, u16 0 | i32 pos, i32 tok [n]; **f32 logits [n][NE]** (router GEMM output, before any change, prefill.cpp:4978-4990); i32 ids [n][k]; f32 w [n][k]; **f32 y [n][k][H]** (the Dm row each (t, j) slot reads, times its row scale; prefill.cpp:6529-6540); f32 sh [n][H]; f32 sg [n]; f32 inj [n][HC] | 20 + 8n + 4n(NE + 2k + kH + H + 1 + HC) |
| GRADF | 20 B (as GRADL, marker 0xFFFA, NE = k = 0) | i32 pos, i32 tok [n]; f32 R [n][HC][H] | 20 + 8n + 4n·HC·H |
| request / tokens | request: u32 req, u16 0xFFFE, u16 0, u32 n_prompt; tokens: u32 0, u16 0xFFFF, u8 n, u8 0, i32[n] | | 12 ; 8 + 4n |

Layout comments: expert_source.cpp:7119-7137 and the reader's docstring (tools/predictor/trace_reader.py:1-40).

**12.3 Ranks 9-12 and the boundary: what is recorded**
- Decode rows and prompt rows store only the top-k picks (ids), not scores. Nothing in them gives rank 9 or the margin between ranks 8 and 9.
- GRADL stores the full router logits of **all NE experts** for every row of the last layer (prefill.cpp:4978-4990, `grad_logits.resize(T * n_expert)`). The scores of ranks 9-12 and the rank-8/rank-9 gap are therefore recorded, for the last layer only, and only in GRAD runs. Softmax is monotone, so the logits give the same ranks; the post-softmax probabilities are not stored.
- No layer other than the last has logits in any file (the GRAD switch records one layer; see 12.5).
- The route itself: top-K by softmax probability, ties to the lower index (src/prefill/kernels.cu:2264-2300, tie rule at :2293); the weights are renormalised over the picks (:2296-2300).

**12.4 Per-expert outputs of experts outside the top-8**
- Not recorded. GRADL's `y` holds only the k picked slots (prefill.cpp:6529-6540 copies one Dm row per (t, j) slot). The dispatch works on the picks (prefill.cpp:3348 counts the distinct picked experts of a layer); no path found in the source computes a non-picked expert for the trace.
- Offline, not recorded: tools/layer_table.py computes expert outputs from the GGUF, `silu(x Wg^T) * (x Wu^T) Wd^T` with x = the recorded router input (layer_table.py:146-148), and says so in its docstring (:4). That is a second implementation, not the engine's numbers: it dequantises the GGUF and ignores the engine's quantised GEMM and Q8 activation rounding (not checked here). It also assumes the expert input is the router input x; the code does not show that equality and it is not verified here.
- Stale claim: layer_table.py:14 says the trace records "the model's top-10 per layer". The files of this model record k = 8 (12.5).

**12.5 Existing recorded files** (header scan; bodies not read; sizes from `ls`)

| file | size | contents (H = 2048, NE = 256, k = 8, HC = 4 in the GRAD files) | ranks 9-12 scores | outputs of non-picks |
| --- | --- | --- | --- | --- |
| /mnt/nvme/strata-data/qdh/router/grad1/grad.rtr2 | 3.45 GB | 20 requests; 800 prefill records (40 layers x 20 chunks); 20 GRADL and 20 GRADF (layer 39, the last); 800 decode windows (k = 8); 20 tokens records; no MIXPART | yes, layer 39 only | no |
| grad2/delta_{+1e-2,-1e-2,+3e-3,-3e-3,+1e-3,-1e-3}.rtr2 | 6 x 3.45 GB | same layout as grad1 (one file scanned; the others have the same size) | yes, layer 39 only | no |
| tap/q4_pairs2_tap_{def,unf}.rtr2 | 2 x 13.8 GB | 240 requests; 9600 prefill and 9600 MIXPART records; 480 tokens; 19200 decode windows (k = 8); **no GRADL** | no | no |
| attn1/pairs_attn.rtr2 | 13.9 GB | 1 request, 4 prefill and 4 MIXPART records, then decode; the scan stops at an unknown marker 0xFFF9 at byte 4770032 (record 9), which trace_reader.py does not know | no | no |
| offline_attn/, offline_def/, offline_unf/ (252 .npy) | ~170 MB each (e.g. xmix_39.npy) | derived arrays (xmix, attnw), not router scores; not inspected further | no | no |
| grad1/gradout/chunks.npz | 117 MB | per chunk: dz [n, NE] (dL/dlogits), x, has_x, pos, tok, loss (stage_a.py docstring); no logits, no outputs | the gradient only | no |

**12.6 What the estimator needs, and what the engine would additionally have to record**

tools/router_grad/jump_term.py takes, per chunk: the recorded z (GRADL logits), the recorded ids and y (GRADL), the perturbation dz (from the recorded x and the delta), and two explicit inputs that are not recorded:
1. **g_bo** (dL/dbo per row): derived from the head, not stored. stage_a.py computes it as `dbo` (line 434) and does not return it; `grad_chunk` should return it. No engine change.
2. **y_of(row, expert)**: the output of a non-picked expert on a row, needed only for an expert that enters a flip row. Options: (a) the engine computes the candidates' outputs on the selected rows (ranks K..K+3; four more expert evaluations per selected row, offline; this is the option of section 10.4(b)); (b) the GGUF path of layer_table.py (no engine change; unverified against the engine).

What the engine must additionally record for the live (non-GRAD) path: the scores of ranks 9-12 for every decode row (decode rows carry no logits today, 12.3), and the outputs of those candidate experts on the selected rows (12.4). For the last layer in GRAD runs the scores already exist (GRADL logits).

**12.7 Uncertain or not checked**
- The engine's expert input equals the recorded router input x: assumed by layer_table.py, not verified in the engine source.
- The record bodies were not read; sizes come from the formulas in 12.2 and matched the file lengths for the GRAD files (the walk of grad1/grad.rtr2 by record size ended exactly at end of file: 1680 records).
- attn1/pairs_attn.rtr2 contains a marker (0xFFF9) with no reader in the tree; what it is was not found.
- The estimator was run on synthetic data only (tools/router_grad/test_jump_term.py). It has not been run on grad1/grad2 because g_bo and candidate outputs are not stored.

**12.8 Stage 2 (15 Dec, branch router-jump): offline expert path checked; real-data jump run NOT done (stopped at the step-2 gate)**

Step 1 (done): `grad_chunk` (tools/router_grad/stage_a.py) now also returns `g_bo` = dL/dbo per row (the existing `dbo`; no existing key changed). `test_stage_a.py` (torch-cuda-venv with a gguf shim, see below): 7 of 7 pass. g_bo itself is not checked against autograd; it is exercised only by the step-2 code.

Step 2 (done, does NOT match): tools/router_grad/jump_real.py `offline`. Layer 39, 64 evenly spaced rows of chunk 0 of grad1/grad.rtr2 (255 rows in that chunk, 136 experts dequantised from the UD-Q4_K_XL GGUF: gate/up Q5_K, down Q6_K), each of the 8 picks computed from the recorded x with silu(x Wg^T) * (x Wu^T) Wd^T (layer_table.py:146-148), compared with the recorded y:

| rank | max abs err | rms of y | rel err median | rel err max | slope offline/recorded |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.287 | 0.846 | 1.67% | 3.99% | 1.0006 |
| 2 | 0.185 | 0.797 | 1.73% | 3.74% | 1.0011 |
| 3 | 0.193 | 0.773 | 1.75% | 4.50% | 1.0011 |
| 4 | 0.203 | 0.640 | 1.85% | 3.74% | 1.0009 |
| 5 | 0.157 | 0.675 | 1.89% | 4.59% | 0.9994 |
| 6 | 0.171 | 0.533 | 1.94% | 4.05% | 1.0002 |
| 7 | 0.188 | 0.514 | 1.91% | 4.11% | 1.0007 |
| 8 | 0.134 | 0.362 | 2.04% | 4.94% | 1.0020 |

All ranks: median 1.84%, max 4.94%, global 1.85%. Reference for "bf16 noise": one bf16 half-ulp per input element (x * (1 + U(-1,1) 2^-9)) moves the offline output by median 0.14%, max 0.20%. So the offline path is about 13x further from y than the input's bf16 rounding. The slope is 1.000 on every rank: no row-scale or sign convention is off. Diagnostic (not committed, /tmp/q8diag.py): simulating the engine's Q8 activation rounding of the input and of the hidden vector (32-element blocks: median 1.91%; 256-element blocks: 2.76%) does not close the gap, so activation rounding is not the cause.

Engine source (read only): the expert GEMMs read `m.mixed` (f32), not the recorded x: MMQ `mmq::quantize_scatter(m.mixed, ...)` (prefill.cpp:5749-5752), fused path `fused::quantize_act(m.mixed, ...)` (prefill.cpp:5258-5259). The recorded x is `m.mixed_bf` (prefill.cpp:5015), and `mixed16 = act16(mixed)` where act16 is bf16 on CUDA (kernels.cu:91, 2726). So the expert input equals the recorded x up to one bf16 rounding (checked: that rounding moves the output 0.14%, not 1.8%). The y slope of 1.000 is consistent with the row-scale convention of 12.2 (y = Dm * row_sd where that applies).

**Why it stops here.** The offline path is not within bf16 noise, so step 3 (the real-data run) is not run; the `run` subcommand in jump_real.py is written but UNTESTED and was not run. Best reading, not verified: the engine computes the routed experts from weights that are not the GGUF's Q5_K/Q6_K blocks (the engine has NVFP4 expert paths: src/prefill/mmq_nvfp4_w4a8.cu, prefill.cpp:1592 row_sd), so the error is a per-expert weight difference of about 2% (random in sign, slope 1), not a scale. To test: find whether this model's routed experts go through an NVFP4 or other requantised format (read the loader), then dequantise those bytes offline. Until the offline path matches, the jump term cannot be checked against the measured losses with the recorded y, or with any offline y_of.

**Environment note.** Torch and gguf: /home/Projects/hotrod/torch-cuda-venv has torch 2.8 but no gguf; /home/Projects/hotrod/Strata/.venv has neither. The gguf package is in /usr/local/lib/python3.9/site-packages; the run used a symlink shim at /tmp/ggufshim (gguf plus a yaml stub, because the system python has no yaml; yaml is only used by gguf's metadata writer). /usr/bin/python3 (torch 2.8 cpu, gguf) is what flip_analysis.py used on 15 Dec.

**12.9 Stage 2, follow-up (15 Dec): activation quantisation is NOT the cause; the weight-format reading is refuted; step 3 still not run**

Staged test (64 rows of chunk 0, all 8 picks, 512 expert outputs; "err vs y" = |offline - y| / |y| median; "shift" = |quantised - unquantised offline| / |unquantised| median; Q8 = round-to-nearest, scale = max|block|/127, per block):

| variant | err vs y median | err vs y max | shift from unquantised, median |
| --- | --- | --- | --- |
| no quantisation (12.8) | 1.84% | 4.94% | 0 |
| Q8 32-block, input only (gate/up) | 1.79% | 5.14% | 0.80% |
| Q8 32-block, hidden only (down) | 1.96% | 5.11% | 0.91% |
| Q8 32-block, input and hidden | 1.91% | 5.17% | 1.23% |
| Q8 256-block, input and hidden | 2.76% | 5.91% | 2.09% |

Reading: Q8 rounding moves the offline output by about 1% but does not move it towards y (the error stays 1.8-2.0%). The earlier statement in 12.8 that the Q8 test "does not close the gap" stands; a coincidence of two numbers (1.84% and 1.91%) is not a match. Both stages are stated: neither reduces the error, so neither accounts for the gap.

Weight format refuted: the engine reads the pack /mnt/nvme/qwen4-pack/ud-q4_k_xl/native_experts.txt, whose layer 39 line is gate/up type 13 (Q5_K), down type 14 (Q6_K), blob 2301952 bytes; this equals the GGUF's Q5_K/Q6_K bytes for the three expert matrices (2 x 512x2048 Q5_K + 2048x512 Q6_K). So the expert weights are the same bytes as the offline dequantisation, and the NVFP4 reading in 12.8 has no support.

Still unexplained: a ~2% per-expert error, random in sign, slope 1.000, with identical weight bytes and an input that matches to one bf16 rounding (0.14%). Not yet tested: the hidden-state rounding inside the MMQ dot products (fp16 hidden or scales), the exact Q8_1 layout, and whether y is the output of the same row's expert input (a row-level mismatch would show larger errors than 2%, so unlikely). Step 3 is not run; the pass bar (median error near 0.14%, or an order-of-magnitude drop) is not met.

**12.11 Router top-N scores for decode rows: `STRATA_ROUTER_TRACE_SCORES=N` (opt-in; engine commit 4bd0c4289; reader tools/router_grad/rtr2_scores.py)**

Purpose: the jump term (12.6) needs the scores of ranks 9-12 on decode rows, which 12.3 says the trace does not hold. This switch records the router's own top-N for every decode row, so tools/router_grad/jump_term.py can price flips there too. Nothing else changes.

- **Switch.** `STRATA_ROUTER_TRACE_SCORES=N`, N in 9..16. It needs `STRATA_ROUTER_TRACE` set; without it the value is ignored with one stderr note (`router_trace_scores_n`, src/core/expert_source.cpp). A value outside 9..16 is off with a note. Unset (default): nothing is allocated, launched, opened or written.
- **Where it is written.** A side file `<trace>.scores`, not a new record in the RTR1/RTR2 trace. Reason: the readers have no skip rule for an unknown marker. `tools/predictor/trace_reader.py` (iter_records, :147-160) reads any unknown layer field as a decode record, and 0xFFF9 is already in the existing file attn1/pairs_attn.rtr2 (12.5) with no reader in this tree. The trace bytes are therefore unchanged with the switch on.
- **Row correspondence.** The j-th score record is the j-th decode record of the trace. Each is written right after its decode record (same call, same step, same layer, same n_tok). A reader pairs them by order (or by step and layer).

| record | header | body | bytes |
| --- | --- | --- | --- |
| side-file header | u32 `RSC1` (0x31435352), u32 N | | 8 |
| score record (one per decode record) | u32 step, u16 layer, u8 n_tok, u8 N (the decode record's header, N in place of k) | per token: u16[N] ids (rank 1 first), f32[N] raw router logits of those ids; the two arrays interleaved per token | 8 + 6 N n_tok |

- **Size.** N = 12, 40 layers: 6 x 12 = 72 bytes per token per layer, so 2880 bytes of body per decode token; the record headers add 40 x 8 = 320 bytes per window (per window of one token: 3200 bytes). The RTR2 decode record it accompanies is 2H + 2k bytes per token per layer; the side file is an addition to it, not a replacement.
- **Where the values come from (no second router evaluation).** `record_window` (src/core/verify.cpp, after the router chain of each group, before the doorbell) launches `native_router_topn_record` (verify.cpp:5764; src/kernels/cuda/native_router.cu, kernel `route_topn_record_k`, :503). It reads `logits_`, the router GEMV's output that every decode branch already writes (the fused GEMV+top-k kernel writes it too, native_router.cu:296), and runs the same selection as `route_warp_topk` (softmax of the same logits, same rank loop, ties to the lower index) to N picks. The first K entries are therefore the engine's picks unless a stand-in or mask moved one; the record holds the router's own top-N, not the served picks (those are in the RTR2 decode record).
- **Host hand-off.** The ids and logits go to two host-mapped buffers (`h_rs_ids_`, `h_rs_lg_`, verify.hpp) written by the kernel directly, as the picks already are. They are written on the same stream, before the doorbell that publishes the picks, so the pool call that reads the picks (verify.cpp:7977 ff.) sees them in the same order; this ordering is the picks' own and is not separately tested. Four pool call sites (verify.cpp:7977, 10457, 10648, 11003) set the slice's pointers with `expert_dispatch_set_scores` and clear them after the call, only when the switch is on. `expert_pool_dispatch_multi` writes the side record right after the decode record (src/core/expert_source.cpp:7693; writer `router_scores_write` :7237; switch `router_trace_scores_n` :7373).
- **Device memory.** None on the GPU. Two host-mapped (pinned) buffers of T x N x 2 and T x N x 4 bytes, T the verifier's maximum window, so 6 x N bytes per row of host RAM (T x 72 bytes at N = 12). Allocated only when the switch is on.
- **Kernels.** One new kernel (`route_topn_record_k<NE, N>`, instances for 512 and 256 experts, N = 9..16) and one launch per decode group, only when on. No existing kernel's signature or launch parameters changed; the router chain is untouched.
- **Limits.** Only 512 and 256 experts (the compiled router shapes); other shapes are off with a note. Scores are written for decode windows only, not prompt rows (12.2's prefill record already holds the prompt's picks, not scores).
- **Not done.** Not built or run (no compile, no GPU, no engine run in this change). The top-K prefix equal to the engine's picks, and the byte identity of the trace with the switch off, are the checks for the user's build. The 12.5 file list does not hold score files yet.

**12.10 The jump term on the real 15 Dec recordings (first real-data result; 15 Dec, branch router-jump)**

Run: `tools/router_grad/jump_real.py run`, all 20 chunks (12,660 rows) of grad1/grad.rtr2 as the base, each grad2/delta_<tag>.rtr2 as the perturbation (one process per size, 2 GB cap, CPU only). The smooth term is jump_term.py's fixed-pick prediction with g_bo from grad_chunk; the picks' outputs are the recorded y; the entering expert's output (expert 162 only, the single perturbed row) is the offline path of 12.8, which has a per-expert error of median 1.84%, max 4.94% against the recorded y (caption for every number below). Measured = the loss json total minus the base total (sum of the per-chunk base losses, 24401.285, against 24401.267 in the json). Flip counts: the same definition as flip_analysis.py (top-8 set changed), compared with 15 Dec.

| size | flips now / 15 Dec | measured | smooth (plan) | smooth+jump | meas/smooth | meas/(smooth+jump) | non-flip meas/smooth | flip rows: exact / (smooth+jump) | sensitivity, candidate outputs x (1 +- 2%, 5 seeds) | x (1 +- 5%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| +1e-2 | 276 / 276 | +104.69 | +53.65 (+53.65) | +107.04 | 1.95 | **0.978** | 1.027 | 0.93 | 0.976-0.979 | 0.979 |
| -1e-2 | 209 / 209 | -135.77 | -53.82 (-53.82) | -118.44 | 2.52 | **1.146** | 0.986 | 1.19 | 1.146 (no entering row: no candidate output used) | 1.146 |
| +3e-3 | 83 / 83 | +24.74 | +15.75 (+15.75) | +25.46 | 1.57 | **0.972** | 1.078 | 0.80 | 0.970-0.973 | 0.970 |
| -3e-3 | 67 / 67 | -34.88 | -15.69 (-15.69) | -33.06 | 2.22 | **1.055** | 0.945 | 1.13 | 1.055 (no entering row) | 1.054 |
| +1e-3 | 21 / 21 | +7.18 | +4.33 (+4.33) | +7.66 | 1.66 | **0.937** | 1.094 | 0.73 | 0.932-0.941 | 0.936 |
| -1e-3 | 12 / 12 | -7.30 | -4.33 (-4.33) | -6.74 | 1.68 | **1.082** | 1.059 | 1.12 | 1.081-1.083 (no entering row) | 1.081 |

Reading:
- The flip counts reproduce 15 Dec exactly (276, 209, 83, 67, 21, 12), and the smooth predictions reproduce plan.json (checks g_bo and the chain). The smooth-only ratio is 1.57-2.52, as measured on 15 Dec.
- Smooth + jump brings every size to 0.94-1.15 (the ratio with the jump added). The non-flip rows alone are 0.95-1.09 of smooth, so the remaining gap is on the flip rows, as on 15 Dec.
- The candidate-output sensitivity is small: +-2% (5 seeds) and +-5% move the ratio by at most about 1% for the entering sizes (+1e-2, +3e-3, +1e-3). The leaving sizes do not use candidate outputs at all and are unchanged.
- The jump term itself is only roughly right on the flip rows: against the exact per-row loss change (head, engine rounding) the smooth + jump estimate is high by 7-27% on entering rows (exact/estimate 0.73-0.93) and low by 12-19% on leaving rows (1.12-1.19). The total ratios sit near 1 partly because these errors have opposite signs and the row mix happens to offset them. Six sizes are not a validation of the full law; the first-order-in-bo linearisation (second-order terms of the head are not modelled) is a plausible reason for the flip-row error.
- Not verified: the candidate outputs are the offline path (1.84% per expert, its source not found; see 12.8/12.9), not the engine's; a systematic error of that size on the entering expert's output is inside the sensitivity band above, but the band is ±5% only.

Operational note: the +1e-2 size was first run OOM-killed (exit 137) after chunk 18 with 256-row blocks (RSS about 3.4 GB); it was rerun alone with 128-row blocks, which is the only difference in the run (row-additive sums, so the result does not depend on the block size). The per-chunk base gradient and loss are cached under /mnt/nvme/strata-data/qdh/router/jump/gbo; results in /mnt/nvme/strata-data/qdh/router/jump/jump_<tag>.json.

Tests: `tools/router_grad/test_jump_term.py`: 24 passed, 0 failed (24 checks).

**12.13 attention-weights recording: layout and status** (15 Dec, branch router-attn; merged beside 12.10-12.12 on branch router-attn-rec)

Switch: `STRATA_ROUTER_TRACE_ATTNW=M` (M in 1..512; unset or 0 is off), needs `STRATA_ROUTER_TRACE` with `STRATA_ROUTER_TRACE_PREFILL=1`. Off: nothing allocated, computed or written (`router_trace_attnw_window()` returns 0; `serve/engine_switches.py` row). The writer is `router_trace_attnw` (src/core/expert_source.cpp), the recomputation `attn_window_record` (src/prefill/kernels.cu), the call in src/prefill/prefill.cpp (attention half, before the attention launch). Written after the layer's PREFILL and MIXPART records, same request, layer and rows.

Layout (C++ writer f0a7cbee7 and the reader trace_reader.py; `H` is not used by this record, `n` = n_tok, `M` = the window):

| bytes | field | type | value |
| --- | --- | --- | --- |
| 0-3 | request | u32 | the request number of the prefill it follows |
| 4-5 | marker | u16 | 0xFFF9 |
| 6-7 | layer | u16 | the layer (attention layers only: 3, 7, ..., 39 in the 35B) |
| 8-9 | n_tok | u16 | rows of the chunk (the prefill's n_tok) |
| 10-11 | M | u16 | the window |
| then, per row | pos | i32 | the token's position |
| | tok | i32 | the token id |
| | w | f32[M] | head-mean attention probability over positions pos-M+1 .. pos, oldest first; zero before position 0 and where not in the attended set; normalised over the attended set |

Record size = 12 + n (8 + 4M). Recorded per layer-chunk, per query head mean (divided by n_head).

Reader: align.py `read_rtr2` (tools/qdh) read 0xFFF9 and 0xFFFC as decode records, so the attn1 file was misread from its second layer on (commit cba2b96f1 fixes it: MIXPART and ATTNW are skipped by size; other reserved markers raise). The 12.5 row (written before this merge) says trace_reader.py does not know 0xFFF9; the merged trace_reader.py does and attaches it as `attnw` (float32 [n, M]). The text "unknown marker" is not in any code in this tree, so the source of that message is not identified here.

Verified (run or read):
- Header scan of the real file `/mnt/nvme/strata-data/qdh/router/attn1/pairs_attn.rtr2` (H = 2048, the 35B; the 2560 default does not parse it), first 57.7 MB: the ATTNW record at byte 4770032 is record 9 and the record boundaries line up for 181 consecutive records after it (kinds: prefill, mixpart, attnw, decode, tokens, request). The attn1 record environment has STRATA_ROUTER_TRACE_ATTNW=40, so M = 40 (24372 bytes for the 145-row first chunk: 12 + 145 x 168).
- On a 50 MB head copy (not the 13.9 GB file): trace_reader.iter_records (H = 2048) attaches ATTNW to 10 of 43 prefill records, the same 10 the header scan finds; align.read_rtr2 reads 40 layers, 43 chunks, 6241 rows.
- Tests: tools/qdh/test_align_rtr2.py 5/5 (the old reader fails all 5); tools/predictor/test_trace_reader.py 14 ok; test_aar_router.py 18/18; test_attnw_reference.py 4 ok.
- C++ read line by line (no compile): the names, types and namespaces match the current declarations (kernels.hpp in strata::prefill; QsaAttnPools in qsa_decode_attn.hpp, QsaShapes and kStepCount in qsa.hpp, both reached through kv_stream.hpp); the page-table row formula matches qsa_prompt_attn.cu's; the score scale 1/sqrt(D) matches the prompt kernel's log2(e)/sqrt(HD); the switch off path leaves allocation (carve and bytes_needed), guards and copies unchanged; the recorder runs in prefill's direct-launch layer loop, not inside the decode per-layer graph capture (session.cpp).

Not verified:
- Nothing compiled or run on the engine (no build, no GPU, port 8095 untouched). The C++ findings are "needs the compiler": nothing was proven wrong by reading.
- The recomputed probabilities are not compared with the engine's attention output; no test checks the kernel against a CPU reference on real data (attnw_reference.py is a CPU reference for the same definition, tested on synthetic inputs only).
- The rest of the 13.9 GB file is not parsed end to end.
- Minor, not fixed: the recorder does not guard `page < 0` in the page table (the prompt kernel does at qsa_prompt_attn.cu:2018); engine_switches gives no upper bound for the M row (the C++ treats M > 512 as off).

## 13. The donor value test (gate 1 of section 14): inventory, then the test

### 13.1 Inventory (15-16 Dec 2026, offline)

**(a) Donor layer pair for host layer 39.** The align report (`gate/record/fit/report.json`, coarse matrix 40 x 48) gives the best coarse partner of host L39 as donor L47 (coarse R2 0.295), second L46 (0.261). Relative depth agrees: 39/40 = 0.975, 47/48 = 0.979, 46/48 = 0.958. **Pair chosen: host L39 <- donor L47** (best coarse R2 and the nearest relative depth). Caveat: the coarse R2 is a PCA-coarse score, not the output fit; L46 is the fallback.

**(b) Return map for that pair.** Does not exist. The 15 Dec `return_map.json` has only L0<-L0 (test R2 0.699 fwd / 0.683 bwd, end-to-end R2 0.580) and L1<-L1 (0.415 / 0.569, end-to-end R2 0.362). The align report has 8 pairs, none with host 39 (`(0,0) (1,1) (2,2) (3,2) (5,6) (4,6) (6,6) (7,9)`), so there is no forward input map for L39 either. Building it needs an align fit for (39, 47) and then `expert_probe.py return-map --a-layer 39 --b-layer 47` (about 40-80 min, 2 threads, 2 GB).

**(c) QFN input for the grad1 tokens.** Does NOT exist. Header-only scan (seek-based, 2 GB cap, no bodies read) of the token ids in the prefill records:
- grad1 (`router/grad1/grad.rtr2`, 20 requests): 5 distinct token sequences, each recorded at 255/511/767/999 tokens (sha1 prefixes e8724299, d4eec415, 07d0046c, 38a76b61, 9f1e2074 for the 255-token prefixes).
- `gate/record/qfn_replay.rtr2` (94 requests, 896 to 2414 tokens, different prompts; scan in `/tmp/donor_scratch/scan_headers.py`).
- `gate/record/q4_replay.rtr2` (94 requests, same replay set as the QFN one).
- Check: no grad1 sequence occurs in any QFN or Qwen4 replay request (substring search of the full 255/511/767/999-token sequences: 0 hits in both, 20 of 20 grad1 requests).
So `qfn_replay.rtr2` is not a recording of grad1's tokens, and the QFN side of grad1 has never been recorded.

**Recording needed (for the user to run on the GPU; not run here).** The grad1 prompts come from the scorer's prompt set via `tools/quant_quality.py prompt` (the job script `rt_grad1.sh` shows the call; the QFN config must use the QFN pack/GGUF, its ident config, and the same switches as the Qwen4 grad run):
- env: `STRATA_ROUTER_TRACE=<out>/qfn_grad1.rtr2`, `STRATA_ROUTER_TRACE_PREFILL=1`, `STRATA_ROUTER_TRACE_PREFILL_EVERY=1`, `STRATA_ROUTER_TRACE_MIXPART=0` (not needed); the GRAD switch is not needed on the donor side. The engine's other switches as in `grad1/grad_cfg.json` with the QFN model in place of Qwen4 (stand-ins off, learners off, `STRATA_LEARN_PROFILE=0`, `--max-context 262144`).
- prompts: the 20 grad1 prompts (`router/grad1/prompt/`, index.json) with the QFN tokenizer; check first that its token ids equal grad1's token ids (the tokens are in `grad.rtr2`; tokenizer parity is NOT verified here).
- output: `/mnt/nvme/strata-data/qdh/router/grad1/qfn_grad1.rtr2`, then the header scan above must show the same 5 token sequences.
Until that file exists, the value test on grad1 rows cannot run with the QFN side. (A fit on the replay pairs with the grad1 prompts held out would be an alternative; it was not run, and it would not use the grad1 QFN input.)

**Update (coordinator, same day): the QFN recording of the grad1 prompts now exists** (`router/grad1/qfn_grad1.rtr2`, 6.2 GB, recorded 21:13-21:16 with the router-rec binary, stand-ins and learners off, PREFILL=1, PREFILL_EVERY=1, MIXPART=1). Checked by the same header scan: 20 requests, the same five token sequences as `grad1/grad.rtr2` (identical ids per request); layer 47 has 12,660 prefill rows (the same 20 requests and row counts as the host's layer 39); MIXPART records exist at layer 47 (12,660 rows) but are the mixing half only. **Expert input (decided here):** the prefill record's `x` (the engine's `m.mixed_bf`, prefill.cpp:5015, see 12.8), the same definition the 15 Dec return map used; MIXPART is not used.


### 13.2 Results (grad1 rows, 12,660 host rows, 5 prompt groups; run 15-16 Dec 2026)

Setup actually run (all under 2 GB, CPU, one process at a time; code tools/router_grad/donor_value.py):
- **Forward input map** host L39 (2048) -> donor L47 (2560): ridge fitted on the replay pairs (q4_replay / qfn_replay, the report's request split: 49,792 train, 20,982 val, 42,336 test rows; the 94 replay requests do not contain any grad1 sequence, 13.1). Rank 2048, lambda 1.0 by validation. **Test R2 0.085** (cos 0.716, rel err 0.698; null R2 -0.155). The map is weak.
- **Return map** (expert_probe.return_map from the 15 Dec code, donor top-4 on the donor's own input, stride 4 of the replay pairs for scratch memory: 12,448 train / 5,246 val / 10,584 test rows). y -> h fit on held-out requests: R2 -0.170 (cos 0.240); end to end (fwd -> donor top-4 -> bwd, vs host routed output): **R2 0.101, cos 0.277**; nulls: zero -0.043, mean -0.285, shuffled -0.107. Compare the 15 Dec L0 <- L0 map: end-to-end R2 0.580. (Donor experts: 4 per token, the same n as the 15 Dec return map; the donor's own k is 10.)
- Host quantities from grad1.rtr2 (layer 39): bo = sum_k w_k y_k + sh sigmoid(sg) (the recorded routed-plus-shared output), g_bo from the cache jump/gbo. Donor side: y_hat = bwd(donor top-4 output at fwd(x_host)).

Value test, predicted change of the host loss, summed over all 12,660 rows (nats; negative = lower loss). 95% interval = bootstrap over the five prompt groups (2,000 resamples; only five groups, so the interval is coarse). The per-group sums are in value.json.

| variant | w = 0.05 | w = 0.1 | w = 0.2 |
| --- | --- | --- | --- |
| donor (mapped y_hat) | +24.0 [+5.3, +43.7] | +48.0 [+10.6, +87.3] | +96.0 [+21.2, +174.6] |
| null: shuffled donor | +15.7 [+0.1, +31.2] | +31.3 [+0.1, +62.5] | +62.6 [+0.2, +124.9] |
| null: mean of the map's training output | +7.9 [-6.5, +26.8] | +15.9 [-13.1, +53.6] | +31.8 [-26.2, +107.2] |
| null: zero donor (bo shrunk to (1-w) bo) | +23.1 [+2.5, +48.8] | +46.2 [+5.1, +97.6] | +92.4 [+10.2, +195.3] |
| oracle gate (use donor only where its row delta < 0; not usable) | -102.8 [-122.0, -78.0] | -205.6 [-244.0, -156.1] | -411.1 [-488.0, -312.1] |
| cheap gate, margin rank8-rank9 (threshold fitted leave-one-prompt-out) | +1.3 [-0.4, +3.6] | +2.7 [-0.7, +7.2] | +5.3 [-1.5, +14.3] |
| cheap gate, router entropy (leave-one-prompt-out) | +2.5 [-0.7, +8.2] | +5.1 [-1.4, +16.3] | +10.2 [-2.9, +32.6] |

Replacement variant (the rank-8 output y_8 with weight w_8 replaced by y_hat; no w sweep):

| variant | total [95% interval] |
| --- | --- |
| donor | -9.5 [-45.5, +13.4] |
| null: shuffled donor | -24.7 [-73.6, +6.9] |
| null: mean output | -37.3 [-109.1, +8.4] |
| null: zero | -11.7 [-36.0, +4.9] |
| oracle gate | -131.9 [-202.9, -79.0] |

Per prompt group, the donor mixing at w = 0.1 adds loss in four of five groups (+18.3, +22.1 and smaller in the others; the group sums are in value.json).

Exact check (200 rows, 40 per prompt group, the true loss through the torch head with rounding, bo replaced by the mixed value; exact change against the first-order prediction w a):

| w | sum exact | sum predicted | ratio of sums | median row ratio | row correlation |
| --- | --- | --- | --- | --- | --- |
| 0.05 | -0.47 | +0.06 | -7.4 (sums too small to read) | 1.13 | 0.72 |
| 0.1 | +0.16 | +0.13 | 1.26 | 1.01 | 0.85 |
| 0.2 | +0.81 | +0.25 | 3.19 | 1.11 | 0.96 |
| replacement | -0.31 | -0.60 | 0.53 | 0.77 | 0.69 |

Gate thresholds (leave-one-prompt-out): the margin gate chose the smallest threshold (0.00075: it opens almost no rows) and the entropy gate the highest (about 5.41 nats: almost no rows). The gates therefore switch the donor off nearly everywhere; they are validated only in that sense (fitted on four prompts, scored on the fifth), and they show no gain.

### 13.3 Reading, in plain words

- **Does the donor help at all? No, not with this map.** Mixing the mapped donor output into the host's routed output raises the host's loss (+24 nats at w = 0.05, +48 at w = 0.1 over 12,660 rows, interval above zero). Zero, shuffled and mean donors all lower it less, so the donor's content is not better than the nulls; the donor is worse than the shuffled and mean nulls by 17 and 32 nats at w = 0.1. In the replacement variant the donor is at the same level as the nulls, and the mean null is the lowest. The donor does not show a value at the weights tested (0.05, 0.1, 0.2) or as a replacement.
- **A gate would need to find the rows where the donor helps; the cheap gates do not.** The oracle (which only exists with the true row-wise sign) would save 206 nats at w = 0.1, so some rows do benefit. Neither the margin nor the entropy gate recovers any of it: both choose thresholds that switch the donor off almost everywhere, and they change the total by +2 to +10 nats (intervals across zero). The oracle is an upper bound, not a result.
- **Is the first-order estimate trustworthy at w = 0.1?** For the typical row, yes: the median exact/predicted ratio is 1.01 (1.13 at w = 0.05, 1.11 at w = 0.2), and the row correlation is 0.85. The sums are less reliable (ratio 1.26 on 200 rows, and it is 3.2 at w = 0.2 because the sampled sums are small). Its sign is right on most rows. So the estimate is usable for ranking rows, but the aggregate value it gives is not the donor's real effect, because the donor map is weak.
- **The bottleneck is the map.** Forward input map test R2 0.085, return map end-to-end R2 0.10 (nulls -0.04 to -0.29). The 15 Dec layer-0 map was at 0.58. A donor expert output with R2 about 0.1 in host space carries little of the host's own routed output, so a weight of 0.1 mostly adds the map's error. A better map (more rows, rank choice, or a different donor layer: L46 was the second coarse partner) is the first thing to try; it was not run here.
- **Gate 1 (section 14) is not passed.** The donor's mapped output does not lower the host's loss on held-out prompts more than the shuffled and mean nulls, at any tested weight, and no free gate recovers any gain. Per section 14, the adapter is trained on the host's own experts first and the donor row waits.

Caveats: the grad1 set is five distinct prompts (four lengths each), so the group bootstrap is coarse and the cheap-gate intervals are wide; the forward map was fitted on all replay rows, the return map on a stride-4 subsample (disk limit: nothing large written); the donor uses 4 experts per token; the value numbers are first-order (the exact check covers 200 rows only).

Tests: tools/router_grad/test_donor_value.py: 9 passed, 0 failed (synthetic: first-order change equals brute force to 1e-12 for a linear loss, the replacement variant likewise, bo formula, R identity, leave-one-prompt-out gate).
**12.12 Second-order and fitted corrections to the flip-row jump, checked on held-out data (15 Dec, branch router-jump2)**

Question: does a second-order correction remove the 7-27% per-flip-row error of 12.10 (exact/estimate 0.73-0.93 on entering rows, 1.12-1.19 on leaving rows)? Measured on held-out data, not fitted on the evaluation rows.

What was run (commits on router-jump2; tests counted below):
- `tools/router_grad/jump_rows.py --tag=<size>`: one run per size, the same chain as jump_real.py (cached base gradient, offline expert path, 128-row blocks, CPU, float32 head for the exact loss, as flip_analysis.py). It keeps every flip row: the first-order estimate `est1 = g.d`, the smooth term, the exact head change (base and perturbed recorded residuals), the second-order term `c2 = 0.5 d^T H d` (H d = (g(bo+hd) - g(bo-hd))/2h, analytic gradient in float64, h = 1e-2 and 1e-3), the entering and leaving experts with their routing weights, margin, |d| and d. Output: `router/jump/rows_<tag>.npz` (276 + 209 + 83 + 67 + 21 + 12 flip rows). Check: the per-row sums reproduce jump_real.py's `flip_exact_measured`, `flip_smooth` and `flip_smooth_plus_jump` for all six sizes exactly.
- `tools/router_grad/jump_term2.py`: the candidate corrections. (a) second order, `est1 + c2`; (b) fitted per class (entering / leaving), either a factor `exact ~ f est` or a linear map `exact ~ b0 est + b1 margin + b2 |d| + b3`, both least squares; (c) (a) then (b). Evaluation (`evaluate`): fit on one set of rows, apply to rows the fit never saw. Two splits: by CHUNK (fit chunks 0-9, all six sizes; evaluate 10-19) and by SIZE (fit +-3e-3 and +-1e-3, all chunks; evaluate +-1e-2).

Flip-row relative error |exact - est| / |exact| (median / 90th percentile), held-out rows only. Entering = 162 enters the top-8 (positive sizes); leaving = 162 leaves (negative sizes).

| split | correction | all rows | entering | leaving |
| --- | --- | --- | --- | --- |
| chunk: fit 0-9, eval 10-19 (631 rows) | none (12.10 estimate) | 0.240 / 1.654 | 0.261 / 1.808 | 0.225 / 1.276 |
| | (a) second order | **0.105 / 1.089** | **0.131 / 1.259** | **0.072 / 0.604** |
| | (b) factor (fitted: entering 1.32, leaving 1.69) | 0.542 / 2.374 | 0.506 / 2.424 | 0.566 / 2.017 |
| | (b) linear | 0.728 / 44.0 | 0.539 / 224 | 0.855 / 6.88 |
| | (c) (a) then factor | 0.629 / 1.727 | 0.425 / 1.695 | 0.880 / 1.732 |
| size: fit +-3e-3, +-1e-3; eval +-1e-2 (485 rows) | none | 0.248 / 1.523 | 0.266 / 1.625 | 0.231 / 1.154 |
| | (a) second order | **0.115 / 0.956** | **0.147 / 1.082** | **0.077 / 0.563** |
| | (b) factor (fitted: entering 0.92, leaving 1.10) | 0.247 / 1.417 | 0.250 / 1.503 | 0.232 / 1.178 |
| | (b) linear | 0.337 / 1275 | 0.471 / 811 | 0.226 / 3912 |
| | (c) (a) then factor | 0.108 / 0.949 | 0.135 / 1.069 | 0.072 / 0.564 |

Median of exact/estimate (the 12.10 quantity, held-out rows): chunk split, none 0.99 (entering 0.89, leaving 1.09) -> (a) 0.97 (entering 0.96, leaving 0.98). Size split, none 1.01 (0.90 / 1.11) -> (a) 0.97 (0.97 / 0.98).

Totals, measured / (smooth + jump), evaluated sizes, before -> after (a):
| size | chunk split 10-19 (before -> after (a)) | size split (+-1e-2, all chunks) |
| --- | --- | --- |
| +1e-2 | 0.979 -> 0.962 | 0.978 -> 0.961 |
| -1e-2 | 1.146 -> 0.981 | 1.146 -> 0.981 |
| +3e-3 | 0.973 -> 1.001 | - |
| -3e-3 | 1.055 -> 0.970 | - |
| +1e-3 | 0.947 -> 0.994 | - |
| -1e-3 | 1.080 -> 1.026 | - |

Offsetting. Before (a), the held-out flip rows (chunk split, 631 rows) have sum |exact - est| = 53.6 and net sum (est - exact) = 27.0: the signed errors partly cancel in the total. After (a): sum |error| 19.2 (entering 22.6 -> 11.6, leaving 30.9 -> 7.6), net 4.6. Size split: sum |error| 42.6 -> 14.8. So the total ratios of 12.10 were hiding about 64% of the per-row error, and (a) removes most of it, though not all (about 36% of the summed absolute error remains).

Reading.
- (a) generalises, and it does so by construction: it has no fitted parameter, so the held-out tables are a direct test of the term. It removes most of the per-row error in both splits, on both classes, and it brings the sizes' totals from 1.15 / 0.95-1.08 to 0.96-1.03.
- The step size does not matter: max |c2(h=1e-3) - c2(h=1e-2)| = 5.6e-5 against max |c2| = 1.09. The tables use h = 1e-3 (the 1e-2 run gives identical numbers to the printed precision).
- The fitted corrections do not generalise. The factor fitted on chunks 0-9 (1.32 / 1.69) is wrong on 10-19 and makes the error worse (0.26 -> 0.51 entering). The size-split factor is about 1 (0.92 / 1.10) and changes nothing (0.248 -> 0.247). The linear map is unstable (90th percentile up to 3900). Both are rejected. Adding a fitted factor on top of (a) (c) gives 0.108 vs 0.115 on the size split, and worsens the chunk split (0.105 -> 0.629); no gain, so (c) is not recommended.
- Recommended: (a) only. It is a derived term from the head's second derivative, which costs two extra gradient evaluations per flip row (float64; the whole jump_rows run took 2-8 min per size on this CPU, and the HVP share of that time was not timed separately).

Limits (stated, not all measured).
- One layer (39), one expert (162), one dataset of 20 chunks, six sizes. The six sizes are not independent (the same rows, different perturbation size).
- The exact per-row change comes from the float32 head with engine-style rounding, as in 12.10. The noise floor of that per-row value was NOT measured. Flip rows with |exact| of order 1e-4 (the +-1e-3 sizes) have large relative errors for any estimator, so the medians are dominated by small rows; the 90th percentiles are shown for that reason. 3.4% of flip rows have exact = 0 exactly.
- H is taken with the roundings off (they are not differentiable at small h); the first-order estimate keeps the rounded base gradient. The engine's Q8/bf16 roundings are not in the second-order term.
- The offline expert path (1.84% per expert, 12.8) is still the source of the entering rows' y; 12.10's sensitivity band applies unchanged.
- Memory: each run's logged peak RSS (ru_maxrss) was 2.4-2.8 GB, above the 2 GB systemd scope cap, and the process was not killed. I did not verify that the cap is enforced for this process; the number is reported as observed.
- Operational: three of the first six launches (-1e-2, -3e-3, -1e-3) failed at argparse ("--tag -1e-02": a leading minus is read as an option). They were rerun with `--tag=`; the other three results are from the same code. No data was lost or edited.

Tests: `tools/router_grad/test_jump_term2.py`: 14 passed, 0 failed (14 checks: HVP exact on a quadratic, flip rows exact on the quadratic loss for single and dense perturbations, linear loss unchanged, fit recovers the relation and uses only fit rows, flip_stats on a hand case). `tools/router_grad/test_jump_term.py`: 24 passed, 0 failed.

## 14. The live router adapter: plan (15 Dec 2026, evening)

Updated after the jump-term result (12.10) and the decode score recording (12.11). Plain words first, then the stages.

**What the live learner is.** A small low-rank correction added to each layer's router weights, learned while the model is used: `W' = W + B A` (rank 1 today in the RDL1 file, `W + alpha b v^T`; rank 4-8 is the target, as in Millie 2's destination-router correction and SpecPrefetch's adapter). The model's own weights stay frozen. With no correction learned, the router is exactly today's router. The correction is kept in memory, saved to a side file next to the other learned files, and can be dropped at any time.

**What it learns from.** The jump-term signal (12.10): the loss change when the top-8 set changes, which the smooth router gradient cannot see. For a candidate expert near the boundary the estimate needs three things per row: the router's scores for ranks 9-12 (recorded now, 12.11), the candidate's output, and g_bo (how much the loss cares about the routed output). No label run and no extra check pass is allowed in the serving path: the estimate must come from numbers the engine already holds, and the update must cost less than it gains.

**Where the donor fits.** A donor expert is an extra row of the router: its score comes from the same adapter, from the same token state. When that row ranks into the top 8 the engine runs the donor expert through the return map. The same jump estimate prices the swap.

**Where we are (measured, 15 Dec):**

| Stage | State |
|---|---|
| 1. Right signal on recorded data | smooth+jump: measured/estimate 0.94-1.15 on six sizes (was 1.57-2.52). Per-row error 7-27%, entering rows overestimated, leaving rows underestimated; second-order correction under test (12.12) |
| 2. The engine records what the estimate needs | decode scores for ranks up to N<=16: done and verified (exact test: 3,920 of 3,920 tokens equal the served picks with stand-ins off; switch off is byte-identical on both 35B files). Not recorded: candidate outputs, g_bo |
| 3. Donor signal | return map: held-out R2 0.58 (layer 0) and 0.36 (layer 1) end to end, far above the nulls. A partial stand-in only |
| 4. Does a donor ever lower the host's loss? | NOT shown. The donor value test (section 13) is the next experiment, offline, before any engine work |
| 5. Learner step in the engine | not started. Needs: a cheap candidate-output estimate, g_bo from the live loss or a proxy, an in-memory low-rank update, a side file |
| 6. Router chooses donors per token | not started (only the fixed row of weight 0.1) |
| 7. Capability chooser and ledger of measured constants | not started (sections 10-11) |

**Gates (a stage does not start before the previous gate is passed):**
1. Donor value test: the donor's mapped output lowers the host's loss by more than the shuffled and mean nulls on held-out rows, at some weight, for a gate that costs nothing. If it does not, the adapter is trained on the host's own experts first and the donor row waits.
2. Candidate-output cost: the flip estimate must work with outputs that are cheap (a proxy, last layer first); measure the error against the exact outputs before building the learner.
3. Learner step: on the 20-prompt recording, a few steps must lower the loss on held-out prompts, with the exact-regime scorer unchanged when the adapter is empty.
4. Live: no slowdown on the discovery panel, no wrong answer on the 80 questions.

**Not decided here:** the layer set (last layer only first), the rank, the step size and the update interval (these come from the ledger of measured values, section 11, not from constants chosen by hand).

### 14.1 The donor is also a template for the host's own cold experts (user, 15 Dec evening)

The donor pool has two uses, not one:

1. **Additive donor row** (what the first pool does): the donor router picks a donor expert, its output is mapped back and added at a small weight. This brings the donor's knowledge in.
2. **Stand-in candidate for a host expert.** When the host's router asks for an expert that is not resident (not in VRAM, not in RAM), the engine today swaps in the closest *resident host* expert (stand-ins: rank rule, weight limit, learned sub-fit) instead of waiting for the SSD. A donor expert that sits in the RAM tier can be offered as one more candidate: the donor's mapped output (return map) stands in for the missing host expert when it is closer to what that expert would have produced than any resident host expert. The donor experts then work as *templates* for the 35B, some of the time.

Why this matters for the design: use 2 saves SSD reads and VRAM, which is the reason for HotRod's tiers, and it does not need the donor to add knowledge: it only has to be a good enough shape for an expert the host does not hold at that moment. The registry already has the columns for it (`source_model_id`, `source_layer`, `source_expert`: an expert whose source is another model's expert).

How it would be measured before any engine work (offline, on recorded data): the engine's sub-fit sampler records, for each stand-in event, the wanted expert e, the stand-in s, the rank, the input x, and the two outputs (ys for the stand-in, ye for the wanted expert) (tools: SampleReader, tests/core/subfit_samples_test.cpp). For those events compute the donor candidate's output from x through the fitted maps and compare the error `|ye - y_candidate|` with the error of the best resident host stand-in `|ye - ys|`. If the donor candidate is closer on a useful share of events (and close enough in absolute terms to be inside the stand-in error budget), use 2 is worth building: the stand-in learner then chooses among host and donor candidates by the same error measure. Nothing in this measure needs a hand-made capability table.

Open: the stand-in rules were tuned for a candidate set of resident host experts (ranks 3-7 with the weight limit `STRATA_ROUTE_WMAX`); a donor candidate has a different error scale (the return map explains 0.36-0.58 of the output variance on layers 0-1), so it would enter through the same learned error budget, not a fixed rule.

**The same rank and weight rules as the stand-ins (user, 15 Dec).** A donor candidate is a stand-in, so it is allowed only where a host stand-in is allowed today, and nowhere else:
- **Rank rule.** The experts at the top ranks stay exact (the served rule is stand-ins at ranks 3-7 with the edge handled as `STRATA_ROUTE_RESIDENT_RANKS=3-7`, `STRATA_ROUTE_RESIDENT_EDGE=1`). A donor candidate never replaces rank 1 or 2.
- **Weight rule.** A pick whose routing weight is above the limit stays exact: the stand-in weight limit by top-k (`STRATA_ROUTE_WMAX`, 0.099 on a top-8 router; none on top-10). A donor candidate is offered only for a pick below that limit, so the error it adds is bounded by the same weight.
- **Exacts are never touched.** A resident or high-weight expert is computed exactly whatever the pool holds.
- **Same budget.** The donor candidate competes under the same learned stand-in error budget (the sub-fit rule), so a donor expert wins a slot only when its error is lower than the host candidates' and inside the budget.
- **Measure.** The offline test of 14.1 uses only the events the stand-in rule allows (ranks 3-7, weight below the limit), because those are the only places a donor stand-in could act. Rows outside that domain are not part of the comparison.
- **Note:** the additive donor row uses weight 0.1 at a fixed layer; it is a different mechanism (it adds to an exact result) and is not under this rule.

### 14.2 The goal in one line, and what is measured (user, 15 Dec; speed bar corrected the same evening)

**Retain the speed while bringing in the donor's intelligence.** The speed cost of using the donor is EXPECTED and is NOT limited by a bar: for most tokens the speed is the 35B's, and where the donor is needed the speed may fall toward the donor's own (about 20 tok/s for Qwen3.8-Flash-Next on this card). What is measured:
- **Speed is reported as a distribution, not a limit:** per request and per window, the share of decode that runs at the host's speed and the share slowed by donor work (CPU compute, SSD reads), for each arm (off, fixed row, pool), on the 10-question discovery panel (host alone 112-119 tok/s), the prose test (about 75 tok/s) and the hard questions. The fixed layer-0 row costs about 8% today (114 against 124 tok/s on the hard questions): that is a data point, not a bar.
- **Intelligence gained is the pass condition:** more right answers than the host alone on the questions the host misses (d089, and d081, d082, d083, d091, d133 which do not finish within 12,000 tokens in any arm today), no new wrong answer on the 80 discovery questions (a wrong exact answer disqualifies a setting whatever its speed), and offline a lower loss on held-out text (the donor value test, 13).
- **Consequence for the design:** the slow path should be taken only when the donor is asked for (the same rank and weight rules as the stand-ins, 14.1, and a learned demand signal later), so the average stays at the host's speed while the answers that need the donor pay for it. A pool that is always on for every token is not the target.
- **The router decides the demand (user, 15 Dec):** the goal is work done better than the 35B alone can do. For the easier tasks the router by itself keeps to the 35B's own experts (the donor path stays idle, the speed stays the 35B's); for the very difficult ones it gets help from the donor. So "when is the donor needed" is a learned decision of the router, made token by token from the signals the engine already holds (the margin and entropy of the host router, the jump-term price of a donor candidate, 12.10-12.12), not a switch set by hand per task or per question category.

### 14.3 Later: loop passes on demand (user, 15 Dec evening)

For later, not for now. The same router that decides when the donor is needed can decide that a particular decode needs MORE DEPTH: it adds layers as extra loop passes (the engine's loop machinery already runs a layer range twice: loop types 1-6, `--loop-auto`, the pass-2 planner, `docs/SPEC-loop-pass2-planner.md`, `docs/SPEC-loop-speed.md`, `docs/OWN_MODE_LEARNER.md`), and it chooses the experts of the extra passes itself (host experts, or donor experts recruited under the rules of 14.1). Same principles as 14.2: easy tokens take no extra pass and keep the 35B's speed; the hard ones pay for the extra depth; speed is reported as a distribution, not limited; intelligence gained is the pass condition. It repurposes the existing loop pipeline (no second loop mechanism), and it needs the demand signal of the live adapter (14, 16) first.

## 15. Router training: the window expert chooser (15 Dec 2026, branch router-train)

**Plain words.** Given the attention window of a token at an attention layer, and the token's router input, the chooser says
which experts of that layer the model will pick over the next W tokens. The answer is a set: the top-N of 256 scores, with N the
cache budget. It exists so that the next window's experts can be fetched from the SSD and placed in RAM or VRAM before the
engine needs them. It is the offline warm start of the live learner adapter (§14): the frozen router, then the adapter parts.

**Task (as implemented, tools/router_train/).**
- Input for layer L (an attention layer: 3, 7, ..., 39) and token t of a request: x_t (the router input of L, H = 2048 for the
  35B, float16 storage), w_t (the head-mean attention of t over the last M = 40 positions of the same layer, float16), and the
  layer (one cell per layer, §15.2). No new record is needed beyond the existing ATTNW window (§12.13).
- Target: the SET of the model's own picks (the recorded top-8 ids of the router at L) for tokens t+1..t+W of the same request,
  W in {1, 4, 8}. Multi-hot over 256 experts; the union of the window's picks. Self-supervised: the labels are the model's
  own choices. `window_targets` in model.py; rows whose window runs past the request end are not used.
- Output: a score per expert of layer L. The chosen set = top-N, N in {8, 16, 32, 64}.
- Loss: binary cross entropy with logits, averaged over the batch and the 256 experts. Why BCE: the output is a set, not one
  choice; a softmax would spread its mass over the 8W experts of the window and make them compete, while BCE gives each expert
  its own probability of being in the window, and the top-N of those is the set.
- Metric: recall@N = |true set and top-N| / |true set|, averaged over rows. Placement (cold start per request and layer): the
  windows of W tokens start at 0, W, 2W, ..; at each start the cache is the top-N predicted set; the picks of the window's
  tokens are hits or misses. The same accesses through an LRU cache of N experts give the LRU miss rate (misses / accesses).

**Data (tools/router_train/build_dataset.py).** The trace is attnw_test/trace.rtr2 (the current recorder, 20 prompts, prefill
only). It gives 126,600 rows: 10 attention layers x 12,660 prompt tokens. Shards: one file per request, 532 MB in total (budget
3 GB), float16 for x and w. Split by request, seeded (seed 0): train 14 requests [1, 2, 4, 6, 8, 9, 10, 11, 12, 13, 15, 16, 18, 19],
validation 3 [3, 14, 17], test 3 [5, 7, 20]. Sanity: the model's own router (the GGUF tensors blk.<l>.ffn_gate_inp.weight,
F32, read with the gguf package) reproduces the recorded top-8 on 256 rows of every attention layer, exact (agreement 1.0 on all
ten). The recorder writes the attention window at PREFILL only (trace_reader.py, the ATTNW record follows the prefill record):
decode-time attention is not recorded, so this training uses prompt rows only.

**Model (tools/router_train/model.py), on aar_router.py.**
- g = (1 - alpha) W_r x + alpha phi(w) A + b, alpha = sigmoid(G [x || phi(w)]), phi(w) = [w || log(1 + |rfft w|)], M' = 61.
- W_r is the model's own router of the layer, FROZEN (AarRouter train_router=False). The model's weights are never changed.
- G is factored (rank 32, Linear(2109, 32, no bias) then Linear(32, 256)): the full G of AarRouter is 540k per layer.
- Trainable: A (61 x 256), G (factored), output bias b (256), per layer: 91,808 each, 918,080 for ten layers (under the 5M cap).
  The frozen copies are 5,242,880 (not trained, not counted).
- INIT: alpha = 0.5 for every expert (the second gate layer is zero with bias 0), A = 0, b = 0. Not exact alpha = 0, because
  AarRouter's exact init gives every gradient to A and G zero (aar_router.py). At this start the scores are 0.5 W_r x, so the
  chooser ranks experts exactly as the model's router does (the top-N equals the own router's: tested), and every trainable part
  gets a nonzero gradient (test_every_trainable_part_gets_gradient).
- The layer id is implicit: each layer has its own cell.
- x-only baseline: the same model with w = 0 (phi(w) = 0): the gate sees x only (use_attn=False; --no-attn).

**Donor columns (open for later, §14 gates).** Every expert's score depends only on its own rows: W_r[e] (frozen), A[:, e],
up.weight[e], up.bias[e], b[e]; the shared inputs and the shared bottleneck `down` mix no experts. So donor experts are appended
as extra rows after the 256 host experts with `append_experts(model, n)`: the new rows start at score 0 (no effect on the host),
their W_r rows are set from the donor's mapped router rows, and only they are trained. Host columns are bit-identical before and
after (test_donor_columns_do_not_change_host_scores). Tonight's labels are only the host's own next-window experts. Donor labels
(the router prefers the 35B's own experts for generic tasks and recruits donor experts for difficult or specialised ones)
come from the donor value test and the jump-term price (§13, §12.12), which do not exist yet.

**Adapter file (for the engine side later).** `save_adapter` writes adapter_W<w>[_noattn].npz (float32 arrays: cellNN_A, _down,
_up_w, _up_b, _b, one set per attention layer) and .json (format, layer ids, M, M', rank, H, host and donor counts, use_attn,
the combine formula, the init, the split, the seed, the best step and score). The model's own router is not in the file: the
engine keeps it, and the adapter is added to it. The resumable training state (Adam, step) is a separate file, last.pt.

**Training (tools/router_train/train.py, run_all.sh).** One layer per step, batch 256 rows drawn without replacement inside the
layer; the batch order is a pure function of (seed, epoch), so a resumed run takes the same batches (test_resume_gives_the_same
_loss_curve). Adam, lr 3e-3. Evaluation every 500 steps on all validation rows: BCE, recall@N for N = 8, 16, 32, 64, the mean
alpha. Early stop: the score (mean recall over the four N) must rise by more than 1e-3 within 12 evaluations; the adapter of the
best score is written at every new best. Measured speed on this CPU: about 3.3 ms per step (batch 256, 4 threads).

**LEAKY, request-level split (superseded, see the corrected section below): baselines before training (validation requests 3, 14, 17; recall@N, and the placement miss rate miss@N).** Full tables are written by eval.py to /mnt/nvme/strata-data/qdh/router/train/ (eval_W<w>_<split>.txt) after the runs.

| W | method | R@8 | R@16 | R@32 | R@64 | miss@8 | miss@16 | miss@32 | miss@64 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (a) frequency | 0.201 | 0.284 | 0.416 | 0.626 | 0.799 | 0.716 | 0.585 | 0.374 |
| 1 | (b) own router, token t | 0.403 | 0.536 | 0.649 | 0.757 | 0.597 | 0.464 | 0.351 | 0.243 |
| 1 | LRU, same N | | | | | 0.700 | 0.476 | 0.306 | 0.145 |
| 4 | (a) frequency | 0.145 | 0.220 | 0.348 | 0.564 | 0.799 | 0.716 | 0.584 | 0.374 |
| 4 | (b) own router, token t | 0.255 | 0.376 | 0.498 | 0.634 | 0.666 | 0.551 | 0.438 | 0.319 |
| 4 | LRU, same N | | | | | 0.700 | 0.475 | 0.305 | 0.144 |
| 8 | (a) frequency | 0.116 | 0.184 | 0.306 | 0.519 | 0.799 | 0.715 | 0.583 | 0.373 |
| 8 | (b) own router, token t | 0.193 | 0.301 | 0.423 | 0.569 | 0.692 | 0.579 | 0.467 | 0.347 |
| 8 | LRU, same N | | | | | 0.699 | 0.474 | 0.305 | 0.144 |

Note the LRU column is reactive: it has no look-ahead, so it is only a reference for the cache policy, not for prediction.

**Results.** Trained models and the x-only baseline: the results table is appended to this section when the runs finish, from
/mnt/nvme/strata-data/qdh/router/train/eval_W<w>_test.txt (and the training log train.log).

## 16. Live attention features and the live adapter update (design study, 15 Dec 2026; no engine change)

*Question (owner): why can the router not get the attention values live and train live, instead of from recordings?*

**Short answer.** It can, and the engine already does most of it: the look-ahead learner (LAL1) labels, trains, checks and saves
itself in the serving process, with no offline pipeline. What is missing is one output: the head-mean attention window of a
query over its last M positions, which is produced today only in the prefill loop as a measurement. Recordings are not needed to
*start* a live learner (an empty adapter is exactly the model's router). They are needed to decide, before the decode kernel is
built, whether the attention input helps at all, and to give fixed inputs for regression tests.

*Tags: READ = seen in the code at the file:line given. INFERRED = reasoned from that code or from arithmetic, not measured. Nothing
here was built or run.* Geometry used: the 35B (`kQwen4Geometry`, include/strata/core/geometry.hpp:83-108): 40 layers, 10 QSA
(attention) layers at every 4th, 16 query heads, 2 KV heads, head_dim 256, n_embd H = 2048, 256 experts, top-8; M = 40.

### 16.1 Where the window weights could come from on the decode path

- READ: the only producer is `attnw_kernel` / `attn_window_record` (src/prefill/kernels.cu:2983, 3043), launched from the prefill
  layer loop (src/prefill/prefill.cpp:4952-4960). src/core/verify.cpp has no reference to it (grep count 0), so neither the verify
  window nor the decode step produces a window.
- READ: decode attention enters `qsa_decode_attn_step` (src/core/layer.cpp:1392-1394) on the fast path; otherwise the gather and
  `qsa_attend_step` path (layer.cpp:1395-1410), and `native_flash_attn_short` (layer.cpp:1400, context <= 256) is a third kernel.
  The verify window calls `qsa_decode_attn_batch` / `_slots` / `_rows` (src/core/verify.cpp:5354, 5381, 5400, 5426); the MTP
  drafter calls `qsa_decode_attn_batch` (src/core/mtp.cpp:1785).
- READ: the kernel is `attn_chunk_body` (src/kernels/cuda/qsa_decode_attn.cu:155). Each block takes 64 cells of one KV head and
  scores the G = 8 query heads of that KV head (score stores at lines 236, 263, 275), takes the chunk max and exp-sum per head
  (280-289; `sp` is overwritten by exp at 286), then the values (292-). `attn_merge_kernel` (756-776) turns the chunk partials into
  each head's global max M_h and sum L_h and the output. **M_h and L_h are not stored**, and probabilities exist only
  transiently in LDS (`sp[G][64]`).
- READ: the selection width is `min(n_kv, idx_top_k + idx_block - 1)` = min(n_kv, 2051) (include/strata/kernels/qsa.hpp:133-136).
  Below 2051 cells every cell is selected, so all 40 window positions are present. Above it, the selection is top-k over 4-cell
  blocks (include/strata/kernels/qsa_select.hpp header). I did not find a rule that forces the newest blocks in. INFERRED: past 2051
  cells some window positions may be absent and get weight 0, which is the convention `window_probs` already uses
  (tools/predictor/attnw_reference.py:40-43).
- READ: the chunk kernel has several dispatch variants (`launch_chunks_batch`, qsa_decode_attn.cu:995-1088): lane-cell scoring
  (1029), gfx906 query swizzle, `attn_chunk_q8_v3_kernel` (376, used when `attn_v3_on()`), the pre-75 build variant (602), and the
  tensor-core split path (src/kernels/cuda/qsa_prompt_attn.cu:2240, opt-in via STRATA_QSA_SPLIT_ATTN). Each has its own score store
  (263/275 default, 236 lane-cell, 441 q8 v3, 680/702 pre-75). Which one serves the 35B depends on env and KV format: not determined.

**Cost per token per QSA layer (INFERRED from the geometry; Q4 KV at 0.5625 B per element; W = 2051 selected cells).**

| Way to get the window | extra MAC | extra K bytes read | extra output |
| --- | --- | --- | --- |
| Current decode attention (reference) | 16.8 M (scores + PV) | KV 1.18 MB | none |
| `attnw_kernel` as written: full softmax over the selection, per query head | 8.4 M (50% of the attention) | 4.7 MB (K re-read per query head: 8x the K-only traffic of the current kernel, 0.59 MB) | 40 floats (head-mean) |
| Window scores only, given M_h and L_h per head | 0.16 M (0.29% of the layer's ~55 M weight MAC) | 11.5 KB standalone | none |
| **Fused into `attn_chunk_body`**: window cells' raw scores stored while the chunk holds them | 0 beyond the scores already computed | 0 | 16 x 40 floats = 2.56 KB per token per layer, then a finalize pass (16 x 40 exps) |

Layer weight work for scale (INFERRED): attention projections 27.3 M MAC, MoE 28.3 M MAC (top-8 plus shared, n_ff 512) per token.

**Graph capture.** INFERRED: yes. The fused store is predicated on `steps[kStepPos]`, which is device memory (include/strata/kernels/qsa.hpp:157);
the grid and M are fixed; the buffer is fixed-size and cleared with a fixed-size memset. The QSA layer is already captured with
capacity-sized grids and device-side counts (src/core/layer.cpp:1376-1384, qsa.hpp:138-150). The standalone `attn_window_record`
launches without a host sync, but its `check()` (kernels.cu:3056) is not verified for capture.

**Buffers.** Raw window scores `[n_q][n_head][M]` fp32, 2.56 KB per token per QSA layer, written by the chunk blocks (each window
position belongs to exactly one chunk, so the writes do not race). Initialise to -FLT_MAX so an absent position gives exp = 0.
The finalize pass reads the chunks' `part_m` / `part_l` (layout at qsa_decode_attn.cu:995-1010) exactly as the merge does, so the
merge kernels (v1 and v2) need no change. Output: w[m] = (1/n_head) sum_h exp(raw[h][m] - M_h) / L_h. This is the same arithmetic
as `attnw_kernel`'s (kernels.cu:2983-3037), with the normalisers taken from the merge instead of recomputed.

Recommendation: fused store plus a separate finalize kernel, first for one variant (the default `attn_chunk_kernel` path); the other
variants fall back to `attn_window_record` or are refused while the switch is on.

### 16.2 The live label and the ring buffer

- READ: the learner's per-visit state is `LaLearn` (src/kernels/cuda/native_router.cu:3365-3450): `x [V][8][H]` (each visit's
  input), `lab [V][8][NE]` (each visit's label), `pred`, `u`, the rank and score counters. Allocation: native_router.cu:3501-3560.
- READ: the input is the layer's post-mix state, `mixed_ + tb*N` (src/core/verify.cpp:5612), saved to `s.x` at
  native_router.cu:3722-3741. The label is this layer's router logits, `logits_ + tb*NE`, copied at verify.cpp:5793-5797
  (`la_learn_label`, native_router.cu:3818-3834).
- READ: targets are the visits 1, 2 and 4 layers ahead (native_router.cu:2886), inside the same window (`la_learn_set_pairs`,
  verify.cpp:4291). **So the layer-ahead label is produced in the same window** (the window runs all layers); no ring is needed for it.
- READ: the batch runs after the window on a side stream (`la_learn_post_launch`, native_router.cu:3986-4012); the next window waits
  on its done event (`la_learn_pre_launch`, 3847-3877). The pipelined variant (`STRATA_LA_LEARN_NEXT=2`) keeps `kLaCopies = kLaIn + 1 = 4`
  input copies (native_router.cu:2900-2901) and a 4-word host ring (2903). That is a ring of 3 windows, already built.
- **For a label one window later** (the owner's "next window's experts"): the pipelined copies provide the delay. The buffer
  holds the window's x, label and attention window until the next window's picks arrive.

**Size.** INFERRED from the shapes:
- per token per layer, learner: x 8,192 B + label 1,024 B = 9,216 B (fp32);
- per token per QSA layer, attention window: 2,560 B raw (or 160 B head-mean);
- one 8-token window, 40 visits: x + label 2.95 MB; four copies (pipelined) 11.8 MB; the attention windows add 205 KB per window
  (10 QSA layers x 8 tokens x 2,560 B), 0.8 MB with four copies.

**Reuse.** One more buffer `[V][8][n_head*M]` beside `x` in `LaLearn`, written next to `xsave` in `la_learn_forward_at`, copied with
`la_learn_label`, and indexed by the same visit as `lab`. Nothing new in the scheduling: the existing copies, words and events carry it.

### 16.3 The live update step

- READ: the learner already holds a low-rank correction per (layer, dist) over the router input: slots 1-3 are ranks 4, 8, 16,
  `B(Ax)`, with slot 0 the plain router (native_router.cu:2862-2868, `la_rank` at 2910). Per set: A (r x H), B (NE x r), AdamW moments
  (LaLearn, 3371-3380).
- READ: one batch per window runs the kernels in this order: rank, score, prep, grad, upd_b, upd_a, decide, reinit
  (native_router.cu:2866-2869).
- READ: training runs only when a set is due (`la_cadence::launch_needed`, native_router.cu:3944 and 4004); a frozen leader trains
  every 4 windows, rising to 16 (include/strata/kernels/la_cadence.hpp:29-30 and `frozen_period`).
- READ: the online tuner's rule is "a candidate must be faster by 3% (`min_gain` 0.03, include/strata/core/online_tuner.hpp:62) and pass a
  one-sided 1% paired test"; it is applied to knob settings timed on decode windows (src/program/generate.cpp:12320-12323), not to
  learner quality. The learner's own wait counters (`win_pending`, `win_waited`, `wait_ms_total`; native_router.cu:3423-3424, 3857)
  are the speed guard on the serving path.

**Costs (INFERRED from the shapes, Nsd = 3 x 40 = 120 sets).**
- The AAR form (tools/predictor/aar_router.py, `count_params` at 44-55): M' = 61 with the DFT bins; dense G = E x (d + M') gives 555,776 new
  parameters per attention layer (A 15,616, G 539,904, bias 256), plus a 524,288 router copy; ten layers 5.56 M. Section 15 in the
  working tree (another agent's, uncommitted) describes a factored G of rank 32 with 91,808 trainable parameters per layer.
- Rank-r slot over [x]: r(H + NE) params: 9,216 (r=4), 18,432 (r=8), 36,864 (r=16). All three slots: 64,512 per set; with AdamW m and v:
  774 KB per set, 93 MB for 120 sets.
- Attention slot over [w] only: r(M' + NE), 1.3 to 5 K params.
- FLOP: a rank-r slot forward is 2r(H + NE) = 18.4 K (r=4) per token; forward plus backward about 3x. One training window of all
  sets: about 372 MFLOP, 46 MFLOP per token, 0.8% of about 6 GFLOP per token of a 3B-active model. The batch runs on the side
  stream, so it adds GPU work only in trained windows (the cadence above).
- Where: the side stream, after the window's end event, never the stream the host waits on (native_router.cu:3371, 3986-4012).

**Guard.** INFERRED: the existing wait counters and the cadence bound the cost. A slot whose cost exceeds its gain should park, as
the design's section 11 rule says, and the on/off setting of any new slot is a single knob for the online tuner's 3% test.

### 16.4 The held-out check without a separate pass

- READ: the score is prequential. `la_b_score_k` is "the prequential score" (native_router.cu:3097-3099), and it runs in the batch before
  the training kernels of the same window (order at 2866-2869). Each window's picks are scored by the weights trained on earlier windows.
- READ: the decision (`la_decide_one`, native_router.cu:3218-3221): a candidate replaces the leader when it beats it by a Newcombe 90%
  interval on at least 200 picks (`kLaMinPicks`, 2893); a (layer, dist) freezes after 2000 picks without a change (`kLaFreezePicks`,
  2893); a reset happens when the plain router (slot 0) beats the leader over the recent 500 picks (`kLaRecPicks`, 2893; counters at 3305-3309).
- READ: the rollback target is the empty adapter. `la_b_reinit_k` (native_router.cu:3337-3346) zeroes B and the moments and draws A
  afresh. The correction is added to the router GEMV, so B = 0 gives the plain router (src/core/verify.cpp:4410-4411, "p0 (the router GEMV's
  logits) + correction"). INFERRED: this is the rollback, and it is exact.
- READ: the file. `la_save_inst` writes header `LAL1`, version, L, H, NE, K and the model fingerprint lo/hi (native_router.cu:4276-4300),
  in a temporary file then a rename. It is written at request end (`la_learn_request_end`, verify.cpp:4371-4378; generate.cpp:20563,
  20702) and loaded at start, from `predictor-<fingerprint hex>.bin` beside the profile directory (generate.cpp:15218-15220). A file
  of another model is refused (native_router.cu:4350). The online tuner's file, `online-tune.txt`, is keyed the same way
  (generate.cpp:12358-12375; include/strata/core/learned_identity.hpp:43-48).
- Proposed: an attention slot in the same LAL1 structure (a new version), with the same score, decide and reinit kernels, saved
  beside the same predictor file. No second check pass.
- Limit: today the learner only drives loading (design section 3). Its score measures prefetch accuracy, not output quality. Quality
  risk starts when committed picks use the adapter (design section 14, gate 4).

### 16.5 Why recordings still help

- **Warm start is not needed for safety.** An empty adapter is the plain router, so a live start cannot lose quality; it only delays
  the gain (INFERRED from 16.4). The LAL1 file already gives a warm start across restarts.
- **Measure before building.** The recordings give a fixed set on which the same rows are scored with and without the attention input
  (the RTR2 ATTNW records and `read_attnw_records`, tools/predictor/aar_router.py:107-117). A live run has no counterfactual, and
  sampled runs differ, so a with/without comparison needs replay (INFERRED).
- **Regression tests.** Fixed inputs give bit-exact checks (the existing parity harnesses use synthetic data, for example
  src/kernels/qsa_prompt_attn_parity.cpp).
- **What would make them unnecessary:** (1) the decode window kernel agrees with the prefill recording on the same tokens (stage 1
  gate); (2) live prequential recall with the attention slot beats the no-attention slot beyond the Wilson noise; (3) a replay
  harness that reproduces a live window bit for bit, so regressions do not need the file.

### 16.6 Staged plan

Decision first: the offline with/without-attention recall (the run described as tonight's) decides whether stages 1 to 4 start.
If the attention input does not raise recall on the recordings, none of them is built.

| Stage | What | Exit gate | Existing mechanism repurposed |
| --- | --- | --- | --- |
| 1. Decode window, record only | store window raw scores in `attn_chunk_body` (default variant) behind `STRATA_ATTNW_DECODE=M`; finalize kernel after the merge; other variants fall back to `attn_window_record` or are refused | (a) decode w equals `attnw_reference.py` within 1e-4 on synthetic inputs; (b) decode w equals the prefill recording on the same prompt rows; (c) switch off: output bytes identical; (d) window overhead below 1% of window time, measured, else park | `attn_chunk_body` (qsa_decode_attn.cu:155), `attn_merge_kernel` (756), `launch_merge_batch` (1090); trace writer `router_trace_attnw` (src/core/expert_source.cpp:7432); `window_probs` (attnw_reference.py:40); `read_attnw_records` (aar_router.py:107) |
| 2. Ring and join | add the `[V][8][n_head*M]` buffer to `LaLearn`, written with `xsave` and `lab`, copied with the pipelined copies for a next-window label | the buffer's rows equal the trace records bit for bit over the 20 prompts; with the switch off the LAL1 file is byte-identical | `LaLearn` (native_router.cu:3365), allocation (3501), `la_learn_forward_at` (3722), `la_learn_label` (3818), copies (2900) |
| 3. Live update | an attention slot (rank r over [x, w]) in LAL1, trained by the existing batch; saved in the same predictor file; rollback to B = 0 | (a) on the recordings the held-out recall with attention beats the no-attention slot beyond the Newcombe noise; (b) live: the wait counters stay near zero and tok/s is unchanged on the discovery panel; (c) an empty adapter is bit-identical to the plain router | `la_b_score_k` (3099), `la_decide_one` (3218), `la_b_reinit_k` (3337), `la_save_inst` (4276), `la_learn_request_end` (verify.cpp:4371) |
| 4. Donor columns | donor rows in the same adapter (the donor's mapped router rows, as in the chooser's donor design) | the donor value test of design section 14, gate 1, passes first | the donor row (`STRATA_QDH_ROW`) and section 14 gates |

**Smallest first step:** stage 1, default variant only, recording only, no learner change. Its gates (a) to (c) need one GPU session and
no model change.

### 16.7 Stage 1 as built (recording only; switch STRATA_ATTNW_DECODE; nothing compiled or run by the author)

Built on branch decode-attnw from router-train 8a6c0ca08. Nothing was compiled, run or measured by the author; the gates of 16.6 are the main session's.

**Switch.** `STRATA_ATTNW_DECODE=M` (M 8..64; unset = off). It needs `STRATA_ROUTER_TRACE=<trace>` (otherwise one stderr note, off).
Debug: `STRATA_ATTNW_DECODE_DUMP=<file>` with `STRATA_ATTNW_DECODE_DUMP_LAYER=<l>` (default: the first recorded layer) and
`STRATA_ATTNW_DECODE_DUMP_N=<rows>` (default 4). The dump runs only on an eager window (a captured window skips it with one note).

**Where it is computed (READ: the code as built).**
- Kernel (src/kernels/cuda/qsa_decode_attn.cu, after `launch_merge_batch`): `attnw_window_kernel<G, KV_MODE>` (one block per query row, 256 threads).
  It does not touch the attention kernels. It reads the chunk partials the attention call already left in its scratch (part_m, part_l, the
  inputs of attn_merge_kernel, 756-780), computes M_h and L_h per head with the merge's own expressions, recomputes the score q.k * scale of
  each window cell (the same load8 dequantisation as attn_chunk_body), and forms p = exp(s - M_h) / L_h; output w[m] = (1/n_head) sum_h p.
  Chosen over storing M_h and L_h from the merge: the partials are already in memory, so the attention kernels and their argument lists are
  unchanged. Entry points: `qsa_decode_attn_window` and `qsa_decode_attn_window_refusal` (qsa_decode_attn.cu, after qsa_decode_attn_batch;
  declared in include/strata/kernels/qsa_decode_attn.hpp), and `qsa_decode_attn_window_dump_k` for the debug dump.
- Call sites (src/core/verify.cpp): after each decode attention call of a QSA layer, in all four branches of the decode attention:
  rows (`qsa_decode_attn_batch_rows`, ~5497), slots (~5532), per-row batch (~5546), and the main path (~5572, one call for the n rows).
  Batch branches use one call per row over that row's own pools; the main path one call for the group.
- Per layer buffers (verify.cpp, Verifier members in verify.hpp next to rs_n_): h_aw_ [layers][max_t][M] floats and h_aw_pos_ [layers][max_t],
  host-mapped, allocated only when the switch is on (init, after the router-score block).
- Hand-off (verify.cpp `attnw_dispatch`, 4 pool-call sites next to the STRATA_ROUTER_TRACE_SCORES hand-offs): the pool call of layer l gets
  the rows' windows through `expert_dispatch_set_attnw`; the pool (src/core/expert_source.cpp, `expert_pool_dispatch_multi`) writes one RAD1
  record right after the RTR1 and RSC1 records of the same call, with the same step.

**Side files.** `<trace>.attnwd`, magic RAD1 (reader tools/router_grad/rad1.py):

| part | layout |
| --- | --- |
| header | `u32 "RAD1"` (0x31444152), `u32 M` |
| record (one per pool call of a QSA layer) | `u32 step`, `u16 layer`, `u8 n_tok`, `u8 0` |
| per token | `i32 pos`, `f32[M]` (head-mean probability over positions pos-M+1..pos, oldest first) |

Bytes: 8 + n_tok * (4 + 4M) per record; per token per QSA layer 4 + 4M = 164 B at M = 40 (the 160 B of 16.2 plus the position).

Debug dump `AWD1` (written by attnw_dump_row, verify.cpp): header `"AWD1"`, `u32 M`, `u32 n_head`, `u32 n_kv_head`, `u32 head_dim`, `u32 0xFFFFFFFF` (read to EOF);
per row: `u32 layer`, `i32 pos`, `u32 width`, `i32 ids[width]`, `f32 q[n_head][256]` (as the attention read it, rotated where the KV is),
`f32 k[width][n_kv][256]` (the selection's K rows, dequantised as the attention reads them, in ids order), `f32 w[M]` (the kernel's output).

Checker: tools/router_grad/check_attnwd.py reads RAD1 and the dump, computes tools/predictor/attnw_reference.py for each dumped row
(K placed at its cell id), and prints the max abs error of the dump's w and of the RAD1 row with the same (layer, pos). Exit 0 at 1e-4.

**Deviations from 16.6 (the code forced them).**
- The RAD1 file is NOT aligned j-th to j-th with the trace: the trace has one record per MoE layer, RAD1 one per QSA layer. Join by (step, layer).
- M_h and L_h are not stored by the attention kernel: they are recomputed from the chunk partials in scratch (see above). The attention kernels are unchanged.
- Cells vs positions: the window assumes cell id == position. Refused at init when any QSA state has kv_mode != 0 (KV streaming or ring).
- The per-layer buffers replace one shared buffer, so no host read can race a later layer's write.

**Variants (qsa_decode_attn_window_refusal, qsa_decode_attn.cu).** Covered: the default chunk kernel (attn_chunk_kernel, the
launch_chunks_batch path with no variant env set). Refused with one line at init (the switch is then off): STRATA_ATTN_LANECELL=1
(lane-cell scoring), pre-sm_75 or STRATA_ATTN_DAILY=1 (attn_chunk_kernel_pre75, on a card below sm_75 too), STRATA_ATTN_V3 on INT8 KV
(attn_chunk_q8_v3_kernel, Turing with STRATA_SM75_PERF), STRATA_QSA_SPLIT_ATTN (qsa_decode_attn_split), and on HIP the gfx906 query swizzle.
Shapes outside the compiled instances (G 8 or 12, head_dim 256) and M outside 1..64 are refused too. The 35B serving config's variant and
KV format were NOT determined here: the main session must read the serving env (see 16.8).

**Guards (default path unchanged).**
- Switch unset: `router_trace_attnw_decode_m()` returns 0 without touching the trace (expert_source.cpp); Verifier::init sets aw_M_ = 0.
- Every new call site is `if (aw_M_ > 0)` (verify.cpp: init, free list, 4 record sites, 4 dispatch sites, 4 clears). No allocation, no launch.
- The pool call reads one thread-local pointer (`t_aw_w`, null when off) before anything else; the writer runs only when it is set.
- No existing kernel body or argument list changed; `attn_chunk_body`, the merge kernels and the split/lane/v3/pre-75 kernels are untouched.
- RouterTrace gains `fa` (null when off); the RTR1 and RSC1 writers are unchanged.

**Graph capture (INFERRED from the code).** The window kernel: fixed grid n rows, device step table, no host sync, no allocation. The
record call runs inside record_window, so it is captured with the window. The per-layer `aw_have_` flags are set at capture time, which
is fine because every QSA layer records in every window. The dump does host syncs and is skipped under capture.

**Cost.** Per row per QSA layer: M * n_head * 256 fused multiply-adds (164 K at M 40, 16 heads), plus one extra launch per call (fixed grid),
and the chunk partials read again (n_chunks * n_head * 2 floats). No timing counter was added (the design's cudaEvent counter was not
built). The 1% overhead gate (16.6 (d)) is NOT measured.

**What is not verified.**
- Nothing compiled or run. The C++ was re-read; a brace and parenthesis count of the added lines balances (the one `};` on the
  hosts list is a modified line whose opening brace is unchanged).
- The kernel against attnw_reference.py (gate (a)); the dump checker was self-tested on synthetic data only (exact pair passes, a 0.05
  perturbation fails).
- Which decode branch the 35B serving config takes (solo or batch; the rows/slots/per-row branches need batch_rec_).
- The layer index of the pool call at one batch site (verify.cpp ~10798 passes `lb_ + k`, the recording uses the loop's layer): not checked.
- The host reads RAD1 rows at the pool call, after the GPU has finished that layer's attention. This relies on the same ordering RSC1 relies on.
- Whether cell id == position holds in every serving config (only kv_mode is checked at init).
- `expf` in the window vs `__expf` in the merge: differences are at the 1e-7 level, expected inside 1e-4.
- Past 2051 selected cells: the kernel gives weight 0 to window positions not in the selection (the prefill convention); the selection rule was not read in full.
- M_h and L_h from the partials: the kernel reads `part_m` and `part_l` of the same call; the scratch must not be reused in between (true on the same stream).

### 16.8 What could not be determined

- Which kernel variant and KV format the 35B serving config uses (the dispatch depends on env and pools).
- Whether the cell ids stay equal to logical positions under KV streaming (the window code assumes this; attnw_kernel's comment says
  "ascending logical cells (= positions)", src/prefill/kernels.cu:2996). Not checked in the streaming path.
- Whether the newest blocks are always selected past 2051 cells (I did not read `qsa_block_topk` in full).
- Any timing: nothing was built or run.
- The result of the offline run described as tonight's (with and without attention): not in the repository.
- The AAR paper beyond the report summary in section 4a.

**LEAKY, request-level split (superseded): trained results (15 Dec, test requests 5, 7, 20; recall@N, and miss@N the placement miss rate; from eval_W<w>_test.txt).**
Single seed, 3 test requests: no confidence intervals were computed, so differences under about 0.02 are not established.

| W | method | R@8 | R@16 | R@32 | R@64 | miss@8 | miss@16 | miss@32 | miss@64 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | attention window | 0.743 | 0.841 | 0.891 | 0.935 | 0.257 | 0.159 | 0.109 | 0.065 |
| 1 | x only (no attention) | 0.725 | 0.847 | 0.888 | 0.927 | 0.275 | 0.153 | 0.112 | 0.073 |
| 1 | own router (b) | 0.363 | 0.493 | 0.607 | 0.719 | 0.637 | 0.508 | 0.393 | 0.281 |
| 4 | attention window | 0.333 | 0.600 | 0.822 | 0.915 | 0.587 | 0.338 | 0.148 | 0.068 |
| 4 | x only (no attention) | 0.314 | 0.576 | 0.830 | 0.915 | 0.610 | 0.360 | 0.141 | 0.068 |
| 4 | own router (b) | 0.229 | 0.342 | 0.460 | 0.596 | 0.708 | 0.595 | 0.487 | 0.365 |
| 8 | attention window | 0.226 | 0.428 | 0.714 | 0.893 | 0.656 | 0.448 | 0.210 | 0.075 |
| 8 | x only (no attention) | 0.215 | 0.408 | 0.703 | 0.897 | 0.680 | 0.471 | 0.219 | 0.072 |
| 8 | own router (b) | 0.176 | 0.276 | 0.392 | 0.534 | 0.736 | 0.631 | 0.525 | 0.401 |
| all | frequency (a) | 0.096-0.146 | 0.166-0.227 | 0.295-0.366 | 0.513-0.585 | 0.85 | 0.77 | 0.63 | 0.42 |
| all | LRU, same N (reactive) | - | - | - | - | 0.74 (W1 0.735) | 0.52 | 0.34 | 0.18 |

Reading. (1) Both learned choosers beat the router's own scores and the frequency baseline by a wide margin at every window and N,
and the placement miss rate at N = 16 is about 0.34 (W=4) against 0.60 for the own router and 0.52 for the reactive LRU.
(2) The attention window adds a small gain at small N only: +0.011 to +0.019 at R@8 and, for W=4 and W=8, +0.024 and +0.020 at
R@16. At R@32 and R@64 the x-only model is level or better. On prompt rows of 20 requests the attention input is NOT what
makes the chooser work: most of the gain comes from the learned gate and output bias on x. So the answer to "does the training
need the attention recordings" is: not for this data; the x-only form is nearly as good. The recorder writes the attention window
at PREFILL only (trace_reader.py: the ATTNW record follows the prefill record), so a live decode-time learner would need either a
decode-time attention recording or the x-only form. The planted-rule test (synthetic, attention-defined targets) shows the model
does use the window when the target needs it (R@16 0.21 vs 0.06 for x-only).
(3) Early stop under the min-delta rule (1e-3) came at steps 13,000-19,000 (about 1 minute of CPU each).
Adapters: /mnt/nvme/strata-data/qdh/router/train/ckpt/W<w>[_noattn]/adapter_W<w>[_noattn].{npz,json}.

### 15.1 Leakage found and removed (16 Dec 2026): corrected results, leak-free split

**Leakage found and removed.** The 20 requests of attnw_test are 5 TEXTS at 4 prefix lengths each (255/511/767/999 tokens): texts
{1,2,3,4}, {5,6,7,8}, {9,10,11,12}, {13,14,15,16}, {17,18,19,20}. Verified from the token ids (prefix pairs listed by
/tmp/prefix_check.py): every request is a prefix of the longest one of its text. The request-level split of §15 (train 14, val
3, test 3) therefore had the SAME text on both sides: val 3 and test 5, 7, 20 share their text with train requests. The
learned gate and bias, the frequency baseline and the recall of the tables above were measured on texts the model had seen.
Those tables are kept, labelled "LEAKY, request-level split (superseded)". Prefixes of one text are NOT exact copies: their rows
differ by numerical noise (the same tokens, a different prefill chunking: 78% of rows have identical top-8, 99% set overlap),
so they are near-duplicates. They are now kept on one side of every split.

**Corrected protocol.**
- d5 (attnw_test): 5 texts = the 5 folds (leave-one-text-out). Setting cv5: fold k tests on text k, validates on text k+1,
  trains on the other 3 texts. Setting mix adds attn1 (below).
- attn1 (pairs_attn.rtr2, 35B, H 2048, M 40): 240 requests, and every request is a DIFFERENT text (union-find over the prefix
  relation: no two prefix-related; unrelated requests share only a 17-token template, median). 130 texts were kept (seeded):
  100 for training, 30 for test; a1 texts are never in training. Shards 950 MB (budget 1 GB), in the same folder, manifest2.json.
- Setting mix, fold k: test = text k of d5 AND the 30 a1 test texts; validation = text k+1 of d5; train = the 3 other d5 texts
  and the 100 a1 train texts.
- 5 folds x 3 seeds (0, 1, 2: init and batch order) x windows 1, 4, 8 x two settings = 90 configurations; each trains the attention
  model and the x-only model on the same data and seed (sweep.py, run_sweep.sh). Early stop on the validation text (min delta
  1e-3, patience 12 evaluations; at most 20,000 steps). Aggregation: aggregate.py (mean +- sample std over the 15 fold-seed pairs;
  paired attention minus x-only on the same pairs). Results: results.jsonl and table.txt in /mnt/nvme/strata-data/qdh/router/train/sweep/.

**Corrected recall@N on UNSEEN texts (mean +- std over 15 pairs; R@16 unless said).**

| setting, test part | W | attn | x-only | own router (b) | freq (a) | LRU miss@16 vs attn miss@16 |
|---|---|---|---|---|---|---|
| cv5, d5 held-out text | 1 | 0.358+-0.113 | 0.360+-0.120 | 0.550+-0.068 | 0.157+-0.107 | LRU 0.465 / attn 0.642 / own 0.450 |
| cv5, d5 held-out text | 4 | 0.242+-0.101 | 0.237+-0.098 | 0.388+-0.053 | 0.132+-0.085 | LRU 0.465 / attn 0.724 / own 0.535 |
| cv5, d5 held-out text | 8 | 0.198+-0.077 | 0.196+-0.077 | 0.312+-0.044 | 0.118+-0.072 | LRU 0.465 / attn 0.756 / own 0.571 |
| mix, d5 held-out text | 1 | 0.392+-0.079 | 0.388+-0.082 | 0.550+-0.068 | 0.120+-0.052 | LRU 0.465 / attn 0.608 / own 0.450 |
| mix, d5 held-out text | 4 | 0.284+-0.058 | 0.281+-0.059 | 0.388+-0.053 | 0.104+-0.040 | LRU 0.465 / attn 0.668 / own 0.535 |
| mix, d5 held-out text | 8 | 0.228+-0.051 | 0.227+-0.052 | 0.312+-0.044 | 0.096+-0.033 | LRU 0.465 / attn 0.705 / own 0.571 |
| mix, a1 unseen texts (30) | 1 | 0.762+-0.086 | 0.760+-0.086 | 0.507 | 0.451 | LRU 0.503 / attn 0.238 / own 0.493 |
| mix, a1 unseen texts (30) | 4 | 0.507+-0.067 | 0.500+-0.065 | 0.360 | 0.358 | LRU 0.503 / attn 0.404 / own 0.561 |
| mix, a1 unseen texts (30) | 8 | 0.395+-0.044 | 0.387+-0.040 | 0.290 | 0.301 | LRU 0.504 / attn 0.450 / own 0.598 |

(The LRU and placement columns are the miss rates at N = 16; the a1 own and freq values have no spread across pairs, since their
scores do not depend on the fold.) Full tables for every N and every method: table.txt.

**Paired attention minus x-only (same folds and seeds), R@16:**
- cv5 d5: W=1 -0.002+-0.009 (7/15 positive), W=4 +0.005+-0.011 (14/15), W=8 +0.002+-0.001 (15/15).
- mix d5: W=1 +0.004+-0.004 (14/15), W=4 +0.003+-0.002 (15/15), W=8 +0.001+-0.002 (12/15).
- mix a1 unseen texts: W=1 +0.002+-0.002 (14/15), W=4 +0.008+-0.003 (15/15), W=8 +0.008+-0.005 (15/15).
So the attention window adds a SMALL but consistent gain of about +0.001 to +0.008 at R@16 (larger at R@8 on a1: +0.011 at W=1). The earlier
"+0.01 to +0.02" was one seed on the leaky split; with the spread across folds it is at the level of a few thousandths.

**Does the learned chooser beat the model's own router and the frequency baseline on unseen texts?**
- Frequency: yes, everywhere (all windows, all N, both parts).
- The model's own router (its scores on token t): NOT on held-out d5 texts (cv5 and mix: at W=1 R@16 0.36-0.39 vs 0.55, at N=64 about equal;
  the gap is -0.08 to -0.19 at R@16 across settings and windows). It beats the own router ONLY on the 30 unseen attn1 texts, when 100 attn1 texts are in training
  (+0.26 at W=1, +0.15 at W=4, +0.11 at W=8). So the learned chooser generalises across texts with a broad training set and does not
  generalise from 3 texts (d5). The own-router comparison is therefore decided by the number of training texts, not by the method alone.
- Placement: on the a1 unseen texts the learned chooser's miss rate at N=16 (W=4: 0.404) is lower than the own router's (0.561) and the
  LRU's (0.503, which is reactive); on the d5 held-out text it is higher than LRU at every W (LRU 0.465 at N=16).

**Reading.** The gain over the frequency baseline is real and holds on unseen texts. The gain over the model's own router on unseen texts
exists only with more training texts (a1 mix), and it is not there with the 3 d5 texts. The attention window adds a small consistent
amount (about 0.001-0.008 R@16). The answer to "does the training need the attention recordings": no, not for most of the gain; with a
broad set of training texts the attention input adds a small measurable margin, and with 3 texts it adds nothing measurable. The recorder
writes attention at prefill only, so a live decode-time learner would need the x-only form or a decode-time attention recording.

**Limits.** 5 d5 texts and 240 a1 texts, one model, rows from prompts of 121-218 (a1) and 255-999 (d5) tokens; the d5 texts are long and
similar, the a1 texts short. The a1 test texts are 30; the paired spreads are over 15 fold-seed pairs (the 5 folds of the d5 texts are not
independent of the a1 split, which is fixed). The old tables (leaky) are kept above for the record only.

## 17. The stand-in test: does a donor expert beat the host's resident stand-in? (16 Dec 2026)

Question: for a host expert that is cold (not resident), does the donor expert, mapped through the fitted maps, stand in for it
better than the best resident host stand-in the engine already uses? Plan wording: section 14.1 and its "same rank and weight
rules" paragraph are NOT in this file (sections 14 and 13 are; there is no 14.1 heading); the rules used here are the engine's
defaults (STRATA_ROUTE_WMAX 0.099 = kStandinWmaxDefault, include/strata/kernels/native_router.hpp:85; the rank rule of the
test: ranks 3-7, as asked).

### 17.1 Inventory of the host's stand-in events (16 Dec, read-only; tools/router_grad/standin_inventory.py)

- **The Qwen sample files (not the 35B).** Nine files `subfit-samples-5400e1aece241c0f.bin`, all 46,120,266 bytes, one sha1
  (2bcaca14...): proftest/{base,both,cost,keep,served,wanted}, proftest-backup/data, /home/Projects/hotrod/Strata/data and a
  /root/.claude job backup. Header: n_embd 2560, n_layers 48. One copy, all records read: 2,875 stand-in records (tag 1), 189
  probe records (tag 2); the byte count matches exactly. Stand-in layers: 0 (2,801), 1 (68), 2 (5), 3 (1). Ranks 2-9 (2: 842 ...
  9: 67).
- **A 35B sample file WAS written on 14 Dec and is gone.** The engine run started 14 Dec 22:38:11 (Qwen4 binary, Unsloth GGUF
  with the e4a5b7c1fddfcbf0 fingerprint) logged `strata subfit: samples to /mnt/nvme/qwen4-pack/learned/subfit-samples-e4a5b7c1fddfcbf0.bin`
  and `subfit log: N samples written` for six requests: 90, 427, 459, 50, 3, 508 records (1,537 in all, the file reached 13.4 MB,
  probes included). The file is NOT on disk now: `find /mnt /root /home /tmp` on 16 Dec finds no e4a5 sample file.
  qwen4-pack/learned was last changed 15 Dec 22:51; the cause of the removal is not in the logs (not established).
- **Why the 16 Dec 00:54 recording wrote nothing (found in the code; the log agrees).** The sampler needs, in verify.cpp
  (line 3944 `lrn_on`, 3952 `sp_on`), `route_resident_cfg().fragile_on` = `STRATA_FRAGILE_RECHECK=1` (verify.cpp:531), together with
  `STRATA_SUBFIT_LOG=1`, a stand-in margin > 0 and the other conditions. Without the re-check, `sp_on` is false and nothing is
  opened, written or printed: the 00:54 engine log has no `subfit` line at all, and no `recheck gate state loaded` line (that
  line needs the gate, verify.cpp:537 `gate_on` = fragile and STRATA_RECHECK_GATE not 0). The 14 Dec run has that line (log
  line 1173386), so it ran with the re-check on. The message "re-check off: fixed at the learned value" in the log is the budget
  tuning's message, not the sampler gate. Whether STRATA_SUBFIT_LOG itself reached the engine cannot be seen in the log; the
  extra-env route did carry STRATA_QDH_ROW (refusal lines in the log), so it probably did. The sampler code is the same in
  /home/Projects/hotrod/Strata-q4 (784aaf602, the source of the Qwen4 binary family; the binary's own build commit is not recorded).
- **The learned files (SFLN, pair state, not events).** Every e4a5b7c1fddfcbf0 learned file under /mnt/nvme has pair count 0 in
  its header (subfit_learn.cpp:626-720). The Qwen learned file (5400e1..., 48 layers) has 560 pairs.
- **Rate, from the 14 Dec run.** 1,537 records over about 20,500 generated tokens (about 0.075 records per token) at about 110
  tok/s decode (the re-check's speed was not measured here). Long answers (5,000-6,000 tokens) gave 400-500 records each.
- **Who writes it.** `STRATA_SUBFIT_LOG=1` (src/program/generate.cpp:15167-15172) sets the path
  `<dir of --expert-profile>/subfit-samples-<model fp>.bin`; the file opens at the first decode window (verify.cpp:2841-2849).
  A record per stand-in whose exact successor ran (verify.cpp:2943). Cap 300 MB (subfit_samples.hpp:24): about 25,000 35B
  stand-in records (12,296 bytes each).

**Corrected recording recipe (to be run by the main session on the GPU; this note runs nothing).** Put these in the extra-env
file (`q4_extra_env.json`, merged by make_qwen4_cfg.py after the variant env) or in the grad1 config's env:
- `STRATA_SUBFIT_LOG=1` (the sampler).
- `STRATA_FRAGILE_RECHECK=1` (REQUIRED: the sampler's gate; the re-check's gate follows it). The switch's own description
  (engine_switches.py) is: compute an uncertain word again exactly; slower. Whether answers change was not checked here. It is the
  switch the 14 Dec run had.
- `STRATA_STANDIN_LEARN=observe` (explicit: observe mode, no correction applied, the answers stay the default's).
- `STRATA_ROUTE_RESIDENT=1e30` (margin > 0; the log shows margin 1e+30 with ranks 3-7 already).
- `STRATA_ROUTE_RESIDENT_RANKS=3-7`, `STRATA_ROUTE_RESIDENT_EDGE=1`, `STRATA_ROUTE_WMAX` unset (0.099).
- `STRATA_LEARN_PROFILE=0`; `STRATA_MASK` unset or 0 (mask learning is gated on the re-check too, verify.cpp:3935; keep it off for a clean recording).
- Args: the 35B Unsloth GGUF and the qwen4-pack/ud-q4_k_xl pack as in the 00:54 run (fingerprint e4a5b7c1fddfcbf0), `--expert-profile`
  pointing into a fresh directory (the samples land there), `--max-context 262144`.

Volume and minutes: 2,000 records per layer at five layers is about 10,000 records in total, about 130,000 decode tokens at the
14 Dec rate (about 20 minutes at 110 tok/s; longer with the re-check on, which was not timed). Layers: NOT known. The Qwen file
had 97% of its stand-in records at layer 0, so the concentration risk is real; count with
`standin_inventory.py` while or after the run and keep only the layers that reach 2,000 records at ranks 3-7 (the 14 Dec file
is gone, so its layer split is unknown). The test's layer list (0, 1, 2, 4, 14) stays until that count says otherwise.

### 17.2 Results

Not run. Step 2 needs 35B sample records with x, ys, ye (17.1); none exist. Table left empty on purpose: no number here comes
from the stand-in test.

| layer | events in rank 3-7 with W < 0.099 | host stand-in rel. err median | donor closer than host (share) | donor inside host budget (share) |
| --- | --- | --- | --- | --- |
| all | not measured | not measured | not measured | not measured |

### 17.3 Reading in plain words

Nothing about the donor's stand-in value can be said from the 35B yet. The 2560/48 file that does exist has the donor's shape (H 2560, 48 layers) and
the fingerprint of the November Qwen serving model; the header alone does not say which, and it is not the host, so it is not used for the 35B question. The facts that follow from 17.1: the 35B's stand-in pairs were never
learned (count 0), and the one 35B sample file (14 Dec) is gone, so no 35B event data is available to this test today.

### 17.4 Tests

tools/router_grad/test_standin_inventory.py: 9 checks, all pass (a synthetic file in the subfit byte layout; record counts,
layers, ranks, probe layers and sha1 equal a brute-force reference; a cut file is flagged; a foreign magic is refused). The
comparison code of step 2 was not written, since its input does not exist.
