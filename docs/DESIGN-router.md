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

## 4a. What others have done (read from search summaries on 14 Dec; the papers themselves are still to be read)

| Work | What it does | What it means for this design |
| --- | --- | --- |
| Layerwise Recurrent Router, "RMoE" (Qiu et al., ICLR 2025; the first author also wrote the load-balancing paper the Qwen models cite) | each layer's router gets a recurrent (GRU) state updated from its own projected input and the previous layer's state; the pick is made from that state | the shared part with a route state carried from layer to layer is an established design; they report that removing the state lowers how much the layers' routing shares, at small cost |
| GMoE (ACL 2026) | a global router: a shared recurrent part plus a routing head per layer, with routing scores passed on from layer to layer | the same split as §4 (one shared part, one head per layer) |
| Omni-Router (Apple); PathMoE | one router matrix for all layers; or a shared base router plus a small per-layer change | ways of sharing: ours keeps the model's own per-layer matrices as heads, which is the "base plus per-layer part" end of that range |
| "Tying the Loop" (2026) | a universal router with a trajectory state coordinating routing across layers | same idea, to be read |
| Pre-gated MoE (2024) | each layer's router chooses the experts of the NEXT layer, so they can be fetched while the current layer runs | "load ahead and commit in one" done by moving the decision one layer earlier; it changes what is routed and the model is trained with it; the first layer has nothing before it |
| CommitMoE (AAAI) | a "commit router" on the same state predicts the next layer's routing, and execution commits to it - no fallback | the closest published thing to one module that predicts and commits, on a model not trained for it |
| SpecPrefetch; APEX; AdapMoE | a shared small predictor nominates next-layer candidates; the model's own router still decides | today's look-ahead learner is in this camp; these keep the original routing exactly |
| Pre-attention expert prediction (2025) | predicts a layer's experts from the state BEFORE that layer's attention, so even the first layer can be fetched ahead | bears directly on the split of §4: what the router can know before the mixing step runs, and what only after |

Where this design goes beyond what these do, as far as the search shows: (1) only the router is trained and the model
is frozen for a router that *commits* (the works that change routing train the model with it; the frozen-model ones
only predict); (2) the past across tokens as a router input - every one of these shares across layers, none across
tokens; (3) a second model's experts among the choices. Those three are where there is no map to follow.

## 5. Training

- Only the router's parameters change. The teacher is the frozen model itself.
- **Forward only.** The engine cannot push an error back through the model, and a model of this size cannot be trained
  on this card. Learning is layer by layer from what the engine computes anyway, as the look-ahead learner and the
  sample log already do.
- **First target: the model's own routing** - the look-ahead learner's existing target. This needs no decision about
  what "better" means, and the history input earns its place only if it improves prediction on held-out text.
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
4. The target beyond imitation: what teaches the router to choose a donor expert, and to choose differently because
   of the history? Candidates so far: the donor model's own result on the same text; how the reply ended. Undecided.
5. The decode path: there the engine folds the mixing step's write into the streams in place, so the split needs a
   kernel change (the prompt path has it).
6. The number of experts per token is fixed at build time in the kernels (8 or 10): a router that wants more or fewer
   needs kernel work.
7. Cost per token of the extra input and the wider output.
8. **The shape of the routing model** (one router for the stack is decided: §2.9, §4). Still open: how much
   capacity (today: one matrix per layer)? Does it only read what the model's mixing step retrieved, or does it also
   decide what to look back at? Where does it run so that its "load ahead" output arrives in time?

## 9. Order of work (each step gated by a test; nothing changes serving until its step passes)

1. Measure: the tap recording and the wiring from the weights (§8.1-2).
2. Offline: the look-ahead learner's form with the history input added, trained on recordings, held-out check (§8.3).
3. Engine: the learned module allowed to commit, starting as a copy - must be identical to the original on raw
   scores before anything else is tried.
4. The history input live.
5. Donor experts as outputs, once the pipeline stages make a donor expert usable and a target is decided.
