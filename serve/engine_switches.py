"""serve/engine_switches.py - the Qwen engine's own settings on the About page: the ones a running config sets and the
features that are on by default.  Data only; serve/runconfig.py checks and saves them.

Each row: (name, title, kind, default, help, extra).  name: an environment switch (the config's "env") or an engine flag
(the config's "args").  kind: "toggle", "words" (a choice), "number" or "text".  default: what the engine does when it is
not set (None: it chooses by the machine or the model).  extra: how it is written.
  env toggle   on / off: the words stored for each state
  flag toggle  on_flag / off_flag: the flag added for each state (None: nothing)
  number       min, whole
Where the engine reads each one: docs/FEATURES-qwen.md.
"""
from __future__ import annotations


ROUTER_PICKS = 10     # the fallback when the loaded model's top-k is not read (runconfig.model_top_k): the ranks are 0 .. top-k - 1


def env_on_off(on="1", off="0"):
    return {"on": on, "off": off}


def flags(on_flag=None, off_flag=None):
    return {"on_flag": on_flag, "off_flag": off_flag}


def num(lo=0.0, whole=False):
    return {"min": lo, "whole": whole}


def words(*values):
    return {"values": values}


ROWS = [
    # speed
    ("--prefill", "Prompt chunk", "words", "off", "How the prompt is read in chunks; auto picks the size.",
     words("auto", "auto:16384", "auto:32768")),
    # NVIDIA sm_86 (RTX 30 series, A-series): these five are set by the engine on that card (default None: chosen by the machine)
    ("STRATA_SM86_PERF", "sm_86 speed switches", "toggle", None,
     "On NVIDIA sm_86 cards (RTX 30 series, A-series) the five speed switches below are on by default; a switch you set yourself "
     "is kept. 0 turns all five off. Other cards: nothing is set.",
     env_on_off()),
    ("STRATA_ADAPT_LAG", "Card copies wait (windows)", "number", None,
     "How many windows the card cache's copies get to land before a token waits for them. On sm_86 it is 2; 1 is the old wait "
     "and turns it off.", num(1, True)),
    ("STRATA_CPU_IQ_ALL_EXACT1", "Exact CPU expert rows", "toggle", None,
     "A single token's expert rows on the CPU are computed bit for bit as ggml's AVX2 dot product. Needs a CPU with AVX2 and "
     "without AVX-512. On sm_86 it is on; 0 turns it off.", env_on_off()),
    ("STRATA_LFUSE", "Fused shared-expert launches", "toggle", None,
     "Fewer GPU launches around the shared expert and the KV append: the gate and scale steps ride in the kernels beside them. "
     "On sm_86 it is on; 0 turns it off.", env_on_off()),
    ("STRATA_SIDE_MIXER", "Mixer side branches", "words", None,
     "The attention mixer's input-only work (the GDN gate projection and the indexer's query chain) runs on side branches beside the "
     "main work; the outputs are the same as with 0 (in line). 1 is the first branch version, 2 the second. On sm_86 it is 2.",
     words("0", "1", "2")),
    ("STRATA_ATTN_DAILY", "Daily decode attention", "toggle", None,
     "Decode attention uses the Daily build's chunk kernel (two cells a step, a merge that skips empty chunks) on CUDA; its "
     "partials are bit for bit the default kernel's. On sm_86 it is on; 0 turns it off.", env_on_off()),
    ("STRATA_MMQ_KQ", "K-quant prompt kernels", "toggle", True,
     "Faster prompt kernels for K-quant models (Q4_K to Q6_K): +11 to 18% prompt speed on Qwen4. Off: the FP16 prompt path.",
     env_on_off()),
    ("STRATA_PF_FUSED_Q4", "Fused K-quant prompt experts (Qwen4)", "toggle", False,
     "Qwen4's prompt experts (Q4_K, Q5_K, Q6_K, Q5_1, Q8_0 in the fused native kernels, CUDA) run the fused kernels instead of "
     "MMQ, for the layers they cover. Off: MMQ, as before. Not yet measured as a default.", env_on_off()),
    ("STRATA_PF_ZERO_BORROW", "Owned prompt chunk when all experts fit", "toggle", False,
     "When every expert of the model already sits in the card's memory, the prompt is read in one owned chunk as large as the free "
     "memory allows, and no cache slots are lent to it, so nothing is refilled after the prompt. Off: the loan path, as before.",
     env_on_off()),
    ("STRATA_PF_QSA_FUSE_GATE", "Attention gate in the prompt attention", "toggle", False,
     "On the prompt's attention layers, the output gate is applied inside the attention kernel instead of in a separate pass; the "
     "answers are the same bits. Runs only on the int8-cache kernel on sm_80 and newer. Off: the separate pass, as before.",
     env_on_off()),
    ("STRATA_PF_QSA_FUSE_NR", "Norm and rotary in one pass (prompt)", "toggle", False,
     "On the prompt's attention layers, the key, query and indexer-query norms and rotary steps run as one pass each; the "
     "answers are the same bits. Off: the separate norm and rotary kernels, as before.",
     env_on_off()),
    ("STRATA_HC_UPMIX", "Fused stream up-projection (prompt)", "toggle", True,
     "The prompt's hyper-connection up projection runs as one fused kernel (chunks of 33+ tokens), compiled for both "
     "models' shapes. Answers exact; off: the unfused GEMM pair, as before.", env_on_off()),
    ("STRATA_PF_HC_FOLD", "Inject projection folded into the stream norm (prompt)", "toggle", False,
     "The prompt's hyper-connection inject projection is computed by the kernel that norms the stream rows it reads, one "
     "pass per token, on both the layer-major and the token-major path. Sums in another order than the GEMM (rounding "
     "level, checked with STRATA_HC_FOLD_CHECK). Off: the GEMM, as before.", env_on_off()),
    ("STRATA_PF_FUSED_COMBINE", "MoE combine fused into the stream write (prompt)", "toggle", False,
     "The prompt's MoE combine and the residual write with the next norm are one kernel (no combined-output round trip); "
     "bit-exact with the separate kernels (checked with STRATA_PF_FUSED_COMBINE_CHECK). Off: the separate kernels, as before.",
     env_on_off()),
    ("STRATA_QDH_ROW", "donor expert row on one host layer (prompt and decode)", "text", "",
     "A spec file (key value lines) for one extra row on one layer's MoE output: a donor expert (or the donor's router's picks) through fixed maps, "
     "added as g times (its output minus the host's routed part). The prompt reads it at the first prompt; the decode windows "
     "open it once before the first window, and their row runs inside the captured window with the weights on the device "
     "(default: the spec's weight on every row). Empty: off, and nothing is allocated. Refused with the row off: on the decode "
     "path, the loop, latent experts or the remote expert option; on the "
     "prompt, the fused combine or a multi-GPU peer. Fixed mode (donor_expert) runs one expert. Router mode (donor_top_n) runs the donor's "
     "own router over all its experts and keeps the picks that are in donor_experts (or the first donor_resident of donor_profile); a pick "
     "outside that set weighs 0 and is counted as missed. The prompt prints picks and misses.", {}),
    ("STRATA_QDH_ROW_DUMP", "donor row dump for the check (prompt and decode)", "text", "",
     "A file path. With STRATA_QDH_ROW set, the row keeps the first dump_rows rows (spec key, default 16) of its layer: the input x, "
     "the host's routed part, the unweighted row output y, the picks and weights; the prompt writes the path, the decode path writes "
     "<path>.decode (copied out between windows). Check them with tools/qdh/row_ref.py check --dump <file> --spec <spec>. Empty: off, "
     "and nothing is allocated.", {}),
    ("STRATA_QDH_TRIGGER", "donor row trigger threshold (not wired yet)", "text", "",
     "Reserved for the per-row trigger (rows over a risk threshold get the weight, the others 0). The router's per-layer risk "
     "writer is not wired yet: with this set the decode row is refused and stays off. Empty: off.", {}),
    ("STRATA_GR_UP75", "Multi-token stream read kernel", "toggle", True,
     "Decode windows of 3+ tokens read the hyper-connection streams with the up75 kernel (bit for bit the default kernel's "
     "result; faster on Turing, neutral on Ampere). Off: the default kernel.", env_on_off()),
    ("STRATA_GDN_CHUNKED", "Chunked DeltaNet prompt scan", "words", "0",
     "Reads the DeltaNet part of the prompt in chunks. 0: off. 1: same math, last bits differ. 2: FP16 matrix products.",
     words("0", "1", "2")),
    ("STRATA_ROUTE_RESIDENT", "Stand-in margin", "number", 0.0,
     "How far an expert already on the card may stand in for a missing one; 0 turns stand-ins off.", num()),
    ("STRATA_ROUTE_RESIDENT_RANKS", "Stand-in ranks", "text", "6-9",
     "Which of the router's ranks may be stood in for, as low-high. A value read from the environment is clamped to the model's last rank (top-k - 1).", {"ranks": True}),
    ("STRATA_ROUTE_RESIDENT_EDGE", "Stand-in edge", "number", -1.0,
     "Only swap near the cut-off of the chosen experts; -1 turns this limit off.", num(-1.0)),
    ("STRATA_ROUTE_WMAX", "Stand-in weight limit", "number", None,
     "A stand-in replaces a pick only if its router weight is below this. 0: no limit. Unset: 0.099, which avoided wrong answers in tests.", num()),
    ("STRATA_PREFILL_STREAM_MIN", "Stream-all chunk size", "number", 1000000.0,
     "From this prompt chunk size on, all experts of a chunk are streamed.", num(0, True)),
    ("STRATA_PREFILL_CHUNK_LEARN", "Learn prompt chunk", "toggle", None,
     "Learns this machine's prompt chunk size from its own prompt reads and caps the auto chunk at the next start. Works on every pack "
     "(the learned chunk is kept per model): latent packs have it on by default, other packs off; 1 turns it on, 0 turns it off.",
     env_on_off()),
    ("STRATA_SWAP2_MAX", "Second swaps", "number", 2.0, "Extra expert swaps per layer and step; 0 turns them off.", num(0, True)),
    ("STRATA_SWAP2_GAP", "Second-swap gap", "number", 1.0, "How much better an expert must be to take a second swap.", num()),
    ("STRATA_PCIE_BALANCE", "PCIe balancing", "toggle", True, "Share the PCIe link between prompt and expert copies.",
     env_on_off()),
    ("--pcie-frac", "PCIe share for copies", "number", None, "Fraction of the PCIe link expert copies may use.", num()),
    ("--vram-safe-mib", "VRAM safety line (MiB)", "number", None,
     "How much GPU memory the engine leaves free for everything else on the card (other programs, the driver). Raise it if "
     "you run other GPU programs beside the engine; the automatic reserve then keeps more VRAM free. Default: 512 MiB "
     "(1024 on Windows).", num(0, True)),
    ("STRATA_LOOKAHEAD", "Look-ahead", "toggle", True, "Fetch the experts of coming layers before they are needed.",
     env_on_off()),
    ("STRATA_LOOKAHEAD_PROMOTE", "Look-ahead promotion", "toggle", True,
     "Move experts the look-ahead keeps finding onto the card.", env_on_off()),
    ("STRATA_LOOKAHEAD_PROMOTE_VRAM", "Look-ahead promotion to VRAM", "toggle", True,
     "Let the look-ahead's confident predictions that are already in system RAM claim a card slot in the adaptive tier's swap rounds, so they are read from the card. Measured: Qwen4 on a 16 GB / 8 GB PC faster with the same answers; Qwen3.8 unchanged. Off: the rounds count only the routing, as before.", env_on_off()),
    ("STRATA_READ_AHEAD", "Read-ahead", "toggle", True, "Read from the drive before the data is asked for.", env_on_off()),
    ("STRATA_PREFILL_CHECKPOINT_ALIAS", "Loop checkpoint alias", "toggle", True,
     "With a loop adapter on one GPU, the loop's residual checkpoints share the prompt's scratch, so the prompt chunk can grow; "
     "every prompt is then read layer-major. Off: separate buffers, as before. Applies only when a loop adapter is loaded.", env_on_off()),
    # memory
    ("--max-context", "Context size", "number", 4096.0, "The longest conversation, in tokens.", num(512, True)),
    ("--kv", "Conversation memory format", "words", "fp16", "How the conversation is kept; smaller formats use less card memory.",
     words("int8", "q4_0", "k8v4")),
    ("--kv-grow", "Elastic conversation memory", "toggle", True,
     "Card memory for the conversation grows as it grows; the rest holds experts.", flags("--kv-grow", "--no-kv-grow")),
    ("STRATA_KV_GROW_INIT", "Starting conversation memory", "number", 16384.0, "Tokens of room mapped at the start.",
     num(1, True)),
    ("STRATA_KV_HOST_GROW", "Conversation RAM grows as it grows", "toggle", True,
     "Pinned RAM for a streamed conversation grows with its length; the rest of the RAM holds experts. Follows --kv-grow.",
     env_on_off()),
    ("STRATA_KV_HOST_RESERVE", "Keep room for conversation RAM", "toggle", True,
     "Keeps the RAM a conversation may still grow into out of the expert tier, so growing never needs experts given back. Off: the tier takes it and gives it back when needed.",
     env_on_off()),
    ("--expert-cache", "Experts kept on the card", "number", None, "How many experts stay in card memory.", num(0, True)),
    ("--mmap-experts", "Read experts from the file", "toggle", False, "Read experts in place from the model file.",
     flags("--mmap-experts")),
    ("--adapt-every", "Card cache update interval", "number", 1.0, "Decode steps between updates of what is on the card.",
     num(0, True)),
    ("--adapt-swaps", "Card cache swaps per update", "number", 64.0, "Most experts exchanged in one update; 0 stops swapping.",
     num(0, True)),
    ("--adapt-min-gain", "Card cache swap threshold", "number", 1.5, "Higher means fewer, surer swaps.", num()),
    ("STRATA_PIN_SEGS", "Lock RAM for copies", "toggle", True, "Lock the experts' RAM so the card can copy it directly.",
     env_on_off()),
    ("STRATA_RAM_TIER_GIB", "RAM for experts (GiB)", "number", None, "How much RAM may hold experts.", num()),
    ("STRATA_RAM_RESTORE", "Refill RAM experts after a prompt", "toggle", True,
     "After a request, the experts a prompt gave back to free its RAM are read back into the RAM tier, as far as RAM stays above the "
     "floor, the margin and the band. Off: the tier stays smaller after each prompt.",
     env_on_off()),
    ("--memory-limit-mib", "Memory limit (MiB)", "number", None, "Cap on the memory the engine uses; 0 is no limit.",
     num(0, True)),
    ("--ple-io", "Word table access", "words", "direct", "How the large word table is read.", words("mmap", "ram")),
    ("--ple-row-cache", "Word table rows kept", "number", 1048576.0, "Rows of the word table kept in memory; 0 keeps none.",
     num(0, True)),
    # drafting
    ("--spec", "Drafted words per step", "number", 0.0, "How many words the drafter guesses ahead; 0 turns drafting off.",
     num(0, True)),
    ("--spec-min-p", "Drafter confidence", "number", 0.0, "Guesses below this probability are not offered.", num()),
    ("--facts-bias", "Facts bias", "number", 0.0,
     "The conversation memory's facts (About > Conversation memory): where the text so far reproduces the start of a fact, this is added to the logit of "
     "the token the fact continues with, so the model finishes the stored sentence with the stored value. 0 = off (the facts then only draft: the model "
     "verifies every draft and output is unchanged). Tested at 12 with a match of 6 tokens. Applies at the next Reload.", num()),
    ("--facts-bias-min", "Facts bias: tokens to match", "number", 4.0,
     "How many tokens of a fact the text must already reproduce before the bias applies (3 or more). A longer match is surer and fires less often.",
     num(3, True)),
    ("--suffix-draft", "Repeat drafting", "number", 3.0, "Guess from text already seen; the match length, 0 turns it off.",
     num(0, True)),
    ("--mtp-hnorm", "Drafter input", "words", "pooled", "What the drafter is fed.", words("stream")),
    ("--mtp", "MTP drafter", "text", "", "The directory with the MTP drafter files; with --draft dflash2 the MTP stays as the fallback.", {}),
    ("--draft", "Draft source", "words", "mtp", "The drafter that guesses ahead: the MTP head (mtp, the default), or the DFlash2 block drafter (dflash2). "
     "dflash2 needs the pack set in 'DFlash2 drafter pack' and the MTP as its fallback; with no pack it is off and the MTP drafts.",
     words("dflash2")),
    ("--draft-model", "DFlash2 drafter pack", "text", "", "The DF2P drafter pack for --draft dflash2 (tools/dflash2_pack.py or dflash2_gguf_to_pack.py); empty means no pack.", {}),
    ("--draft-conf", "DFlash2 window confidence", "number", 0.0, "With --draft dflash2: the window ends where the product of the selector's probabilities falls below this (0 = --spec-min-p).",
     num(0.0)),
    ("--draft-cap", "DFlash2 window cap", "number", 0.0, "The widest verify window with --draft dflash2 (0 = --spec as given).", num(0, True)),
    ("STRATA_DF2_CAUSAL", "DFlash2 causal block", "toggle", None, "The DFlash2 block's attention mask: on, each block row sees only the block rows up to its own "
     "(the Qwen4 drafter). Off, every block row sees the whole block. Unset: the drafter pack decides (its causal line; the Qwen4 drafter is causal).",
     env_on_off()),
    ("STRATA_DF2_PROMPT", "DFlash2 prompt context", "toggle", True, "With --draft dflash2: the prompt's last tokens' taps (read by the prompt pass) "
     "feed the drafter before its first draft. Off: the drafter starts cold, as before the prompt context.", env_on_off()),
    ("STRATA_SPEC_PROB", "Sampled draft checking", "toggle", True, "Accept guesses the way sampling would.", env_on_off()),
    # learning
    ("STRATA_MASK", "Expert masking", "words", "learn", "Skip experts that add little: the least used by your use (none until use is measured).",
     words("0")),
    ("STRATA_STANDIN_LEARN", "Stand-in learning", "words", "0", "Learn which stand-ins are safe.", words("1", "observe")),
    ("STRATA_STANDIN_BALANCE", "Stand-in balancing", "toggle", False, "Balance how often each expert stands in.",
     env_on_off()),
    ("STRATA_LA_LEARN", "Look-ahead learning", "toggle", True, "Learn which experts come next.", env_on_off()),
    ("STRATA_ROUTER_STATE", "Stateful router term (not wired yet)", "toggle", False,
     "Opt-in, changes nothing yet: the router would keep a decayed record of its own picks per layer and add a learned term to its "
     "selection scores. This build has the state's host reference only; the engine does not read the switch, so setting it has no effect.",
     env_on_off()),
    ("STRATA_LA_CONFIDENT", "Confident read-ahead", "toggle", True,
     "Read ahead only the guesses that have been used often enough to pay.", env_on_off()),
    ("STRATA_LA_STANDIN_READ", "Stand-in read-ahead", "toggle", True,
     "Read ahead some guesses a stand-in would replace, from idle drive time, so they can be computed exactly.", env_on_off()),
    ("STRATA_LA_TIMING", "Look-ahead cost timing", "toggle", False,
     "Time what the GPU look-ahead and its learner cost per decode window (one line per request, and its parts: gemv per distance, learner, top-k, mask and tail).", env_on_off()),
    ("STRATA_LA_GEMV_Q8", "Look-ahead router at 8 bits", "toggle", False,
     "Rank the experts the look-ahead guesses with an 8-bit copy of each router (half the bytes of the bf16 rows; the copies take VRAM; speed not yet measured).", env_on_off()),
    ("STRATA_ROUTER_DELTA", "Router delta file", "text", "",
     "A side file of rank-1 terms added to the routers of chosen layers (the model's files are not changed). Empty: the routers are the model's own. A file for another model or shape is refused at start.", {}),
    ("STRATA_LA_SCORE_ON_TRAIN", "Look-ahead learner on training windows", "toggle", False,
     "Run the look-ahead learner's forward and scoring only in the windows it trains, so a window no reader needs skips the GEMV.", env_on_off()),
    ("STRATA_LA_LEARN_NEXT", "Look-ahead learner beside the window", "words", "0",
     "0: the learner's forward runs on the decode stream in learning windows. 1: it runs on the look-ahead's own stream (the window still "
     "waits for it before it ends). 2: as 1, and the learner's batch runs during the next window, learning from the window before, so no "
     "window waits for it.",
     words("0", "1", "2")),
    ("STRATA_LA_EXACT_W", "Look-ahead exactness weight", "number", 4.0,
     "How much the look-ahead values exactly right guesses.", num()),
    ("STRATA_LEARN_PROFILE", "Usage profile learning", "toggle", True, "Keep learning which experts you use most.",
     env_on_off()),
    ("STRATA_PROFILE_RECORD", "Usage profile counts", "words", "served", "What the usage profile counts.", words("wanted")),
    ("STRATA_PROFILE_HALFLIFE", "Usage profile fading (tokens)", "number", 0.0,
     "After this many tokens old use counts half; 0 never fades.", num()),
    ("STRATA_PROFILE_SEED", "Usage profile start weight", "number", 0.0, "How much the saved profile counts at the start.",
     num()),
    ("--expert-profile-save-every", "Profile save (minutes)", "number", 10.0, "How often the usage profile is saved.", num()),
    ("STRATA_CAPTURE", "Capture record", "toggle", False,
     "Writes the record the living model's learners train on, into the capture folder: router samples (the top-32 experts and "
     "their logits every Nth decode token) and cold-expert samples (the input and output of experts read from the SSD, one in N). "
     "Off (default). On: the record is written.", env_on_off()),
    ("STRATA_CAPTURE_EVERY", "Capture: router sample spacing (tokens)", "number", 8.0,
     "With the capture record on: a router sample (D) every this many decode tokens. 8 by default - the living-model runs "
     "sample every 8th token; 1 samples every token for the edge hunt (LOOP-SIGNAL-2). STRATA_CAPTURE_ROUTER_EVERY still "
     "works and is what this replaces.", num(1, True)),
    ("STRATA_CAPTURE_TAIL", "Capture: router tail (experts per layer)", "number", 32.0,
     "With the capture record on: how much of the router distribution each D record keeps per layer. 32 by default (the "
     "top-32 record); 64 or 128 records more of the tail, where the give-up detail may live (LOOP-SIGNAL-2: the top-32 "
     "entropy saturates at 0.983).", num(1, True)),
    ("STRATA_CAPTURE_COLD_EVERY", "Capture: cold-expert sample spacing", "number", 64.0,
     "With the capture record on: one of every this many experts read from the SSD is sampled. 64 by default.", num(1, True)),
    ("STRATA_CAPTURE_GIB", "Capture: size limit (GiB)", "number", 4.0,
     "The most the capture record may take on disk, in GiB, and never more than a sixteenth of the drive's free space. 4 by "
     "default. The server sets this from the config's capture_gib when capture is on.", num()),
    # quality
    ("STRATA_FRAGILE_RECHECK", "Re-check close calls", "words", "0",
     "Compute an uncertain word again exactly. Off (default): never. Always: in every reply, with the re-check's own tuning of the "
     "stand-ins; slower. Loop Detection: only in a reply where the give-up detector has fired (the model keeps changing its top expert), "
     "with the stand-in settings left as they are.",
     {**words("0", "1", "detector"), "labels": {"1": "Always", "detector": "Loop Detection"}}),
    ("STRATA_FRAGILE_BRAKE", "Re-check brake", "toggle", True, "Slow the re-check down when it costs too much.", env_on_off()),
    ("STRATA_HARM_IDLE", "Idle exact check", "toggle", False,
     "After a request, while no request is waiting, recompute its tokens exactly and count the close calls that would have flipped (opt-in; the answers are not changed).",
     env_on_off()),
    ("STRATA_HARM_IDLE_WAIT", "Idle exact check wait", "number", 5.0,
     "Seconds the server must be idle before the idle exact check starts (STRATA_HARM_IDLE).", num(0, False)),
    ("STRATA_FRAGILE_CTRL_EVERY", "Re-check control interval", "number", 128.0,
     "Every this many steps one is measured without help.", num(1, True)),
    ("STRATA_SUBFIT_APPLY", "Stand-in correction", "words", "off", "Correct a stand-in's output toward the missing expert.",
     words("dynamic", "all", "flip")),
    ("--rope-scaling", "Position scaling", "words", "none", "Only for contexts longer than the model was trained on.",
     words("linear", "yarn")),
    # the loop: the middle layers run again, pass 1 is the stand-in rows above; these set what pass 2 does
    ("--loop-passes", "Loop passes", "number", 2.0,
     "How many times the middle layers run. Applies only when a loop adapter is configured; valid values are 1 (off) or 2 to 8.",
     {**num(1, True), "off_value": 1, "max": 8}),
    ("--loop-auto", "Pass count per window", "toggle", False,
     "Each window may pick its own pass count, up to the Loop passes setting (the same as --loop-passes auto). Applies only when a "
     "loop adapter is configured.",
     flags("--loop-auto")),
    ("STRATA_LOOP_CAP_AUTO", "Loop pass cap is the engine's own", "toggle", False,
     "Set by the engine when it lowers the loop pass count to fit the card. Leave it off.", env_on_off()),
    ("STRATA_LOOP_P2_STANDIN_RANKS", "Pass 2 stand-in ranks", "text", "",
     "Which of the router's ranks pass 2 may serve with a stand-in, as low-high. Ranks below low are computed exact; empty keeps "
     "the loop type's own rule. Applies only when a loop adapter is loaded.", {"ranks": True}),
    ("STRATA_LOOP_P2_NEW", "Pass 2 new picks", "words", "normal",
     "Experts pass 2 picks that pass 1 did not. normal: stand-in rules apply. standin: always a stand-in. none: only pass 1's experts.", words("standin", "none")),
    ("STRATA_LOOP_P2_RECOMPUTE", "Pass 1 picks in pass 2", "words", "standin",
     "standin reuses pass 1's exact results as is and computes only its stand-ins again; all computes the exact ones again too. "
     "Applies only when a loop adapter is loaded. STRATA_LOOP_TYPE, if set, overrides these rows.",
     words("all")),
    ("STRATA_OWN_SAVE", "Own loop parameters saved", "toggle", True,
     "The learned parameters of own mode (--loop-adapter own) are kept between restarts: loaded at start, saved at each request's end "
     "and at QUIT once a learner changed them. Applies only when the own loop adapter is loaded.", env_on_off()),
    ("STRATA_LOOP_P2_OPEN", "Pass 2 open budget", "toggle", False,
     "In pass 2 the stand-in budget does not hold stand-ins back (pass 1 keeps its budget). Applies only when a loop adapter is "
     "loaded.", env_on_off()),
    ("STRATA_STEER_LOOP", "Loop Detection", "toggle", False,
     "Experimental. Computes a window again with extra layer passes when the model looks stuck (it keeps changing its top expert). Not proven to improve answers. Replaces Extra layer passes.",
     env_on_off()),
    ("STRATA_LOOP_SKIP", "Extra layer passes", "words", "off",
     "Experimental. Skips the later passes when the drafter is confident. on: skip, after checks show the output is unchanged. measure or token: only record. Needs a loop adapter.",
     words("measure", "on", "token")),
    ("STRATA_LOOP_MORE", "More passes when unconfident", "toggle", False,
     "Experimental. Runs a third or later pass only while the drafter is still unsure. Needs a loop adapter with more than two passes. Some runs ended an answer early.", env_on_off()),
    ("STRATA_LOOP_SKIP_RISK", "Pass 2 skip risk", "number", 0.1,
     "Share of windows allowed to differ when passes are skipped or cut short (0 to 1). Lower is safer.",
     num(0.0)),
    ("STRATA_RECHECK_P_HI", "Confidence threshold (re-check gate and pass choice)", "number", 0.9,
     "Drafter probability counted as confident (0.6 to 0.95), used by the re-check and by the pass skip.", num(0.6)),
    ("STRATA_LOOP_OWN_GATE", "Own entry learner", "toggle", False,
     "Learns the own loop's entry gate for each extra pass from the live decode windows, and keeps a change only when the stand-in "
     "error goes down on held-out windows. Applies only with --loop-adapter own.", env_on_off()),
    ("STRATA_LOOP_OWN_MIXER", "Own mixer learner", "toggle", False,
     "Learns the own loop's mixer scalars at the first and last core step for each extra pass, under the same held-out check. "
     "Applies only with --loop-adapter own.", env_on_off()),
    ("STRATA_LOOP_OWN_ENTRY", "Own low-rank entry learner", "toggle", False,
     "Learns the own loop's low-rank entry for each extra pass from the live decode windows: one coefficient per rank direction, moved "
     "in turn with the same held-out check as the gate and the mixer. Applies only with --loop-adapter own.", env_on_off()),
    ("STRATA_LOOP_OWN_STEP_MAX", "Own step bound", "number", None,
     "The largest change an own pass may add, as a share of the residual's size. Unset, it starts at 0.1 and, with the pass 2 skip set "
     "to measure, follows the median of the measured pass 2 change. A value here fixes it. Applies only with --loop-adapter own.",
     num(0.0)),
    ("STRATA_LOOP_SLOTS", "Pass 2 counts slot demand", "toggle", False,
     "Off (the default): the expert-slot layout counts pass 1's demand only, so the loop does not move slots toward the core layers. "
     "On: every pass counts its demand. Applies only when a loop adapter is loaded.", env_on_off()),
    # serving
    ("--prompt-cache", "Conversations remembered", "number", 6.0, "Checkpoints kept so a repeated start is not re-read.",
     num(0, True)),
    ("--prompt-cache-every", "Checkpoint spacing (tokens)", "number", 16384.0, "New prompt tokens between extra checkpoints.",
     num(1, True)),
    # debug (diagnostic only, default off): the drafter corruption A/B on Qwen4 with --mtp
    ("STRATA_NO_QB", "Debug: per-row attention projections", "toggle", False,
     "Debug only. On: a verify window projects, norms and rotates its attention queries, keys and indexer queries one row at a time "
     "again instead of all rows in one launch (STRATA_NO_QB=1). Off (default): one launch for the window.", env_on_off()),
    ("STRATA_NO_QB_IDXK", "Debug: per-row indexer key projection", "toggle", False,
     "Debug only. On: a verify window projects the indexer's keys one row at a time again (STRATA_NO_QB_IDXK=1). Off (default): one launch.",
     env_on_off()),
    ("STRATA_NO_QB_IDXQ", "Debug: per-row indexer query", "toggle", False,
     "Debug only. On: a verify window projects, norms and rotates the indexer's queries one row at a time again (STRATA_NO_QB_IDXQ=1). "
     "Off (default): one launch.", env_on_off()),
    ("STRATA_NO_QB_Q", "Debug: per-row attention query", "toggle", False,
     "Debug only. On: a verify window splits, norms and rotates the attention queries one row at a time again (STRATA_NO_QB_Q=1). "
     "Off (default): one launch.", env_on_off()),
    ("STRATA_NO_QB_K", "Debug: per-row key norm-rope", "toggle", False,
     "Debug only. On: a verify window norms and rotates the attention keys one row at a time again (STRATA_NO_QB_K=1). "
     "Off (default): one launch.", env_on_off()),
    ("STRATA_NO_QB_GATE", "Debug: per-row attention gate", "toggle", False,
     "Debug only. On: a verify window applies the attention output gate one row at a time again (STRATA_NO_QB_GATE=1). "
     "Off (default): one launch.", env_on_off()),
    ("STRATA_DBG_SUMS", "Debug: per-layer row checksums", "toggle", False,
     "Debug only. On: after each verify window one line of 64-bit checksums per layer, stage and row is appended to the file "
     "named by STRATA_DBG_SUMS_FILE (STRATA_DBG_SUMS=1), to find the first layer where two runs differ. Off (default): nothing is "
     "recorded and no launch is added.", env_on_off()),
    ("STRATA_VERIFY_HOST_SYNC", "Debug: wait before staging a window", "toggle", False,
     "Debug only. 1: the verify engine waits for all earlier GPU work before it overwrites a window's host inputs "
     "(STRATA_VERIFY_HOST_SYNC=1). 2: it only counts, per staging place, how often the window stream was still busy (printed "
     "every 100 windows). Off (default): neither.", env_on_off()),
    ("STRATA_ALWAYS_PUBLISH", "Debug: always publish expert input", "toggle", False,
     "Debug only. Always hands expert inputs to the CPU workers, not only when an expert is missing from the card.", env_on_off()),
    ("STRATA_ACCEPT_CAP", "Debug: cap accepted drafts per window", "number", None,
     "Debug only. STRATA_ACCEPT_CAP=N: a decode window still verifies all its draft rows but keeps at most N of the drafts it "
     "could accept, so tokens never arrive in bursts; the rows after are decided again by the next window. Unset (default): all "
     "accepted drafts are kept.", num(0, True)),
    ("STRATA_HOST_ZERO_HITS", "Debug: host zeroes GPU expert rows", "toggle", False,
     "Debug only. On: in a batched verify window the host zeroes the rows of experts the GPU computes, as it does without "
     "batching, instead of leaving that to the GPU's row copy. Off (default): the GPU's copy zeroes them.", env_on_off()),
    ("STRATA_NO_SH_BATCH", "Debug: per-row shared expert gate", "toggle", False,
     "Debug only. On: a verify window runs the shared expert's gate and its input conversion one row at a time, as without "
     "batching. Off (default): one launch for the window's rows.", env_on_off()),
    ("STRATA_NO_COMBINE_MULTI", "Debug: per-row expert combine", "toggle", False,
     "Debug only. On: a verify window combines the experts' outputs one row at a time again instead of in one launch "
     "(STRATA_NO_COMBINE_MULTI=1). Off (default): one launch for the window.", env_on_off()),
    ("STRATA_NO_BATCH_ROUTER", "Debug: per-row router in verify windows", "toggle", False,
     "Debug only. On: a verify window routes a model whose router is not 512 x 10 (Qwen4: 256 x 8) one row at a time again "
     "(STRATA_NO_BATCH_ROUTER=1). Off (default): one projection and one top-k launch for the window's rows.", env_on_off()),
    ("STRATA_NO_COPY_ROWS", "Debug: whole-window copy of CPU rows", "toggle", False,
     "Debug only. On: a verify window copies the whole block of CPU-computed expert rows again instead of only the rows the CPU made "
     "(STRATA_NO_COPY_ROWS=1). Off (default): only the CPU's rows cross PCIe.", env_on_off()),
    ("STRATA_ROUTER_TRACE_MIXPART", "Trace: mixing part of the prompt's MoE input", "toggle", False,
     "Measurement only, needs the prompt router trace (STRATA_ROUTER_TRACE with STRATA_ROUTER_TRACE_PREFILL=1). On: each prompt "
     "layer's record also holds the part of the MoE input that came from the attention or recurrent half's own write (a MIXPART "
     "record; tools/predictor/trace_reader.py gives it as xmix). Off (default): nothing allocated, saved or launched.", env_on_off()),
    ("STRATA_ROUTER_TRACE_ATTNW", "Trace: attention window of the prompt's layers", "number", 0,
     "Measurement only, needs the prompt router trace (STRATA_ROUTER_TRACE with STRATA_ROUTER_TRACE_PREFILL=1). M in 1..512: each prompt "
     "attention layer's record also holds the head-mean attention probability of each sampled token over its last M positions (the token "
     "itself included), recomputed from the layer's own Q and KV cache (an ATTNW record, marker 0xFFF9; tools/predictor/trace_reader.py gives "
     "it as attnw). Unset or 0 (default): nothing allocated, computed or written.", num(0, True)),
    ("STRATA_ROUTER_TRACE_GRAD", "Trace: the last layer's router gradient inputs", "toggle", False,
     "Measurement and training data only, needs the prompt router trace (STRATA_ROUTER_TRACE with STRATA_ROUTER_TRACE_PREFILL=1). On: for "
     "the last layer of each prompt chunk the trace also holds the router logits, the picks and weights, each picked expert's output, the "
     "shared expert's output and gate, and the write's inject (a GRADL record), then the residual after the last layer (a GRADF record); "
     "tools/predictor/trace_reader.py reads both. Off (default): nothing allocated, saved, launched or written.", env_on_off()),
    ("STRATA_VEC4_K8", "Debug: K=8 generic combine", "toggle", False,
     "Debug only. On: the K=8 expert combine uses the generic kernel again instead of the vec4 one (STRATA_VEC4_K8=0). "
     "Off (default): the vec4 combine for K=8.", env_on_off(on="0", off="1")),
    ("STRATA_MTP_SYNC", "Debug: drafter ordered with the trunk", "toggle", False,
     "Debug only. On: the drafter waits for the device at each entry that touches the main model's buffers, and its window "
     "copies finish before returning (STRATA_MTP_SYNC=1). Off (default): no extra waits.", env_on_off()),
    ("STRATA_MTP_ISOLATE", "Debug: drafter's own window buffer", "toggle", False,
     "Debug only. On: the drafter writes its window rows to its own buffer, not the main model's residuals (STRATA_MTP_ISOLATE=1). "
     "Off (default): the drafter uses the main model's buffer.", env_on_off()),
    ("STRATA_ROUTE_WEIGHT_STATS", "Debug: router weights before stand-ins", "toggle", False,
     "Debug only. On: each request's end prints the router's own weight per rank (mean, p10, p90) and the weight of the ranks at and above "
     "the stand-in floor, before any stand-in moves a pick (STRATA_ROUTE_WEIGHT_STATS=1). Off (default): nothing is counted.", env_on_off()),
]


# the page draws one block per topic, in the table's order: the first row of each
TOPIC_STARTS = {
    "--prefill": "speed",
    "--max-context": "memory",
    "--spec": "drafting",
    "--draft": "drafting",
    "--draft-model": "drafting",
    "--draft-conf": "drafting",
    "--draft-cap": "drafting",
    "STRATA_MASK": "learning",
    "STRATA_FRAGILE_RECHECK": "quality",
    "--prompt-cache": "serving",
    "STRATA_VEC4_K8": "debug",
}


def switches() -> dict:
    """The rows as runconfig.SWITCHES entries, in the page's order."""
    out, topic = {}, ""
    for name, title, kind, default, help_, extra in ROWS:
        topic = TOPIC_STARTS.get(name, topic)
        s = {"kind": kind, "default": default, "help": help_, "title": title, "restart": "reload", "not_arch": "deepseek41",
             "write": ("flag" if "on_flag" in extra else "arg") if name.startswith("--") else "env"}
        s.update(extra)
        s["group"] = topic
        if kind == "number":
            s.update({"min_open": False, "off": "off_value" in extra})
        out[name] = s
    return out
