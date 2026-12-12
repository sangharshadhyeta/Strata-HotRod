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


ROUTER_PICKS = 10     # experts the Qwen router picks per layer: their ranks are 0 .. ROUTER_PICKS - 1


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
     "The prompt's products of K-quant experts (Q4_K, Q5_K, Q5_1, Q6_K) run through the MMQ kernels in libstrata_kq next to the "
     "engine. Measured on Qwen4: prompt read +18% at 3k tokens, +11% at 11k; answers read clean. Off: the FP16 prompt path, as "
     "before. Applies only to models with K-quant experts; without the library the FP16 path is used.",
     env_on_off()),
    ("STRATA_ROUTE_RESIDENT", "Stand-in margin", "number", 0.0,
     "How far an expert already on the card may stand in for a missing one; 0 turns stand-ins off.", num()),
    ("STRATA_ROUTE_RESIDENT_RANKS", "Stand-in ranks", "text", "6-9",
     "Which of the router's ranks may be stood in for, as low-high.", {"ranks": True}),
    ("STRATA_ROUTE_RESIDENT_EDGE", "Stand-in edge", "number", -1.0,
     "Only swap near the cut-off of the chosen experts; -1 turns this limit off.", num(-1.0)),
    ("STRATA_PREFILL_STREAM_MIN", "Stream-all chunk size", "number", 1000000.0,
     "From this prompt chunk size on, all experts of a chunk are streamed.", num(0, True)),
    ("STRATA_SWAP2_MAX", "Second swaps", "number", 2.0, "Extra expert swaps per layer and step; 0 turns them off.", num(0, True)),
    ("STRATA_SWAP2_GAP", "Second-swap gap", "number", 1.0, "How much better an expert must be to take a second swap.", num()),
    ("STRATA_PCIE_BALANCE", "PCIe balancing", "toggle", True, "Share the PCIe link between prompt and expert copies.",
     env_on_off()),
    ("--pcie-frac", "PCIe share for copies", "number", None, "Fraction of the PCIe link expert copies may use.", num()),
    ("STRATA_LOOKAHEAD", "Look-ahead", "toggle", True, "Fetch the experts of coming layers before they are needed.",
     env_on_off()),
    ("STRATA_LOOKAHEAD_PROMOTE", "Look-ahead promotion", "toggle", True,
     "Move experts the look-ahead keeps finding onto the card.", env_on_off()),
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
    ("--suffix-draft", "Repeat drafting", "number", 3.0, "Guess from text already seen; the match length, 0 turns it off.",
     num(0, True)),
    ("--mtp-hnorm", "Drafter input", "words", "pooled", "What the drafter is fed.", words("stream")),
    ("STRATA_SPEC_PROB", "Sampled draft checking", "toggle", True, "Accept guesses the way sampling would.", env_on_off()),
    # learning
    ("STRATA_MASK", "Expert masking", "words", "learn", "Skip experts that add little; learned from your use.",
     words("0")),
    ("STRATA_STANDIN_LEARN", "Stand-in learning", "words", "0", "Learn which stand-ins are safe.", words("1", "observe")),
    ("STRATA_STANDIN_BALANCE", "Stand-in balancing", "toggle", False, "Balance how often each expert stands in.",
     env_on_off()),
    ("STRATA_LA_LEARN", "Look-ahead learning", "toggle", True, "Learn which experts come next.", env_on_off()),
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
    # quality
    ("STRATA_FRAGILE_RECHECK", "Re-check close calls", "toggle", False,
     "Compute an uncertain word again exactly; slower.", env_on_off()),
    ("STRATA_FRAGILE_BRAKE", "Re-check brake", "toggle", True, "Slow the re-check down when it costs too much.", env_on_off()),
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
     "Set by the engine itself when it restarts with a smaller pass cap (--loop-passes auto found the card too full): it marks the "
     "number after --loop-passes as the engine's choice, which it may lower again, and not as a count you asked for. Leave it off; "
     "a --loop-passes N you set is never changed. Applies only with --loop-auto and a loop adapter.", env_on_off()),
    ("STRATA_LOOP_P2_STANDIN_RANKS", "Pass 2 stand-in ranks", "text", "",
     "Which of the router's ranks pass 2 may serve with a stand-in, as low-high. Ranks below low are computed exact; empty keeps "
     "the loop type's own rule. Applies only when a loop adapter is loaded.", {"ranks": True}),
    ("STRATA_LOOP_P2_NEW", "Pass 2 new picks", "words", "normal",
     "A pick pass 1 did not make: normal follows the stand-in rules set above (it can cost exact work); standin always takes a "
     "stand-in, so pass 2 does no exact work for it; none makes pass 2 take exactly pass 1's experts, with no new pick and no "
     "stand-in decision for one. Applies only when a loop adapter is loaded. STRATA_LOOP_TYPE, if set, "
     "overrides these rows.", words("standin", "none")),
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
    ("STRATA_LOOP_SKIP", "Skip passes when confident", "words", "off",
     "off runs every later pass for every token (the default). measure records, without changing any output, how big the second "
     "pass's change is. on is the SKIP button of the per-window pass choice: a decode window that is confident stops after one pass, and the "
     "passes it did not run get the state the next window expects (the same K/V and GDN update from the last pass that ran). Confident means "
     "what the re-check gate calls confident: every draft row's drafter probability is at or above the gate's P_HI (0.9 at the start, static "
     "when the re-check gate is off, moved live by the gate's rule 5 when it is on; STRATA_RECHECK_P_HI sets the start). The rule is armed from "
     "the start by that threshold, but it stops nothing until shadow windows validate it: until then every confident window is a shadow, which runs the stop path "
     "for real (the same window stopped after pass 1, coda and head included), keeps the tokens that window emitted, rewinds the probe's indexer state, then runs "
     "every pass, and every other window runs every pass. A cut validates when its held-out confident shadow samples show that the stop's ROW 0 is the full "
     "window's ROW 0 in at least 1 - the risk of the cases (the same one-sided 90% bound as the other learners); a validated cut is withdrawn (every window runs "
     "every pass, one log line) when that stops holding, and validated again when it recovers. A window with no drafter probability (one "
     "token, a suffix or chain draft, the first window) and the re-check's own windows (control, exact successor, audit, held rows) always run "
     "every pass. Until every cut is validated each confident window is a shadow; afterwards one window in 1 / risk or fewer when the probes are dear, the exit "
     "report prints the probe cost against the saving, and the best learned threshold for comparison; neither decides anything. It is "
     "used with the single stage only (not with a layer split, a batch, LoopCD, the PCIe balance or the later-pass "
     "device plan: one log line names the blocker and every window then runs every pass). It works with the look-ahead learner: a "
     "window that stops early trains the learner nothing (its later visits did not run), and the learner's report counts those "
     "windows apart. The log reports the fire rate. "
     "token only learns and logs the same rule per row: a row cannot skip a pass inside a window because the GDN recurrence of the later "
     "rows reads it (docs/OWN_MODE_LEARNER.md 9.13). It applies to the prompt read as well as to decode: measure prints, per prompt read, the "
     "per-row change deciles of each pass (labelled prefill); on makes one decision per segment of a layer-major read (per chunk of a "
     "chunk-major one) from the (1 - risk) quantile of the segment's row changes, against a threshold learned from the prompt reads' own "
     "samples (never decode's), with the same held-out check, 16 units before it arms and shadow segments that run pass 2 anyway. A segment "
     "that stops after one pass keeps the later passes' K/V rows (the last run pass's, appended through the same kernels) and copies the "
     "GDN state of the last run pass into theirs: an approximation, printed once. token reads as measure on the prompt. Applies only "
     "when a loop adapter is loaded.",
     words("measure", "on", "token")),
    ("STRATA_LOOP_MORE", "More passes when unconfident", "toggle", False,
     "The MORE button of the per-window pass choice, independent of the skip button. On: a pass beyond the second runs only while the window "
     "is still unconfident after the pass before it, up to the pass count the loop was loaded with (--loop-passes N, or the measured cap with "
     "--loop-passes auto). Confident is the re-check gate's word: every draft row's drafter probability is at or above its P_HI "
     "(0.9 at the start, static when the gate is off, live when it is on). A cut stops windows only after it is validated: until shadow windows show, on "
     "the held-out confident samples, that a confident window's real stop path after that pass (coda and head included) emits the full window's ROW 0 in at "
     "least 1 - the risk of the cases, every confident window is a shadow and runs every pass. A validated cut is withdrawn when that stops holding. A pass whose cut is not validated always runs; windows with no drafter confidence and the re-check's "
     "own windows run every pass. Off: every window runs every loaded pass. --loop-auto turns it on unless this is set. Same single-stage conditions as the "
     "skip. Applies only when a loop adapter of more than two passes is loaded. Decode only: the prompt read keeps its fixed pass count "
     "(one log line per read: prompt segments have no confidence signal to decide extra passes from).", env_on_off()),
    ("STRATA_LOOP_SKIP_RISK", "Pass 2 skip risk", "number", 0.1,
     "The share of windows a pass-choice stop may get wrong: a cut stops windows only when the held-out ROW 0 of the confident windows' stops "
     "(drafter probability at or above the confidence threshold) agrees with the full window's row 0 in at least 1 - risk of the shadow windows "
     "(mean miss plus 1.28 standard errors, the one-sided 90% normal quantile, must stay at or below the risk; the validation also needs at least 22 held-out samples at risk 0.1, derived from the risk), and is withdrawn when that stops holding. A fraction from 0 to 1; it also sets the bound in the measure and token reports, and how often a shadow window "
     "calibrates the rule once every cut is validated (one window in 1 / risk, fewer when the probes cost more than risk times the best saving; until then every confident window is a shadow). Applies only with "
     "the pass 2 skip set to measure, on or token, or with the more button on.",
     num(0.0)),
    ("STRATA_RECHECK_P_HI", "Confidence threshold (re-check gate and pass choice)", "number", 0.9,
     "The drafter probability at or above which a draft row counts as confident (clamped to 0.6-0.95). One threshold, two users: the re-check "
     "gate (a confident row is not held for an exact re-run) and the SKIP / MORE pass choice (a decode window whose every draft row is "
     "confident stops after the pass the rule allows). It applies with or without the re-check: with the re-check gate off it is the fixed "
     "value you set; with the gate on its rule 5 may move it from measured flip rates (the saved gate state then wins over this start value). "
     "The pass choice never learns its own threshold: shadow windows only measure whether the confident windows' real stop path agrees with the "
     "full window, and withdraw a cut when that is proven worse than the pass 2 skip risk allows.", num(0.6)),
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
]


# the page draws one block per topic, in the table's order: the first row of each
TOPIC_STARTS = {
    "--prefill": "speed",
    "--max-context": "memory",
    "--spec": "drafting",
    "STRATA_MASK": "learning",
    "STRATA_FRAGILE_RECHECK": "quality",
    "--prompt-cache": "serving",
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
