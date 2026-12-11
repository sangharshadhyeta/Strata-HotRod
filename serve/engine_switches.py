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
     "Each window may pick its own pass count, up to the Loop passes setting (the same as --loop-passes auto). Not built yet: every "
     "window runs the cap today, as without this. Applies only when a loop adapter is configured.",
     flags("--loop-auto")),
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
    ("STRATA_LOOP_SKIP", "Pass 2 skip", "words", "off",
     "off runs every later pass for every token (the default). measure records, without changing any output, how big the second "
     "pass's change is. on learns live from the windows whether a rule holds (a router margin threshold, and the own-delta bound) and "
     "logs what it would skip: learns and logs; skipping arrives in a later version, so no pass 2 is skipped yet. token learns and logs "
     "the same rule per row; it is measure-only, since a skipped row cannot leave the GDN recurrence. "
     "Applies only when a loop adapter is loaded.",
     words("measure", "on", "token")),
    ("STRATA_LOOP_SKIP_RISK", "Pass 2 skip risk", "number", 0.1,
     "The share of the measured pass 2 changes that a skipped change may be larger than: the skip bound is that quantile of them. "
     "A fraction from 0 to 1; it sets the bound in the measure, on and token reports. Applies only with the pass 2 skip set to "
     "measure, on or token.",
     num(0.0)),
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
