"""serve/donor_switches.py - the DONOR engine's own settings, listed in the About page's engine panel as the 'Donor engine' sub-groups (one per donor topic).

DATA copied (not imported at run time) from the DeepSeek donor's table: /home/Projects/hotrod/Strata-ds/serve/engine_switches.py,
branch ds-v41, commit d9dafccaa (2026-12-20).  Re-copy when that table changes.  The rows keep the donor's names, titles,
defaults and help; the helper constructors are the host's (serve/engine_switches.py), so the rows validate and render like
the host's own.

Stored: the host run config's "sequential" object, under "donor_env" ({ENV_NAME: "0" | "1" | value}).  The donor is its own
process, started by its launch script, which reads these at start (donor_launch_env below): a saved row applies at the
donor's next start (restart "donor"), never to the host's engine.

Left out on purpose: "--max-context" and "--no-expert-cache" (arguments of the donor's own start command, not environment;
the donor's config owns them).  The donor's TOPICS (speed, memory, learning, quality, serving) are kept: each row's "topic" and its group "donor_<topic>".
"""
from __future__ import annotations

from serve.engine_switches import env_on_off, flags, num, words

DONOR_SOURCE = "Strata-ds serve/engine_switches.py, ds-v41 d9dafccaa, 2026-12-20"
GROUP_PREFIX = "donor_"       # the group of a donor row: donor_<topic> (the page's sub-group, never a host topic name)
BLOCK = "sequential"          # the rows live under this run-config object (donor_env); they apply only when a donor is configured
STORE = "donor_env"
KEY_PREFIX = "donor."         # the page's key for a donor row: donor.<ENV_NAME> (the host's rows keep their own names)

ROWS = [
    ('DS4_RING', 'Expert ring size', 'number', 0.0,
     "Number of expert slots in the ring that stage the router's guessed experts on the card ahead of use; 0 turns the ring off.",
     num(1.0, True)),
    ('DS4_RING_PIN', 'Page-locked ring store', 'toggle', False,
     "Page-locks the RAM store's chunks so copies to the card run as true asynchronous transfers.",
     env_on_off()),
    ('DS4_RING_STICKY', 'Keep used ring experts', 'toggle', True,
     'Keeps an expert a request has used in its ring slot, and evicts the least recently picked slot first.',
     env_on_off()),
    ('STRATA_STANDIN', 'Card-resident stand-in experts', 'toggle', False,
     'On a decode token, a pick that is off the card may take the best card-resident expert instead.',
     env_on_off()),
    ('DS4_PICK_MIN', 'Prompt length for chunked pass', 'number', 96.0,
     'Prompt length in tokens from which a prompt goes through the chunked pass.',
     num(1.0, True)),
    ('DS4_AHEAD', 'Read-ahead layer depth', 'words', '1',
     "Reads the next layer's likely experts from the SSD while this layer computes; 2 also reads the layer after, and 0 turns it off.",
     words('0', '2')),
    ('DS4_AHEAD_ORDER', 'Early-needed experts first', 'toggle', True,
     "Computes a layer's CPU-lane experts in the order the router asked for them, earliest first; 0 uses expert order.",
     env_on_off()),
    ('DS4_RA_ORDER', 'Read order by next layer', 'toggle', True,
     "Reads the guessed experts for the layer the token reaches first; 0 uses the read queue's own first-in order.",
     env_on_off()),
    ('DS4_READAHEAD_MB', 'Prompt read-ahead cap', 'number', 2048.0,
     'Most megabytes the prompt reads may run ahead of the copies being made.',
     num(0.0, False)),
    ('DS4_SWAP_SECOND_PASS', 'Second-pass expert swaps', 'toggle', True,
     'Runs a second round of expert swaps on each tick when stand-ins are on; 0 turns it off.',
     env_on_off()),
    ('DS4_CROSS_SWAP', 'Swap experts across layers', 'toggle', True,
     'Lets one layer evict an expert of another layer and reuse its slot when the routing favours it; 0 turns it off.',
     env_on_off()),
    ('DS4_XS_BUDGET', 'Cross-swap copy budget', 'number', 0.1,
     "Share of a decode window's time that cross-layer swap copies may use.",
     num(0.0, False)),
    ('DS4_READERS', 'Prompt read threads', 'number', None,
     'Number of threads that read expert weights from disk while a long prompt is read.',
     num(1.0, True)),
    ('DS4_FLOW', 'Streamed prompt expert reads', 'toggle', True,
     "Reads a long prompt's experts through the streamed flow; 0 uses the fixed batches instead.",
     env_on_off()),
    ('DS4_COPY_PIN', 'Page-locked expert copies', 'words', 'auto',
     'Page-locks the RAM copy of the experts so transfers to the card can run as direct DMA.',
     words('1', '0')),
    ('DS4_WARM', 'Background warm-up', 'toggle', True,
     'Warms the chunked prompt path in the background right after the model loads; 0 turns it off.',
     env_on_off()),
    ('DS4_LEND', 'Prompt buffers hold experts', 'toggle', True,
     "While no long prompt is being read, the prompt pass's card buffers hold experts for decoding; 0 turns this off.",
     env_on_off()),
    ('DS4_LEND_RING', 'Lent slots join the ring', 'toggle', True,
     "When lending is on, the prompt buffers' slots are given to the expert ring while no prompt is read.",
     env_on_off()),
    ('--max-context', 'Context length in tokens', 'number', 32768.0,
     'Longest context in tokens the server keeps room for; the K/V cache grows with it.',
     num(0.0, True)),
    ('DS4_SLOT_SHARE', 'Share expert slots by layer', 'toggle', True,
     'Gives each layer its share of expert slots in proportion to its use, kept for the next start; 0 keeps the old layout.',
     env_on_off()),
    ('DS4_PLACE_BY_VALUE', 'Card memory by expert use', 'toggle', True,
     'Splits card memory between layers by how often their experts were used; 0 uses the original split.',
     env_on_off()),
    ('DS4_STORE_SPARE', 'Spare RAM store slots', 'toggle', True,
     "Fills the RAM store's leftover slots with experts the profile never saw; 0 turns it off.",
     env_on_off()),
    ('DS4_STORE_GB', 'RAM store size', 'number', None,
     'Size in gigabytes of the RAM store that keeps experts read from the SSD; 0 turns the store off.',
     num(0.0, False)),
    ('STRATA_KV_HOST', 'K/V cache in system RAM', 'words', 'auto',
     'Keeps the attention K/V cache in system RAM instead of graphics memory; 0 keeps it on the card.',
     words('1', '0')),
    ('--no-expert-cache', 'Expert cache on the card', 'toggle', True,
     'Moves experts between card memory and the CPU as they are used; the flag turns that off.',
     flags(on_flag=None, off_flag='--no-expert-cache')),
    ('DS4_MASK', 'Experts replaced by stand-ins', 'words', 'learn',
     'Chooses which experts per layer are replaced by card-resident stand-ins; learn sets the choice from live scores, and 0 turns it off.',
     words('0')),
    ('DS4_STANDIN_LEARN', 'Learn stand-in errors', 'words', '0',
     'Learns from the stand-in flip re-checks how wrong each replacement is; observe collects the data without changing any answer.',
     words('1', 'observe')),
    ('DS4_STANDIN_BALANCE', 'Balance stand-in table', 'toggle', False,
     'Lets the learned stand-in table rebalance between tokens; it needs DS4_STANDIN_LEARN set to 1.',
     env_on_off()),
    ('STRATA_LA_EXACT_W', 'Exact-pick loss weight', 'number', 4.0,
     'Loss weight the look-ahead learner gives a true pick that falls below the stand-in floor; 1 is the old loss.',
     num(1.0, False)),
    ('STRATA_LA_LEARN', 'Look-ahead expert learner', 'toggle', True,
     'Learns which experts the next layers will pick, so the reads for them can start early.',
     env_on_off()),
    ('DS4_CHUNK_LEARN', 'Learn prompt chunk size', 'toggle', True,
     'Learns the prompt chunk size from the first long prompt read and keeps it once it has settled.',
     env_on_off()),
    ('DS4_STANDIN_POOL', 'Pool stand-in estimates', 'toggle', True,
     "Shares the stand-in learner's estimates across experts and layers, so each pair needs fewer samples.",
     env_on_off()),
    ('STRATA_ROUTE_RESIDENT_RANKS', 'Exact top ranks', 'number', 3.0,
     'Top-ranked picks below this rank stay exact; the ranks from it on may take a card-resident stand-in when the weight allows.',
     num(0.0, True)),
    ('STRATA_ROUTE_RESIDENT_EDGE', 'Logit margin near the floor', 'number', 1.0,
     'Logit gap within which the rank just above the floor may take a stand-in; 0 keeps that rank exact too.',
     num(0.0, False)),
    ('STRATA_DS4_PROMPT_SKIP', 'Skip work in long prompts', 'words', '1',
     'Skips attention rows the second half of a long prompt does not need; 2 is faster but shifts answers a little, and 0 turns the skip off.',
     words('0', '2')),
    ('STRATA_DS4_REUSE', 'Reuse saved prompt state', 'toggle', True,
     'Lets a request that continues the conversation reuse its saved prompt state instead of reading the prompt again; 0 reads every prompt whole.',
     env_on_off()),
    ('STRATA_DS4_SLOT_KEEP', 'Keep displaced conversations', 'toggle', True,
     'Sets a displaced conversation aside in RAM and in the slot folder so its turn can resume later; 0 turns it off.',
     env_on_off()),
    ('STRATA_DS4_SLOT_GB', 'Slot folder size cap', 'number', 2.0,
     'Most gigabytes the saved-conversation folder may hold before the engine trims it.',
     num(0.0, False)),
]

# the topic of each donor row, as the donor's table groups them (its TOPICS dict, copied with the rows).  The page shows each
# topic as its own sub-group, "Donor engine . <Topic>", kept apart from the host's topic groups even where the name is the same.
TOPICS = {
    "DS4_RING": "speed", "DS4_RING_PIN": "speed", "DS4_RING_STICKY": "speed", "DS4_PICK_MIN": "speed", "DS4_AHEAD": "speed",
    "DS4_AHEAD_ORDER": "speed", "DS4_RA_ORDER": "speed", "DS4_READAHEAD_MB": "speed", "DS4_SWAP_SECOND_PASS": "speed",
    "DS4_CROSS_SWAP": "speed", "DS4_XS_BUDGET": "speed", "DS4_READERS": "speed", "DS4_FLOW": "speed", "DS4_WARM": "speed",
    "STRATA_DS4_PROMPT_SKIP": "speed",
    "DS4_COPY_PIN": "memory", "DS4_LEND": "memory", "DS4_LEND_RING": "memory", "DS4_SLOT_SHARE": "memory",
    "DS4_PLACE_BY_VALUE": "memory", "DS4_STORE_SPARE": "memory", "DS4_STORE_GB": "memory", "STRATA_KV_HOST": "memory",
    "DS4_STANDIN_LEARN": "learning", "DS4_STANDIN_BALANCE": "learning", "STRATA_LA_EXACT_W": "learning",
    "STRATA_LA_LEARN": "learning", "DS4_CHUNK_LEARN": "learning", "DS4_STANDIN_POOL": "learning",
    "STRATA_STANDIN": "quality", "DS4_MASK": "quality", "STRATA_ROUTE_RESIDENT_RANKS": "quality",
    "STRATA_ROUTE_RESIDENT_EDGE": "quality",
    "STRATA_DS4_REUSE": "serving", "STRATA_DS4_SLOT_KEEP": "serving", "STRATA_DS4_SLOT_GB": "serving",
}
TOPIC_ORDER = ("speed", "memory", "learning", "quality", "serving")

# Parity with the host: a button Qwen has and DeepSeek's engine reads too (not in the donor table).  The titles are the host's;
# the defaults are DeepSeek's (ds-v41: ds4_model.cu, ds4_main.cpp).
PARITY = [
    ("STRATA_FRAGILE_RECHECK", "Re-check close calls", "toggle", True, "Compute an uncertain word again exactly.", env_on_off(), "quality"),
    ("STRATA_FRAGILE_BRAKE", "Re-check brake", "toggle", True, "Slow the re-check down when it costs too much.", env_on_off(), "quality"),
    ("STRATA_FRAGILE_CTRL_EVERY", "Re-check control interval", "number", 32.0, "Every this many steps one is measured without help.",
     num(1, True), "quality"),
    ("STRATA_ROUTE_WMAX", "Stand-in weight limit", "number", 0.0, "A stand-in replaces a pick only if its router weight is below this. 0: no limit.",
     num(), "quality"),
    ("STRATA_KV_GROW_INIT", "Starting conversation memory", "number", 4096.0, "Tokens of room mapped at the start.", num(1, True), "memory"),
    ("DS4_LOOKAHEAD", "Look-ahead", "toggle", False, "Fetch the experts of coming layers before they are needed.", env_on_off(), "speed"),
    ("DS4_PCIE_BALANCE", "PCIe balancing", "toggle", False, "Share the PCIe link between prompt and expert copies.", env_on_off(), "speed"),
]
ROWS += [r[:6] for r in PARITY]
TOPICS.update({r[0]: r[6] for r in PARITY})

# the rows that change the donor's start command, not its environment: not offered here (see the docstring)
LEFT_OUT = ("--max-context", "--no-expert-cache")


def switches() -> dict:
    """The rows as runconfig.SWITCHES entries (key donor.<ENV_NAME>), in the donor table's order."""
    out = {}
    for name, title, kind, default, help_, extra in ROWS:
        if name in LEFT_OUT:
            continue
        topic = TOPICS[name]
        s = {"kind": kind, "default": default, "help": help_, "title": title, "restart": "donor", "write": "donor",
             "env": name, "block": BLOCK, "topic": topic, "group": GROUP_PREFIX + topic}
        s.update(extra)
        if kind == "number":
            s.update({"min_open": False, "off": False})
        out[KEY_PREFIX + name] = s
    # read by the HOST engine (the donor experts it runs inside Qwen), not by the donor's own server: a host env row
    out["STRATA_QDH_STANDIN"] = {"kind": "toggle", "default": False, "title": "Donor expert stand-ins", "restart": "reload",
                                 "help": "A missing DeepSeek expert may be replaced by one already in RAM. Off: one test answered wrongly with it on.",
                                 "write": "env", "on": "1", "off": "0", "topic": "quality", "group": GROUP_PREFIX + "quality",
                                 "block": BLOCK, "not_arch": "deepseek41"}
    out["STRATA_QDH_STANDIN_RANK"] = {"kind": "toggle", "default": True, "title": "Stand-in rank from all experts", "restart": "reload",
                                      "help": "On: rank a DeepSeek pick among all experts running. Off: among DeepSeek's own.",
                                      "write": "env", "on": "1", "off": "0", "topic": "quality", "group": GROUP_PREFIX + "quality",
                                      "block": BLOCK, "not_arch": "deepseek41"}
    return out


def launch_env(host_cfg: dict, env: dict) -> dict:
    """The donor's environment with the saved donor rows put in (donor_launch.py calls this at each donor start).  The rows
    the host saved win over the launch script's own values; nothing else is changed."""
    seq = host_cfg.get("sequential") if isinstance(host_cfg, dict) else None
    saved = seq.get(STORE) if isinstance(seq, dict) else None
    out = dict(env)
    for k, v in (saved or {}).items():
        if isinstance(v, str) and v != "":
            out[k] = v
    return out
