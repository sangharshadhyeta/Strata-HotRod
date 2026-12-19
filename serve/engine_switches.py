"""serve/engine_switches.py - the DeepSeek engine's own settings on the About page: the ones a served config sets and the
features that are on by default.  Data only; serve/runconfig.py checks and saves them.

Each row: (name, title, kind, default, help, extra).  name: an environment switch (the config's "env") or an engine flag
(the config's "args").  kind: "toggle", "words" (a choice), "number" or "text".  default: what the engine does when it is
not set (None: it chooses by the machine or the model).
"""
from __future__ import annotations

ROWS = [
    ('DS4_RING', 'Expert ring size', 'number', 0.0,
     "Number of expert slots in the ring that stage the router's guessed experts on the card ahead of use; 0 turns the ring off.",
     {'min': 1.0, 'whole': True}),
    ('DS4_RING_PIN', 'Page-locked ring store', 'toggle', False,
     "Page-locks the RAM store's chunks so copies to the card run as true asynchronous transfers.", {'off': '0', 'on': '1'}),
    ('DS4_RING_STICKY', 'Keep used ring experts', 'toggle', True,
     'Keeps an expert a request has used in its ring slot, and evicts the least recently picked slot first.', {'off': '0', 'on': '1'}),
    ('STRATA_STANDIN', 'Card-resident stand-in experts', 'toggle', False,
     'On a decode token, a pick that is off the card may take the best card-resident expert instead.', {'off': '0', 'on': '1'}),
    ('DS4_PICK_MIN', 'Prompt length for chunked pass', 'number', 96.0, 'Prompt length in tokens from which a prompt goes through the chunked pass.',
     {'min': 1.0, 'whole': True}),
    ('DS4_AHEAD', 'Read-ahead layer depth', 'words', '1',
     "Reads the next layer's likely experts from the SSD while this layer computes; 2 also reads the layer after, and 0 turns it off.",
     {'values': ('0', '2')}),
    ('DS4_AHEAD_ORDER', 'Early-needed experts first', 'toggle', True,
     "Computes a layer's CPU-lane experts in the order the router asked for them, earliest first; 0 uses expert order.", {'off': '0', 'on': '1'}),
    ('DS4_RA_ORDER', 'Read order by next layer', 'toggle', True,
     "Reads the guessed experts for the layer the token reaches first; 0 uses the read queue's own first-in order.", {'off': '0', 'on': '1'}),
    ('DS4_READAHEAD_MB', 'Prompt read-ahead cap', 'number', 2048.0, 'Most megabytes the prompt reads may run ahead of the copies being made.',
     {'min': 0.0, 'whole': False}),
    ('DS4_SWAP_SECOND_PASS', 'Second-pass expert swaps', 'toggle', True,
     'Runs a second round of expert swaps on each tick when stand-ins are on; 0 turns it off.', {'off': '0', 'on': '1'}),
    ('DS4_CROSS_SWAP', 'Swap experts across layers', 'toggle', True,
     'Lets one layer evict an expert of another layer and reuse its slot when the routing favours it; 0 turns it off.', {'off': '0', 'on': '1'}),
    ('DS4_XS_BUDGET', 'Cross-swap copy budget', 'number', 0.1, "Share of a decode window's time that cross-layer swap copies may use.",
     {'min': 0.0, 'whole': False}),
    ('DS4_READERS', 'Prompt read threads', 'number', None, 'Number of threads that read expert weights from disk while a long prompt is read.',
     {'min': 1.0, 'whole': True}),
    ('DS4_FLOW', 'Streamed prompt expert reads', 'toggle', True,
     "Reads a long prompt's experts through the streamed flow; 0 uses the fixed batches instead.", {'off': '0', 'on': '1'}),
    ('DS4_COPY_PIN', 'Page-locked expert copies', 'words', 'auto',
     'Page-locks the RAM copy of the experts so transfers to the card can run as direct DMA.', {'values': ('1', '0')}),
    ('DS4_WARM', 'Background warm-up', 'toggle', True, 'Warms the chunked prompt path in the background right after the model loads; 0 turns it off.',
     {'off': '0', 'on': '1'}),
    ('DS4_LEND', 'Prompt buffers hold experts', 'toggle', True,
     "While no long prompt is being read, the prompt pass's card buffers hold experts for decoding; 0 turns this off.", {'off': '0', 'on': '1'}),
    ('DS4_LEND_RING', 'Lent slots join the ring', 'toggle', True,
     "When lending is on, the prompt buffers' slots are given to the expert ring while no prompt is read.", {'off': '0', 'on': '1'}),
    ('--max-context', 'Context length in tokens', 'number', 32768.0, 'Longest context in tokens the server keeps room for; the K/V cache grows with it.',
     {'min': 0.0, 'whole': True}),
    ('DS4_SLOT_SHARE', 'Share expert slots by layer', 'toggle', True,
     'Gives each layer its share of expert slots in proportion to its use, kept for the next start; 0 keeps the old layout.', {'off': '0', 'on': '1'}),
    ('DS4_PLACE_BY_VALUE', 'Card memory by expert use', 'toggle', True,
     'Splits card memory between layers by how often their experts were used; 0 uses the original split.', {'off': '0', 'on': '1'}),
    ('DS4_STORE_SPARE', 'Spare RAM store slots', 'toggle', True,
     "Fills the RAM store's leftover slots with experts the profile never saw; 0 turns it off.", {'off': '0', 'on': '1'}),
    ('DS4_STORE_GB', 'RAM store size', 'number', None, 'Size in gigabytes of the RAM store that keeps experts read from the SSD; 0 turns the store off.',
     {'min': 0.0, 'whole': False}),
    ('STRATA_KV_HOST', 'K/V cache in system RAM', 'words', 'auto',
     'Keeps the attention K/V cache in system RAM instead of graphics memory; 0 keeps it on the card.', {'values': ('1', '0')}),
    ('--no-expert-cache', 'Expert cache on the card', 'toggle', True,
     'Moves experts between card memory and the CPU as they are used; the flag turns that off.', {'off_flag': '--no-expert-cache', 'on_flag': None}),
    ('DS4_MASK', 'Experts replaced by stand-ins', 'words', 'learn',
     'Chooses which experts per layer are replaced by card-resident stand-ins; learn sets the choice from live scores, and 0 turns it off.',
     {'values': ('0',)}),
    ('DS4_STANDIN_LEARN', 'Learn stand-in errors', 'words', '0',
     'Learns from the stand-in flip re-checks how wrong each replacement is; observe collects the data without changing any answer.',
     {'values': ('1', 'observe')}),
    ('DS4_STANDIN_BALANCE', 'Balance stand-in table', 'toggle', False,
     'Lets the learned stand-in table rebalance between tokens; it needs DS4_STANDIN_LEARN set to 1.', {'off': '0', 'on': '1'}),
    ('STRATA_LA_EXACT_W', 'Exact-pick loss weight', 'number', 4.0,
     'Loss weight the look-ahead learner gives a true pick that falls below the stand-in floor; 1 is the old loss.', {'min': 1.0, 'whole': False}),
    ('STRATA_LA_LEARN', 'Look-ahead expert learner', 'toggle', True,
     'Learns which experts the next layers will pick, so the reads for them can start early.', {'off': '0', 'on': '1'}),
    ('DS4_CHUNK_LEARN', 'Learn prompt chunk size', 'toggle', True,
     'Learns the prompt chunk size from the first long prompt read and keeps it once it has settled.', {'off': '0', 'on': '1'}),
    ('DS4_STANDIN_POOL', 'Pool stand-in estimates', 'toggle', True,
     "Shares the stand-in learner's estimates across experts and layers, so each pair needs fewer samples.", {'off': '0', 'on': '1'}),
    ('STRATA_ROUTE_RESIDENT_RANKS', 'Exact top ranks', 'number', 3.0,
     'Top-ranked picks below this rank stay exact; the ranks from it on may take a card-resident stand-in when the weight allows.',
     {'min': 0.0, 'whole': True}),
    ('STRATA_ROUTE_RESIDENT_EDGE', 'Logit margin near the floor', 'number', 1.0,
     'Logit gap within which the rank just above the floor may take a stand-in; 0 keeps that rank exact too.', {'min': 0.0, 'whole': False}),
    ('STRATA_DS4_PROMPT_SKIP', 'Skip work in long prompts', 'words', '1',
     'Skips attention rows the second half of a long prompt does not need; 2 is faster but shifts answers a little, and 0 turns the skip off.',
     {'values': ('0', '2')}),
    ('STRATA_DS4_REUSE', 'Reuse saved prompt state', 'toggle', True,
     'Lets a request that continues the conversation reuse its saved prompt state instead of reading the prompt again; 0 reads every prompt whole.',
     {'off': '0', 'on': '1'}),
    ('STRATA_DS4_SLOT_KEEP', 'Keep displaced conversations', 'toggle', True,
     'Sets a displaced conversation aside in RAM and in the slot folder so its turn can resume later; 0 turns it off.', {'off': '0', 'on': '1'}),
    ('STRATA_DS4_SLOT_GB', 'Slot folder size cap', 'number', 2.0, 'Most gigabytes the saved-conversation folder may hold before the engine trims it.',
     {'min': 0.0, 'whole': False}),
]


# the topic of each row: the page groups the keys by it
TOPICS = {
    "DS4_RING": "speed",
    "DS4_RING_PIN": "speed",
    "DS4_RING_STICKY": "speed",
    "DS4_PICK_MIN": "speed",
    "DS4_AHEAD": "speed",
    "DS4_AHEAD_ORDER": "speed",
    "DS4_RA_ORDER": "speed",
    "DS4_READAHEAD_MB": "speed",
    "DS4_SWAP_SECOND_PASS": "speed",
    "DS4_CROSS_SWAP": "speed",
    "DS4_XS_BUDGET": "speed",
    "DS4_READERS": "speed",
    "DS4_FLOW": "speed",
    "DS4_WARM": "speed",
    "STRATA_DS4_PROMPT_SKIP": "speed",
    "--max-context": "memory",
    "DS4_COPY_PIN": "memory",
    "DS4_LEND": "memory",
    "DS4_LEND_RING": "memory",
    "DS4_SLOT_SHARE": "memory",
    "DS4_PLACE_BY_VALUE": "memory",
    "DS4_STORE_SPARE": "memory",
    "DS4_STORE_GB": "memory",
    "STRATA_KV_HOST": "memory",
    "--no-expert-cache": "memory",
    "DS4_STANDIN_LEARN": "learning",
    "DS4_STANDIN_BALANCE": "learning",
    "STRATA_LA_EXACT_W": "learning",
    "STRATA_LA_LEARN": "learning",
    "DS4_CHUNK_LEARN": "learning",
    "DS4_STANDIN_POOL": "learning",
    "STRATA_STANDIN": "quality",
    "DS4_MASK": "quality",
    "STRATA_ROUTE_RESIDENT_RANKS": "quality",
    "STRATA_ROUTE_RESIDENT_EDGE": "quality",
    "STRATA_DS4_REUSE": "serving",
    "STRATA_DS4_SLOT_KEEP": "serving",
    "STRATA_DS4_SLOT_GB": "serving",
}


def switches() -> dict:
    """The rows as runconfig.SWITCHES entries, in the page's order."""
    out = {}
    for name, title, kind, default, help_, extra in ROWS:
        topic = TOPICS.get(name, "serving")
        s = {"kind": kind, "default": default, "help": help_, "title": title, "restart": "reload", "arch": "deepseek41",
             "write": ("flag" if "on_flag" in extra else "arg") if name.startswith("--") else "env"}
        s.update(extra)
        s["group"] = topic
        if kind == "number":
            s.update({"min_open": False, "off": False})
        out[name] = s
    return out
