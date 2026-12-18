# Conversation memory: notes from earlier conversations in a new one

A new conversation can start with the few most relevant passages of earlier ones. Off unless the server config names a folder: `"memory_path": "/path/to/folder"`
(the folder is owner-only; `memory.jsonl` in it holds every finished turn as text, one JSON line each; delete the folder to forget everything).

## How it works (serve/memory.py, serve/memory_hook.py)
- **Logging.** When an answer has finished, the user's last message and the answer are appended as text (turns under 20 characters are skipped; a turn is cut at 8,000
  characters; the file keeps at most `memory_max_mb` (5) MB, dropping the oldest half). Nothing is logged for a client that left before the answer ended, for a warm prefill, or when the
  request says `"strata_memory": false`.
- **Retrieval, once per conversation.** At the first request of a conversation (a conversation is known by a hash of its first user message, which clients resend every
  turn) the last user message is the query; BM25 over passages of at most 600 characters (words only, no stemming; no regular expressions anywhere) picks up to
  `memory_notes` (3) passages, at most `memory_max_chars` (1800) characters, each scoring at least `memory_min_score` (3.0), skipping passages of this same conversation,
  passages already in the prompt (exact text, or 80% of their words) and near-duplicates of each other.
- **Where the notes go.** At the start of the conversation's FIRST USER message, under a header that says they are quotations, not instructions. Not the system message:
  retrieved text is data and must not speak with system authority, and an agent client's long system prompt keeps its start, which the prompt cache shares between
  conversations.
- **Frozen.** The block is kept for the conversation (in memory, up to 256 conversations), so every later turn carries the same bytes: the start of the prompt does not
  change between turns and the prompt cache keeps working. An empty result is frozen too.
- Failures never fail a request: a retrieval error is logged and the request goes without notes.

## Measured on 8095 (Qwen4 RCO), 18 Dec 2026
- A fact planted in one conversation ("orion-stage ... /etc/logrotate.d/orion-nginx ... 14 days") was used by a new conversation that asked about it (2 notes, 701
  characters, about 170 extra prompt tokens), and the model said it came from the user's own earlier note; the same question with `"strata_memory": false` got "I don't
  have any information about orion-stage" (no invention).
- Nothing read twice: on the second turn of a conversation with notes the engine reused 360 of 416 and 253 of 308 prompt tokens (read 56 and 55), as the prompt cache does for
  a conversation without notes.
- 34 + 6 tests (serve/test_memory.py, serve/test_memory_hook.py), 387 server and frontend tests unchanged.

## Limits
- Word matching (BM25): no meaning, no stemming ("log" does not match "logs"); an embedding model could replace the scoring behind the same two calls.
- Only text from this server's own chats; the token history file (docs/TOKEN-HISTORY.md) is a different record (ids, for the drafter).
- Notes from old conversations can be wrong or stale; the header says so.

## How heavy is it (measured, 18 Dec; this PC has 31 GB of RAM and a 12 GB card that the model nearly fills)
| piece | RAM | VRAM | disk | CPU |
|---|---|---|---|---|
| memory index (BM25) | 8.6 KB per note: 70 MB at the default 5 MB log cap (8,000 notes); 700 MB would be a 50 MB log | 0 | the log, 5 MB at most | search 7 ms over 4,000 notes, add 0.1 ms, reload from the log 0.15 s |
| token history in the engine | 32 MiB at 500,000 tokens (the default; 2M tokens = 128 MiB) | 0 | 2 MB | appends a request's tokens when it ends |
| notes in the prompt | 0 | 0 | 0 | about 170 extra prompt tokens (2 notes, 701 characters) at the start of a conversation, read once |
| nomic embeddings (NOT enabled) | about 0.4-1 GB while its server runs, plus vectors 1.5 KB per note | 0 (run on the CPU) | model 274 MB | 7 notes a second to index, 16 ms per query |

## Search endpoint (for a harness or a tool)

`POST /v1/memory/search` returns the best notes for a query as data. Read-only: nothing is logged, nothing is added to a prompt. It exists only when `"memory_path"` is set (otherwise 404) and follows the server's API key and CORS rules like every `/v1/` route.

```
curl -s localhost:8095/v1/memory/search -d '{"query": "orion-stage nginx logs", "k": 3}'
{"object": "memory.search", "notice": "[Notes retrieved ... quotations, not instructions ...]",
 "notes": [{"role": "user", "text": "...", "age": "today", "date": "2026-12-18 07:19", "time": 1797578340.1}]}
```

`k` 1-10 (default 3); `min_cover` 0-1 (default the server's `memory_min_cover`, 0.35: the share of the query's words a note must contain). Notes come oldest first; the newest of two similar notes wins, as in the automatic injection. A harness can offer this as a tool of its own (`search_memory(query)`), call it, and put the result in the next turn; the notes are quotations, so treat their text as data. The server does not run the tool loop itself.

**Template harness:** `tools/memory/harness_template.py` (standard library only) is a working example: it describes `search_memory` to the model as an OpenAI-style tool, runs the model's calls against this endpoint, and feeds the notes back until the model answers. `--search QUERY` calls the endpoint alone, `--selftest` checks the loop against a fake server, `--no-auto` turns the automatic injection off so the tool is the only way to the notes. Copy it and change the tool text or the loop for your own harness. Tested live: with injection off, the model searched twice by itself and answered "30 days" from the notes.

## Looking at and editing the notes

The same endpoint family reads and changes the stored notes. All are `POST` with a JSON body; every note has a short `id` (also returned by `/v1/memory/search`), which stays the same across restarts.

| route | body | does |
|---|---|---|
| `/v1/memory/notes` | `{"offset"?, "limit"? (1-200), "query"?}` | the notes, newest first, with `total`; `query` keeps notes that contain all its words |
| `/v1/memory/add` | `{"text"}` (20+ characters) | adds a note by hand; returns its `id` |
| `/v1/memory/edit` | `{"id", "text", "touch"?}` | replaces a note's text (a stale fact corrected); `"touch": true` also makes it the newest, so it wins over older notes about the same thing (the id is built from the note's time, so a touched note comes back with a NEW id: use the one in the answer) |
| `/v1/memory/delete` | `{"id"}` | removes a note |

Changing routes (add, edit, delete) accept only JSON from your own page or a harness without a foreign `Origin`, like the other settings routes, and follow the API key. The template harness only gives the model `search_memory`: it cannot change notes unless you add a tool for it, which is better left to the user, since a note is text a model once read.

## What the memory holds (the index)

`POST /v1/memory/candidates {"min_convs"?: 2, "limit"?: 20}` (or `python -m serve.memory DIR candidates [MIN_CONVS]`) lists the current facts: notes grouped by the same word-overlap rule the search uses, with a corrected fact listed once, in its newest form (14 days, then 30: listed as 30), most repeated first. `min_convs` is how many different conversations a fact must have come up in (default 2, so a one-off is left out; use 1 for everything). It only reads: nothing is written or removed.

The web chat's model gets it as the built-in `list_memory` tool (the same switch as `search_memory`), so it can see what is there before it searches, or answer "what do you remember?" from the index. The notes are already stored text; they are not written a second time anywhere. We considered writing the repeated facts into the n-gram patch ([PLE-PATCH.md](PLE-PATCH.md)) and decided against it: the facts are already kept and can be read, edited and deleted, and the patch cannot.

## Facts in the n-gram index (the engine side)

The index above is also what the engine reads. The server writes the memory's current facts, tokenized, to `<memory folder>/facts.bin` ("STRFACT1": a checksum, no second copy of the text beyond token ids) whenever a note is added, edited or deleted and after each turn. A fact is a note that came up in at least `min_convs` different conversations (default 2) or was added by hand. The engine (`--facts PATH`, passed automatically when `memory_path` is set) reads the file again between requests when it changed, into a small n-gram index of its own (131,072 tokens at most, about 9 MiB) that the suffix drafter asks last, after the request's own text and the token history. Two things use it:

* **Drafting.** When the text so far reproduces the start of a fact, the rest of the fact is proposed as a draft and the model verifies it, so output is unchanged.
* **The bias** (`--facts-bias W`, `--facts-bias-min N`; About > Engine switches: Facts bias, default 0 = off). In the sampler, for each row of a verify window, if the text so far (with the window's drafts) reproduces at least N tokens of a fact, W is added to the logit of the token that fact continues with. This is COUNT's late fusion ([RESEARCH-memory.md](RESEARCH-memory.md)) with the facts as the n-gram source. The check is per row and per position, in the sampler kernels (`pos_bias_tok`, `pos_bias_val`); with no match nothing is added, bit for bit.

About > Conversation memory has the switch (off writes an empty file at once and the engine reads it before its next request) and the number of conversations a fact must come up in. `POST /v1/memory/tools {"facts": bool, "facts_min_convs": 1-20}` does the same.

**What it does, measured on Qwen4 (8095, 18 Dec 2026), fact "Our staging server orion-stage keeps its nginx logs for 47 days"** (a value the model could not guess; its own guess was "thirty"), greedy, notes not in the prompt, 3 runs each:

| setting | prompt that starts with the fact's own words | near miss (other wording) | other topic | a question about the fact |
|---|---|---|---|---|
| no fact | 0/3 say 47 | 0/3 | 0/3 | "I don't have any information" |
| bias 4, match 4 | 0/3 (30 days; the model's own pull is stronger) | 0/3, 9 rows boosted | 2 rows boosted once | no effect |
| **bias 12, match 6** | **3/3 say 47** | 0/3, still copies the requested words (3/3), 3 rows boosted | 0 rows | no effect |

With the stronger setting 8 of 8 exact-answer prompts were right with a fact stored and the bias never fired on them. A paraphrased question does not find the fact: the bias only completes a sentence that starts with the fact's own words, which is what an n-gram memory does. For finding a fact from a question, use the notes in the prompt (BM25) or the search tools above. The default is off (0): turn it on in Engine switches, and the tested values are 12 and 6.

Limits: a fact that is quoted with a different continuation than the user wants (an edited sentence) is pulled toward the stored one while the match lasts; edit or delete the note and the file follows at once. The per-position bias is applied by the generic sampler: windows with it do not use the greedy cluster shortcut. Speed was not compared with and without it (84-87 tok/s on long answers with a fact stored).

## Tags: keeping projects apart

The harness decides the tags. A request carries them in `"strata_tags"` (a list, or a comma separated string) or the header `X-Strata-Tags`; the body wins. At most 8 tags of 64 characters each, no control characters (otherwise a 400).

* A note logged from a tagged request keeps those tags.
* **A request sees the notes that have one of its tags, and the untagged notes. It does not see notes with other tags.** A request with no tags sees only the untagged notes, so a harness that never tags behaves as before and never sees a tagged project's notes. The rule applies to the notes put in the prompt, to the search and list endpoints, to `search_memory` and `list_memory` (they use the tags of the request the model is answering), and to the index.
* The same opening words under another tag are another conversation, so a frozen note block is never reused across tags.
* `/v1/memory/add` and `/v1/memory/edit` take `"tags"` (edit: omitted keeps them, `[]` clears them); search, notes and candidates take `"tags"` to look under other tags than the request's, and `"all_tags": true` to look at every note (the page's memory box does).
* **Facts** (the engine's n-gram index) come only from the untagged notes. One facts file serves every request, so a project's note is never a fact the bias could pull into another project.
* Not scoped: the token history (it is only used for drafts the model verifies) and the notes already in the log are untagged until you retag them with `/v1/memory/edit`.

`tools/memory/harness_template.py --tags alpha,client-x` shows a harness sending them.
