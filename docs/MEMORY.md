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
