# Conversation memory: notes from earlier conversations in a new one

A new conversation can start with the few most relevant passages of earlier ones. Off unless the server config names a folder: `"memory_path": "/path/to/folder"`
(the folder is owner-only; `memory.jsonl` in it holds every finished turn as text, one JSON line each; delete the folder to forget everything).

## How it works (serve/memory.py, serve/memory_hook.py)
- **Logging.** When an answer has finished, the user's last message and the answer are appended as text (turns under 20 characters are skipped; a turn is cut at 8,000
  characters; the file keeps at most 50 MB, dropping the oldest half). Nothing is logged for a client that left before the answer ended, for a warm prefill, or when the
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
