# The token history: what the engine remembers of every request

One small file per model (`--suffix-history PATH`; the server key `"suffix_history"`) holds the token ids of every request the engine has served, prompt and
answer. It is an append log ("STRSFX02"): a header (the model's vocabulary size, so another model's file is refused), then one record per request:
a count, the ids, a checksum. A request is appended the moment it ends, while the engine is idle (no timer; only the tokens that are new, so a
continued conversation adds its new turn). The file is rewritten whole only when the history drops its oldest half (the capacity is
`--suffix-history-tokens`, default 500,000 tokens, 32 MiB of RAM and 2 MB on disk; 2,000,000 would be 128 MiB of RAM) or when a load found a torn last record, an old-version file, or more
than fits. Reading a file drops a damaged last record and keeps the ones before it.

**Either setting saves tokens.** `"suffix_history"` names the file; when it is not set but `"prompt_cache_path"` is, the server derives `<prompt cache folder>.tokens`
(`"token_history": false` turns that off).

## What it is for
- **Speed (the repeat drafter).** The suffix drafter asks the history when the current request has no match of its own; the model still verifies every guess, so the
  output is the same, only faster. Measured on 8095 (Qwen4 RCO, `--spec 4` with the MTP head): the history is used (40 suffix windows in a repeated request against 5,
  88% of those drafts accepted) but the speed did not change (104.0 -> 100.4, 97.7 -> 98.7, 90.9 -> 90.0, 88.3 -> 87.0 tok/s on the second run of the same prompt, the
  control with the history off 103.9 -> 106.2, 98.7 -> 96.1, 85.7 -> 87.7, 96.3 -> 91.4): the MTP head already accepts about as many tokens per window, and a window
  holds at most 5. A longer window for long exact matches would be the lever; not built.
- **As a record.** It is the one place that keeps everything that was said, 4 bytes a token. Anything that needs the past text (retrieval into the prompt, mining
  habits, a writer for the n-gram patch) reads it; none of those exists yet. It does not by itself change what the model writes.

## The prompt cache is a different thing
The prompt cache saves the model's STATE (about 15 KB a token, 836 MB for a 57,678-token session) so an identical start of a prompt is not read again; the session's
tokens are 303 KB of that. The history keeps only the tokens, for good, after the state of an old session has been dropped. A saved session helps a prompt that
continues it, and the client sends the whole prompt again, so the tokens alone do NOT make an old session reusable: there is no useful "tokens-only" cache tier.
`python -m serve.token_history backfill PROMPT_CACHE_DIR HISTORY_FILE VOCAB` adds the tokens of sessions saved before the history existed.

## Checked
Unit tests (`suffix_drafter_test`, `serve/test_token_history.py`, `serve/test_suffix_history_config.py`), two mutations of the file code caught, a Python-writes /
engine-reads and engine-appends / Python-reads cross-check, and live on 8095: tokens written within 0.5 s of an answer, the file clean after 8 requests, 12 of 12 exact
answers right (a first run with a 30-token cap cut the thinking off: not a fault of the engine).
