# Research behind the n-gram patch, the token history and the conversation memory

What each feature took from published work, what it did not take, and what our own tests found. The code and measurements are in
[PLE-PATCH.md](PLE-PATCH.md), [TOKEN-HISTORY.md](TOKEN-HISTORY.md), [MEMORY.md](MEMORY.md) and [FOOTPRINT.md](FOOTPRINT.md).

## Credits

| work | what we used from it |
|---|---|
| **Delta N-gram** ([arXiv 2610.31125](https://arxiv.org/abs/2610.31125)) | The idea of a small, sparse patch on the model's n-gram (per-layer embedding) table: `T = T0 + patch`, with the paper's D1 update (`Δ ← (1−w)Δ + A`, blending new content over old in place) and its optional decay (α) that forgets. Our `--ple-patch` store implements D1 and the decay (`src/ngram/ple_patch.cpp`). We did **not** implement the paper's trained writer; see below. |
| **Temporal Validity in Retrieval Memory** ([arXiv 2606.26511](https://arxiv.org/abs/2606.26511)) | The finding that embedding similarity cannot tell a contradiction from a duplicate, and that a deterministic rule on (subject, relation, object) cut stale answers sharply (the authors report about 15-40% down to about 0). Our memory uses the same lesson in a simpler form: among similar notes the newer one wins, and strong matches are listed newest first. We did not build the triple extraction. |
| **STALE** ([arXiv 2605.06527](https://arxiv.org/abs/2605.06527)) | A benchmark for stale facts in memory; read to design our own stale-fact test (plant "14 days", change it to "30 days", ask in a new conversation). We did not run the benchmark itself. |
| **EngramEdit** ([arXiv 2610.10533](https://arxiv.org/abs/2610.10533)) | Editing facts in n-gram memory; read as related work for the patch's writer. Not used in code. |
| **Mem0** | Read as the example of a memory that overwrites; critics note that overwriting loses the earlier state. Our memory keeps every note and lets the newer one win at read time, so an edit or delete is always an explicit action. |
| **BM25** (Robertson and Zaragoza) | The ranking in `serve/memory.py` (k1 1.5, b 0.75), with light stemming and a coverage threshold of our own. |
| **nomic-embed-text-v1.5** (Nomic AI) | Tested as an embedding retriever (see below); not enabled. |
| Suffix-style repeat drafting | The token history feeds the engine's existing suffix drafter; the drafter's design is described in [TOKEN-HISTORY.md](TOKEN-HISTORY.md). |

## What we found

**The patch.** An empty or all-zero patch is byte-identical to no patch. Any non-zero patch moves later log-probabilities by about
0.15-0.2 nats (the model's noise floor). A random-direction search lifted an invented answer by +4.9 nats on unseen contexts, but
it was blunt (KL 0.37, leaked through the bigram rows; the gain on fresh contexts was +2.15). A trigram-only search with a KL
penalty, and aliasing another phrase's rows, found nothing. **No cheap writer works; only the paper's trained writer showed a
gain.** The patch stays experimental and off.

**The token history.** The persistent history is used by the drafter (40 suffix windows against 5, 88% accepted on 8095) but gave
no measurable speed-up, because the MTP drafter already accepts about as many tokens per window. Output is unchanged, since the
model verifies every draft.

**The memory.** On 748 passages from 10 documents and 16 paraphrased questions:

| retriever | recall@1 | recall@3 | MRR |
|---|---|---|---|
| BM25 | 9/16 | 11/16 | 0.624 |
| nomic 768-d | 6/16 | 10/16 | 0.483 |
| nomic 256-d | 5/16 | 9/16 | 0.421 |
| hybrid (0.5 BM25 + 0.5 nomic) | 10/16 | 12/16 | 0.680 |
| reciprocal rank fusion | 8/16 | 12/16 | 0.618 |

Embeddings rescue pure paraphrases (ranks 526 to 12, and 264 to 28) but lose on exact words and numbers. The hybrid gain is
small, and a separate embedding process costs about 0.4-1 GB of RAM, so it is not enabled. If it is ever added, vectors would be
a rebuildable cache keyed by note id, with no copy of the text.

**Stale facts.** The first live test failed (the model answered "14 days" after the fact had changed to 30), because assistant echoes of the old fact were logged,
words were not stemmed ("log" against "logs"), and recency was not used. After the fixes (stemming, newest first among strong
matches, newer wins among similar notes, model answers not logged by default) the clean rerun answered "30 days (updated from the
previous 14-day setting)".

## Not built, and why

- The paper's **trained writer** for the patch: a training run, not a quick change, and not needed: the facts are already stored as notes, so writing them into the patch would keep each one twice. The memory's index (`list_memory`) exposes what is held instead.
- **COUNT's late fusion on the facts** is built: the memory's facts are the n-gram source and the engine adds a bias to the token a fact continues with (docs/MEMORY.md, "Facts in the n-gram index"). At weight 12 and a 6-token match it recalled a stored value the model could not guess in 3 of 3 runs on the fact's own wording, and did nothing for a paraphrased question.
- A **closed-form writer** (rows built straight from a fact, no search): tested first with a linear decoding probe on the table's own rows; the rows decoded the next token at 0.19 top-1 against 0.28 for a plain current-token lookup, so it was not built ([PLE-PATCH.md](PLE-PATCH.md#closed-form-rows-from-facts-the-decoding-test-18-dec-negative)).
- **Triple-based supersession** (subject, relation, object): needs an extraction step that is reliable on free text; the newer-wins rule covers the common case.
- **LLM-based consolidation** of stale notes: only worth doing as a dry run the user approves, since a model rewriting the user's notes can be wrong.
- **Per-user scoping** of notes by API key: proposed, not built.
