# Expert training (Qwen4-35B-A3B, new experts): notes and results

Status: work in progress on branch expert-train. Sections are added as each part is measured.

## 1. Teacher-signal loss (copied from DistillKit)

`tools/expert_train/kd_loss.py` holds the sparse (top-k teacher) KL and the missing-probability handling copied from
DistillKit (Apache-2.0, commit 59573b8; the licence text is in `tools/expert_train/LICENSE-DistillKit.txt`, the header
of kd_loss.py lists the source files and what was changed: plain torch inputs, no transformers/TeacherSignal wrappers,
no JSD/TVD/hidden-state losses). `tools/expert_train/test_kd_loss.py` checks it against a dense KL computed separately in
numpy float64 (8 tests, all pass): full-support teacher, partial support with ZERO (teacher renormalised over its top-k,
student over the full vocabulary, as DistillKit does), SYMMETRIC_UNIFORM (k+1-outcome KL with a tail), temperature 2, mask,
chunking, the CE + KL combination with padded teacher slots, and the gradient reaching the student logits.

Trainer loss = next-token cross entropy on the verified target tokens (always), plus `kl_weight` times the sparse KL to
the teacher's top-k log-probabilities when the training file has them.

### 1.1 Training file format (`kdtrain-v1`, one .npz per text)

| key | shape, dtype | meaning |
| --- | --- | --- |
| `tokens` | [n] int32 | the verified target token of each position (the token that follows it in the text) |
| `loss_mask` | [n] uint8 | 1 where the position is scored; 0 for the last row (no next token) and any unverified position |
| `teacher_ids` | [n, K] int32, optional | the teacher's top-K token ids at each position; -1 marks a padding slot |
| `teacher_logprobs` | [n, K] float32, optional | the teacher's natural-log probabilities for those ids, at teacher temperature 1 |

The KL term is used only when both teacher keys are present; `kl_weight` = 0 gives pure cross entropy. The input
hidden states come from the recordings (see the trainer), not from this file.

### 1.2 Can HotRod's server return top-k log-probabilities today? No, not over the API

- `serve/server.py` has no `logprobs` or `top_logprobs` request or response field (grep of serve/ finds none; the chat
  endpoints are listed at serve/server.py:6). Responses carry text and tool calls only.
- The engine can write top-k teacher-forced log-probabilities, but only to a file: with `STRATA_LOGPOS=<path>` and
  `STRATA_LOGPOS_TOPK=K`, each read token gets a TSV row with the K most likely `id:logprob` pairs
  (src/core/verify.cpp:8382-8390; the writer is called from src/program/generate.cpp:16904-16916). This is an engine
  environment switch, not an API.
- So a Qwen3.8 teacher on HotRod needs either that dump (run teacher-forced over the training texts, offline) or a
  server change to return top-k logprobs. Neither is built here.
