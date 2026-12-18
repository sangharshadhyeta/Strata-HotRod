# Outcomes for finished completions (`/v1/feedback`)

What a learner can use without rerunning a question: the client says what happened to a completion, and the server turns the labels into **preference pairs of the same prompt**. Both answers in a pair are to the same question, so the question's difficulty cancels out. This is the signal `DESIGN-living-model.md` §7.1 asks for (a regenerate or an edit: the kept text is chosen, the replaced one rejected). Needs `"memory_path"` in the config (the log lives beside the notes); `"memory_feedback": false` turns it off.

## Labelling a completion

`POST /v1/feedback`

| field | |
|---|---|
| `id` | the `id` of the completion (`chatcmpl-…`; for `/v1/messages` the message id). The server remembers the last 500 finished completions **in memory only**: nothing is written for a completion nobody labels. |
| (opt-out) | A request sent with `"strata_memory": false` is not remembered at all, so it cannot be labelled by id; label it with `messages` and `answer`. A server with no `memory_path` has no feedback log. |
| `label` | `accepted`, `rejected` (a regenerate is a rejection of the answer it replaced), or `edited` (needs `text`: the answer the client kept). |
| `text` | with `edited`: the kept text. |
| `messages`, `answer` | when the id has left the ring or the server restarted: the prompt messages and the answer to label. |
| `tags` | optional; the default is the tags of the request that made the completion (see MEMORY.md, "Tags"). |

The labelled prompt and answer are appended as one JSON line to `<memory folder>/feedback.jsonl` (mode 0600, about 20 MB kept; the oldest half goes when it is full). The answer is the labelled completion's text, the prompt is the messages rendered as `role: text`. The route follows the API key and refuses a foreign `Origin`, like the other writing routes.

## Reading the pairs

`POST /v1/feedback/pairs {"limit"?: 1-2000, "tags"?, "all_tags"?}` returns `{"pairs": [{"prompt", "chosen", "rejected", "source", "tags", "t"}], "labels", "accepted", "rejected", "edited", "pair_count", "remembered"}`, newest first.

* `edited` gives (the edit, the answer it replaced).
* An `accepted` and a `rejected` answer to the **same messages** give (the accepted, the rejected).
* Identical or empty texts are not pairs. An `accepted` answer with no rejected twin is a label, never a pair: a learner must not be trained to raise the probability of answers the model already gives.
* A request sees the pairs with its own tags and the untagged ones, as for the notes.

## What it is for

The router-correction learner (`ROUTER-CORRECTION.md`) scores a candidate correction on these pairs in idle time: the model's probability of the chosen text minus the rejected one, teacher-forced, forward only, no sampling and no rerun. Gates in `DESIGN-living-model.md` §6 and `outcome_trainer_notes.md` apply: a fresh held-out block, the paired standard error, a null (a random correction of the same size, and the chosen and rejected swapped), and a bound on the change from the base model. None of that scoring is built yet; this is the part that collects the labels.

```
curl -s localhost:8095/v1/feedback -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
     -d '{"id": "chatcmpl-0123456789abcdef01234567", "label": "edited", "text": "Canberra"}'
```
