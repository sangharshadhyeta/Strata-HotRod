"""Reward, removal and parent rules of the outcome trainer (pure functions: no I/O, no engine).

REWARD PER QUESTION (the owner's rule, 15 Dec):
    right, finished (finish_reason stop) and the exact answer  ->  +1  +  0.5 * clip(1 - tokens / ref_tokens, -1, 1)
    wrong answer, finished                                     ->  -1   (no length term: a short wrong answer is never rewarded)
    unfinished (timeout, finish_reason length, no finish)      ->  -0.5 (no length term)
    ERROR / NOT_RUN (the engine or the client failed)          ->  void: the trial is re-run once, then it is void and not scored
REWARD PER TRIAL: the mean over its questions.

REMOVAL: a trial whose mean reward is strictly below the host-alone baseline's mean reward on the SAME questions is removed:
it is kept in the ledger with its verdict, is never a parent, and never generates offspring.
PARENTS: the top ceil(mu_frac * kept) kept trials by reward, plus the elite (best-so-far, validated on fresh questions).

ANSWER: the text after the LAST 'ANSWER:' tag on its line, with commas and spaces removed, compared to the expected answer
with the same stripping.  This extraction only PROPOSES a verdict; every answer is logged in full for reading.
"""
import math

ANSWER_TAG = "ANSWER:"
R_CORRECT = 1.0
R_WRONG = -1.0
R_UNFINISHED = -0.5
LENGTH_WEIGHT = 0.5
VOID_STATUSES = ("ERROR", "NOT_RUN")


def extract_answer(content):
    """The text after the last 'ANSWER:' on its line, stripped (None when the tag is absent)."""
    if not content:
        return None
    i = content.rfind(ANSWER_TAG)
    if i < 0:
        return None
    return content[i + len(ANSWER_TAG):].split("\n", 1)[0].strip()


def normalise(text):
    """Commas and spaces removed (the comparison rule; nothing else is stripped)."""
    return "".join(ch for ch in text if ch not in ", ")


def is_correct(content, expected):
    answer = extract_answer(content)
    if answer is None or expected is None:
        return False
    return normalise(answer) == normalise(str(expected))


def length_term(tokens, ref_tokens):
    """0.5 * clip(1 - tokens/ref, -1, 1); 0 when either number is missing (no reference, no count)."""
    if tokens is None or not ref_tokens or ref_tokens <= 0:
        return 0.0
    return LENGTH_WEIGHT * max(-1.0, min(1.0, 1.0 - float(tokens) / float(ref_tokens)))


def question_reward(status, finish_reason, correct, tokens, ref_tokens):
    """(reward, label).  label: right | wrong | unfinished | void.  reward None for void."""
    if status in VOID_STATUSES:
        return None, "void"
    finished = status == "DONE" and finish_reason == "stop"
    if not finished:
        return R_UNFINISHED, "unfinished"
    if not correct:
        return R_WRONG, "wrong"
    return R_CORRECT + length_term(tokens, ref_tokens), "right"


def mean_reward(per_q):
    """Mean of the per-question rewards; None when any question is void or the list is empty."""
    vals = [q.get("reward") for q in per_q]
    if not vals or any(v is None for v in vals):
        return None
    return sum(vals) / len(vals)


def verdict(per_q, base_mean, invalid_reason=None):
    """(verdict, reward).  verdict: kept | removed:below_baseline | void:<why> | invalid:<why>."""
    if invalid_reason:
        return "invalid:" + invalid_reason, None
    r = mean_reward(per_q)
    if r is None:
        return "void:a question was not run (ERROR or NOT_RUN after the retry)", None
    if base_mean is not None and r < base_mean:
        return "removed:below_baseline", r
    return "kept", r


def rank_weights(n):
    """Recombination weights for n parents sorted best first (log-rank, normalised; one parent gets weight 1)."""
    if n <= 0:
        return []
    if n == 1:
        return [1.0]
    raw = [math.log(n + 0.5) - math.log(i + 1.0) for i in range(n)]      # CMA-ES log-rank weights for mu = n parents
    s = sum(raw)
    return [w / s for w in raw]


def select_parents(kept, mu_frac, elite=None):
    """kept: [{'trial', 'u', 'reward'}] of the kept trials of one generation (removed ones are never passed in).
    Returns the parents best first: the top ceil(mu_frac * n) kept trials (at least one when any is kept) and the elite
    (best-so-far), which is always a parent when it exists (elitism).  Each parent is a dict with 'u' and 'reward'."""
    parents = []
    if kept:
        n = max(1, int(math.ceil(mu_frac * len(kept))))
        parents = sorted(kept, key=lambda t: -t["reward"])[:n]
    if elite is not None:
        parents = [p for p in parents if p.get("trial") != elite.get("trial")]
        parents.append(elite)
    return sorted(parents, key=lambda t: -t["reward"])


def paired_se(diffs):
    """Mean and standard error of paired per-question differences (se 0 when n < 2)."""
    n = len(diffs)
    if n == 0:
        return None, None
    m = sum(diffs) / n
    if n < 2:
        return m, 0.0
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    return m, math.sqrt(var / n)
