"""Budget arithmetic of the outcome trainer: what a night buys.  Pure functions (no engine, no GPU).

A question costs min(cap, tokens / tok_s) seconds (the host alone at tok_s tokens per second; the cap ends a longer one).
A SESSION (one server start running one question set) costs start_s + K questions.  Each trial is one session (the spec
is read once, at the engine's start: src/core/verify.cpp reads STRATA_QDH_ROW in Verifier::run, so a changed spec needs
a new start).  A night starts with two host-alone sessions (TRAIN and validation block 0).  A check costs two or three
sessions; it happens at most once per generation, so one check is charged per 2 * lam_pairs trials (check_sessions
sessions, 2.5 on average: 2 for the first check, 3 later).

Every number is an input: the token rate (110 tok/s, measured on this box for the 35B host), the median tokens per
question (a probe measures it: calibrate.py), and the server start (NOT measured here: 180 s is a placeholder).
"""
TOK_S = 110.0
START_S = 180.0
CHECK_SESSIONS = 2.5
BASELINE_SESSIONS = 2


def question_seconds(tokens, cap_s, tok_s=TOK_S):
    return min(float(cap_s), float(tokens) / float(tok_s))


def session_seconds(k, q_s, start_s=START_S):
    return k * q_s + start_s


def estimate(hours, k, cap_s, tokens, tok_s=TOK_S, start_s=START_S, lam_pairs=2):
    """The trials a night of `hours` buys with these options (median tokens per question = `tokens`)."""
    q_s = question_seconds(tokens, cap_s, tok_s)
    t = session_seconds(k, q_s, start_s)
    per_trial = t * (1.0 + CHECK_SESSIONS / (2.0 * lam_pairs))
    budget = hours * 3600.0 - BASELINE_SESSIONS * t
    n = int(budget // per_trial) if budget > 0 else 0
    return {"hours": hours, "k": k, "cap_s": cap_s, "tokens": tokens, "tok_s": tok_s, "start_s": start_s,
            "lam_pairs": lam_pairs, "question_s": round(q_s, 1), "session_s": round(t, 1),
            "per_trial_s": round(per_trial, 1), "trials": n, "generations": n // (2 * lam_pairs)}


def max_tokens_for(trials, hours, k, cap_s, tok_s=TOK_S, start_s=START_S, lam_pairs=2):
    """The largest median token count per question for which the night still buys `trials` trials (bisection)."""
    lo, hi = 1.0, float(cap_s) * tok_s
    if estimate(hours, k, cap_s, lo, tok_s, start_s, lam_pairs)["trials"] < trials:
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if estimate(hours, k, cap_s, mid, tok_s, start_s, lam_pairs)["trials"] >= trials:
            lo = mid
        else:
            hi = mid
    return lo
