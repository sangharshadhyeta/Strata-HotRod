"""Scores one run's result file (the unbounded_ask.py output: {"questions": [...]}) with the reward rules.

Token count of a question = completion_tokens (the server's count of the whole reply, thinking included), as the gate's
reader uses.  ref_tokens of a question = the median over the baseline (host alone) repeats of the tokens of the FINISHED
baseline runs; a question with no finished baseline run has no reference (its length term is 0).
"""
import json
import statistics

import rules


def load_rows(res_path):
    """{id: row} of a result file; {} when the file is missing (the caller treats missing rows as void)."""
    try:
        with open(res_path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    return {r["id"]: r for r in d.get("questions", [])}


def refs_from_baselines(baseline_rows_list):
    """baseline_rows_list: one {id: row} per host-alone repeat.  Returns {id: median finished tokens or None}."""
    per_id = {}
    for rows in baseline_rows_list:
        for qid, r in rows.items():
            if r.get("status") == "DONE" and r.get("finish_reason") == "stop" and r.get("completion_tokens"):
                per_id.setdefault(qid, []).append(float(r["completion_tokens"]))
    return {qid: statistics.median(v) for qid, v in per_id.items()}


def score(questions, rows, refs):
    """questions: [{'id', 'answer'}] (the set, in order); rows: {id: row}; refs: {id: ref tokens or None}.
    Returns one dict per question: id, expected, answer, correct, status, finish, tokens, ref, reward, label, wall_s, content."""
    out = []
    for q in questions:
        qid = q["id"]
        r = rows.get(qid)
        if r is None:
            status, finish, tokens, content, wall = "NOT_RUN", None, None, "", None
        else:
            status = r.get("status") or "ERROR"
            finish = r.get("finish_reason")
            tokens = r.get("completion_tokens")
            content = r.get("content") or ""
            wall = r.get("wall_s")
        ref = refs.get(qid)
        correct = rules.is_correct(content, q["answer"]) if status == "DONE" else False
        reward, label = rules.question_reward(status, finish, correct, tokens, ref)
        out.append({"id": qid, "expected": q["answer"], "answer": rules.extract_answer(content), "correct": correct,
                    "status": status, "finish": finish, "tokens": tokens, "ref": ref, "reward": reward, "label": label,
                    "wall_s": wall, "content": content})
    return out


def has_void(per_q):
    return any(q["reward"] is None for q in per_q)


def solve_rate(per_q):
    """Share of questions that are right (finished and exact): the calibration number."""
    if not per_q:
        return None
    return sum(1 for q in per_q if q["label"] == "right") / float(len(per_q))
