#!/usr/bin/env python3
"""Builds the general prompt set (kd/prompts_v1.jsonl) from material inside this repository only: docs/*.md paragraphs and
tools/*.py functions. No downloads, no user files, nothing outside the repo. Deterministic (seed 1).

Categories (60 each): document (summarise an excerpt), writing (rewrite for a general reader), code (explain a function),
reasoning (judge a claim against the excerpt's evidence, step by step), chat (explain a heading to a newcomer).
Split by prompt: every prompt with index % 5 == 0 is "heldout" (60 of 300), the rest "train".

Run: python3 tools/expert_train/kd/build_prompts.py  (writes kd/prompts_v1.jsonl next to this file)
"""
import ast
import glob
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "prompts_v1.jsonl")
rng = random.Random(1)


def paragraphs():
    out = []
    for p in sorted(glob.glob(os.path.join(REPO, "docs", "*.md"))):
        text = open(p, encoding="utf-8", errors="replace").read()
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if 200 <= len(para) <= 380 and "```" not in para and "|" not in para and not para.startswith("#"):
                out.append((os.path.basename(p), para))
    return out


def headings():
    out = []
    for p in sorted(glob.glob(os.path.join(REPO, "docs", "*.md"))):
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.match(r"^#{2,3} (.{8,80})$", line.strip())
            if m:
                out.append((os.path.basename(p), m.group(1)))
    return out


def functions():
    out = []
    for p in sorted(glob.glob(os.path.join(REPO, "tools", "*.py"))):
        src = open(p, encoding="utf-8", errors="replace").read()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and 6 <= (node.end_lineno - node.lineno) <= 30:
                body = "\n".join(lines[node.lineno - 1:node.end_lineno])
                if len(body) <= 900:
                    out.append((os.path.basename(p), body))
    return out


def main():
    para, head, fn = paragraphs(), headings(), functions()
    rng.shuffle(para)
    rng.shuffle(head)
    rng.shuffle(fn)
    prompts = []
    for i in range(60):
        src, t = para[i % len(para)]
        prompts.append(("document", src, "Summarise this passage in three sentences:\n\n" + t))
    for i in range(60):
        src, t = para[(i + 60) % len(para)]
        prompts.append(("writing", src, "Rewrite this paragraph for a general reader, keeping every fact:\n\n" + t))
    for i in range(60):
        src, body = fn[i % len(fn)]
        prompts.append(("code", src, "Explain what this Python function does and name one risk in it:\n\n```python\n" + body + "\n```"))
    for i in range(60):
        src, t = para[(i + 120) % len(para)]
        prompts.append(("reasoning", src, "Here is a note from the project. Does its evidence support its conclusion? "
                                           "Think it through step by step, then answer in two sentences.\n\n" + t))
    for i in range(60):
        src, h = head[i % len(head)]
        prompts.append(("chat", src, "I am new to this. Explain '%s' in plain words, with one short example." % h))
    rows = []
    for k, (cat, src, text) in enumerate(prompts):
        rows.append(dict(id="p%03d" % k, category=cat, source=src, split="heldout" if k % 5 == 0 else "train",
                         messages=[{"role": "user", "content": text}]))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    held = sum(r["split"] == "heldout" for r in rows)
    print("wrote %s: %d prompts (%d heldout)" % (OUT, len(rows), held))


if __name__ == "__main__":
    main()
