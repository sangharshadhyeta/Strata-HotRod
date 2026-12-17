#!/usr/bin/env python3
"""Builds the general prompt set (kd/prompts_v1.jsonl) from PUBLIC local text only. Nothing private: no user files, no home
directories, no ThinkVest data, no downloads. Deterministic (seed 1).

Sources (each prompt records its source, and the manifest prints the share of each):
  repo      this repository's docs/*.md paragraphs and headings, tools/*.py functions        (open source, this project)
  sysdoc    /usr/share/doc/*/README*, *.md, *.rst, *.txt of installed system packages      (package documentation)
  pydoc     README text inside installed Python packages' METADATA (site-packages/*.dist-info) (library documentation)
  stdlib    Python standard-library functions (/usr/lib64/python3.9/*.py, PSF licence)     (code)
Copyright, licence, changelog and NEWS files are skipped.

Categories: prose prompts cycle document, writing, reasoning, chat; code prompts are "explain this function".
Split by prompt: index % 5 == 0 is "heldout" (about 20 % of every source).

Run: /usr/bin/python3 tools/expert_train/kd/build_prompts.py  (writes kd/prompts_v1.jsonl and kd/prompts_v1.manifest.json)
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
MAN = os.path.join(HERE, "prompts_v1.manifest.json")
SKIP = re.compile(r"(copyright|licen[cs]e|copying|changelog|changes|news|authors|todo|history)", re.I)
N_PER = dict(repo=100, sysdoc=100, pydoc=50, stdlib=50)
PROSE = ["document", "writing", "reasoning", "chat"]


def paragraphs(files):
    out = []
    for p in files:
        try:
            text = open(p, encoding="utf-8", errors="strict").read()
        except (UnicodeDecodeError, OSError):
            continue
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if 200 <= len(para) <= 380 and "```" not in para and "|" not in para and not para.startswith(("#", "=", "-", "*")):
                out.append((p, para))
    return out


def repo_sources():
    files = sorted(glob.glob(os.path.join(REPO, "docs", "*.md")))
    paras = paragraphs(files)
    funcs = []
    for p in sorted(glob.glob(os.path.join(REPO, "tools", "*.py"))):
        funcs += pyfuncs(p)
    return paras, funcs


def sysdoc_sources():
    files = []
    for pat in ("README*", "*.md", "*.rst", "*.txt"):
        files += glob.glob("/usr/share/doc/*/" + pat)
    files = sorted(f for f in set(files) if os.path.isfile(f) and not SKIP.search(os.path.basename(f)) and os.path.getsize(f) < 200_000)
    return paragraphs(files)


def pydoc_sources():
    files = []
    for d in sorted(glob.glob("/usr/local/lib/python3.9/site-packages/*.dist-info") + glob.glob("/usr/lib/python3.9/site-packages/*.dist-info")):
        m = os.path.join(d, "METADATA")
        if os.path.isfile(m):
            text = open(m, encoding="utf-8", errors="replace").read()
            body = text.split("\n\n", 1)[1] if "\n\n" in text else ""
            tmp = os.path.join("/tmp", "kdmeta_" + os.path.basename(d) + ".txt")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(body)
            files.append(tmp)
    return paragraphs(files)


def pyfuncs(path):
    try:
        src = open(path, encoding="utf-8", errors="replace").read()
        tree = ast.parse(src)
    except (SyntaxError, OSError, ValueError):
        return []
    lines = src.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and 6 <= (node.end_lineno - node.lineno) <= 30:
            body = "\n".join(lines[node.lineno - 1:node.end_lineno])
            if len(body) <= 900:
                out.append((path, body))
    return out


def stdlib_sources():
    out = []
    for p in sorted(glob.glob("/usr/lib64/python3.9/*.py"))[:200]:
        out += pyfuncs(p)
    return out


def prose_prompt(cat, text):
    if cat == "document":
        return "Summarise this passage in three sentences:\n\n" + text
    if cat == "writing":
        return "Rewrite this paragraph for a general reader, keeping every fact:\n\n" + text
    if cat == "reasoning":
        return ("Here is a passage. Does its evidence support its conclusion? Think it through step by step, "
                "then answer in two sentences.\n\n" + text)
    return "I am new to this. Explain the following in plain words, with one short example:\n\n" + text


def code_prompt(body):
    return "Explain what this Python function does and name one risk in it:\n\n```python\n" + body + "\n```"


def main():
    rng = random.Random(1)
    srcs = dict(repo=repo_sources(), sysdoc=(sysdoc_sources(), []), pydoc=(pydoc_sources(), []), stdlib=([], stdlib_sources()))
    prompts = []
    for name in ("repo", "sysdoc", "pydoc", "stdlib"):
        prose, code = srcs[name] if name == "repo" else srcs[name]
        if name == "repo":
            prose, code = srcs["repo"]
        rng.shuffle(prose)
        rng.shuffle(code)
        n = N_PER[name]
        n_code = min(len(code), n // 4) if name == "repo" else (n if name == "stdlib" else 0)
        n_prose = n - n_code
        for i in range(n_prose):
            src, t = prose[i % len(prose)]
            prompts.append((name, src, PROSE[i % 4], prose_prompt(PROSE[i % 4], t)))
        for i in range(n_code):
            src, body = code[i % len(code)]
            prompts.append((name, src, "code", code_prompt(body)))
    rng.shuffle(prompts)
    rows = []
    for k, (name, src, cat, text) in enumerate(prompts):
        rows.append(dict(id="p%03d" % k, source=name, category=cat, file=os.path.relpath(src, "/") if src.startswith("/") else src,
                         split="heldout" if k % 5 == 0 else "train", messages=[{"role": "user", "content": text}]))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = len(rows)
    share = {}
    for r in rows:
        share[r["source"]] = share.get(r["source"], 0) + 1
    cats = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    man = dict(prompts=total, heldout=sum(r["split"] == "heldout" for r in rows),
               source_share={k: round(v / total, 3) for k, v in sorted(share.items())},
               category_share={k: round(v / total, 3) for k, v in sorted(cats.items())},
               sources_licence="repo: this project; sysdoc: installed package docs; pydoc: installed Python packages' README text; "
                               "stdlib: Python standard library (PSF licence). No private files.")
    with open(MAN, "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
