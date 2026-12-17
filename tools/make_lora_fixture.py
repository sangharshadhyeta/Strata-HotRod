"""tools/make_lora_fixture.py - writes SYNTHETIC LoRA adapters for the qwen4exp engine, for the loader's tests.

Two formats, the same tensors (seeded random values, the shapes of Qwen4-35B-A3B / qwen4exp):
  --format peft   a PEFT folder: adapter_config.json + adapter_model.safetensors
                  keys  base_model.model.model.layers.<L>.<module>.lora_A.weight  shape [r, in]
                        base_model.model.model.layers.<L>.<module>.lora_B.weight  shape [out, r]
  --format gguf   a llama.cpp-style LoRA GGUF: general.type = adapter, adapter.type = lora,
                  general.architecture = qwen4exp, adapter.lora.alpha (f32), and per projection
                  blk.<L>.<ggml>.weight.lora_a (GGUF shape [in, r]) and .lora_b (shape [r, out])

Nothing here is a real adapter: the values are random.  The bad cases (--bad) write one thing the engine must refuse,
so each refusal can be checked: router, expert, embed, mtp, dora, modules_to_save, unknown, shape, rank0, nan, arch.

Stdlib only.  The scale the engine applies is alpha / r (alpha / sqrt(r) with --rslora); this file does not apply it.

    python tools/make_lora_fixture.py --format peft --out /tmp/lora_peft --rank 8 --alpha 16 --seed 1
    python tools/make_lora_fixture.py --format gguf --out /tmp/lora.gguf --rank 8 --alpha 16 --seed 1 --layers 0,3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
from pathlib import Path

# Qwen4-35B-A3B (qwen4exp) projection shapes: name -> (in, out).  The GGUF base names are blk.<L>.<ggml>.weight.
N_EMBD = 2048
ATTN_IN = 16 * 256          # n_head * head_dim
QSA_PROJ = {                 # full-attention layers (layer % 4 == 3)
    "self_attn.q_proj": ("attn_q", N_EMBD, 2 * 16 * 256),
    "self_attn.k_proj": ("attn_k", N_EMBD, 2 * 256),
    "self_attn.v_proj": ("attn_v", N_EMBD, 2 * 256),
    "self_attn.o_proj": ("attn_output", ATTN_IN, N_EMBD),
}
GDN_PROJ = {                 # linear-attention layers
    "linear_attn.in_proj_qkv": ("attn_qkv", N_EMBD, 2 * 128 * 16 + 4096),
    "linear_attn.in_proj_z": ("attn_gate", N_EMBD, 4096),
    "linear_attn.in_proj_a": ("ssm_alpha", N_EMBD, 32),
    "linear_attn.in_proj_b": ("ssm_beta", N_EMBD, 32),
    "linear_attn.out_proj": ("ssm_out", 4096, N_EMBD),
}
SHARED_PROJ = {              # every layer
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp", N_EMBD, 512),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp", N_EMBD, 512),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp", 512, N_EMBD),
}
N_LAYERS = 40
QSA_INTERVAL = 4
BAD = ("router", "expert", "embed", "mtp", "dora", "modules_to_save", "unknown", "shape", "rank0", "nan", "arch")


def is_qsa(layer: int) -> bool:
    return layer % QSA_INTERVAL == QSA_INTERVAL - 1


def modules_for(layer: int) -> dict:
    """The projections one layer carries: module path -> (ggml name, in, out)."""
    mods = dict(QSA_PROJ if is_qsa(layer) else GDN_PROJ)
    mods.update(SHARED_PROJ)
    return mods


def tensors_for(layers, rank: int, seed: int, bad: str | None):
    """One entry per adapter tensor: (module, layer, ggml, is_a, torch_shape, flat values).  torch_shape is [r, in] for
    lora_A and [out, r] for lora_B (the GGUF writer reverses it to ne order).  The bad cases change one entry."""
    rng = random.Random(seed)
    out = []
    first = layers[0]
    for layer in layers:
        for module, (ggml, din, dout) in modules_for(layer).items():
            r_a, r_b = rank, rank
            width = din
            if bad in ("shape", "nan", "rank0") and layer == first and module == "mlp.shared_expert.gate_proj":
                if bad == "shape":
                    width = din + 1              # lora_A is [r, in + 1]: does not fit the model
                if bad == "rank0":
                    r_a = r_b = 0                # rank 0
            a = [rng.uniform(-0.05, 0.05) for _ in range(r_a * width)]
            b = [rng.uniform(-0.05, 0.05) for _ in range(dout * r_b)]
            if bad == "nan" and layer == first and module == "mlp.shared_expert.gate_proj":
                a[3] = float("nan")
            out.append((module, layer, ggml, True, [r_a, width], a))
            out.append((module, layer, ggml, False, [dout, r_b], b))
    return out


def extra_bad_peft(rank: int, seed: int, bad: str):
    """Extra tensors (torch names) for a PEFT bad case."""
    rng = random.Random(seed + 1)
    def pair(prefix, din, dout):
        return [
            (prefix + ".lora_A.weight", [rank, din], [rng.uniform(-0.05, 0.05) for _ in range(rank * din)]),
            (prefix + ".lora_B.weight", [dout, rank], [rng.uniform(-0.05, 0.05) for _ in range(dout * rank)]),
        ]
    base = "base_model.model.model."
    if bad == "router":
        return pair(base + "layers.0.mlp.gate", N_EMBD, 256)
    if bad == "expert":
        return pair(base + "layers.0.mlp.experts.gate_up_proj", N_EMBD, 1024)
    if bad == "embed":
        return pair(base + "embed_tokens", N_EMBD, 8)
    if bad == "mtp":
        return pair("base_model.model.mtp.layers.0.self_attn.q_proj", N_EMBD, 2 * 16 * 256)
    if bad == "unknown":
        return pair(base + "layers.0.mlp.shared_expert_gate", N_EMBD, 1)
    return []


def write_safetensors(path: Path, items) -> None:
    """items: [(name, shape, flat float list)].  F32, offsets in order, the JSON header padded to 8 bytes."""
    header = {}
    off = 0
    blobs = []
    for name, shape, vals in items:
        raw = struct.pack("<%df" % len(vals), *vals)
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * ((8 - len(text) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for raw in blobs:
            f.write(raw)


def make_peft(folder: Path, rank: int, alpha: float, seed: int, layers, rslora: bool = False, bad: str | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": rslora,
        "use_dora": bad == "dora",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
                           "out_proj", "gate_proj", "up_proj", "down_proj"],
        "modules_to_save": ["lm_head"] if bad == "modules_to_save" else None,
        "base_model_name_or_path": "synthetic-qwen4exp",
    }
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    items = []
    for module, layer, ggml, is_a, shape, vals in tensors_for(layers, rank, seed, bad):
        prefix = f"base_model.model.model.layers.{layer}.{module}"
        if bad == "arch" and layer == layers[0] and module == "linear_attn.in_proj_qkv":
            prefix = f"base_model.model.model.layers.{layer}.self_attn.q_proj"
        name = prefix + (".lora_A.weight" if is_a else ".lora_B.weight")
        items.append((name, shape, vals))
    for name, shape, vals in extra_bad_peft(rank, seed, bad) if bad in ("router", "expert", "embed", "mtp", "unknown") else []:
        items.append((name, shape, vals))
    write_safetensors(folder / "adapter_model.safetensors", items)
    return folder


def gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, rank: int, alpha: float, seed: int, layers, bad: str | None = None) -> Path:
    arch = "qwen35moe" if bad == "arch" else "qwen4exp"
    kvs = [
        gguf_str("general.type") + struct.pack("<I", 8) + gguf_str("adapter"),
        gguf_str("adapter.type") + struct.pack("<I", 8) + gguf_str("lora"),
        gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str(arch),
        gguf_str("adapter.lora.alpha") + struct.pack("<I", 6) + struct.pack("<f", alpha),
    ]
    tensors = []
    for module, layer, ggml, is_a, shape, vals in tensors_for(layers, rank, seed, bad):
        base = f"blk.{layer}.{ggml}.weight"
        # GGUF lists the dimensions the other way round: lora_a [in, r] (ne0 = in), lora_b [r, out] (ne0 = r)
        tensors.append((base + (".lora_a" if is_a else ".lora_b"), list(reversed(shape)), vals))
    if bad == "router":
        tensors.append(("blk.0.ffn_gate_inp.weight.lora_a", [N_EMBD, rank], [0.01] * (N_EMBD * rank)))
    if bad == "expert":
        tensors.append(("blk.0.ffn_down_exps.weight.lora_a", [512, rank], [0.01] * (512 * rank)))
    if bad == "embed":
        tensors.append(("token_embd.weight.lora_a", [N_EMBD, rank], [0.01] * (N_EMBD * rank)))
    if bad == "mtp":
        tensors.append(("blk.40.attn_q.weight.lora_a", [N_EMBD, rank], [0.01] * (N_EMBD * rank)))   # past the 40 trunk layers
    if bad == "unknown":
        tensors.append(("blk.0.foo.weight.lora_a", [N_EMBD, rank], [0.01] * (N_EMBD * rank)))
    # header: magic, version 3, tensor count, kv count; then kvs, tensor infos, alignment pad, data (32-byte aligned)
    infos = b""
    data = b""
    for name, shape, vals in tensors:
        raw = struct.pack("<%df" % len(vals), *vals)
        pad = (-len(data)) % 32
        data += b"\0" * pad
        infos += gguf_str(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<I", 0) + struct.pack("<Q", len(data))   # F32
        data += raw
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        f.write(data)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--format", choices=("peft", "gguf"), required=True)
    ap.add_argument("--out", required=True, help="a folder (peft) or a file (gguf)")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", default="0,3", help="comma-separated layer numbers (0..39)")
    ap.add_argument("--rslora", action="store_true", help="peft only: use_rslora true")
    ap.add_argument("--bad", choices=BAD, default=None, help="write one thing the engine must refuse")
    a = ap.parse_args(argv)
    layers = [int(x) for x in a.layers.split(",") if x.strip() != ""]
    if not layers or any(l < 0 or l >= N_LAYERS for l in layers):
        ap.error("--layers must be numbers in 0..39")
    if a.rank < 0 or not math.isfinite(a.alpha):
        ap.error("--rank must be 0 or more and --alpha finite")
    if a.format == "gguf" and a.bad in ("dora", "modules_to_save"):
        ap.error(f"--bad {a.bad} is a PEFT config field: use --format peft")
    out = Path(a.out)
    if a.format == "peft":
        make_peft(out, a.rank, a.alpha, a.seed, layers, a.rslora, a.bad)
    else:
        write_gguf(out, a.rank, a.alpha, a.seed, layers, a.bad)
    print(f"wrote {out} ({a.format}, rank {a.rank}, alpha {a.alpha}, seed {a.seed}, layers {layers}, bad {a.bad})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
