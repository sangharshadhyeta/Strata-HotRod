#!/usr/bin/env python3
"""QDH phase 2, step 3: the expert registry (QDH_COMPONENTS.md §4.1 schema, roles host / donor).

The host is Qwen4-35B-A3B (fully loaded and doing the work). The donor is Qwen3.8-Flash-Next (QFN), whose experts are
read on demand from its pack. The registry is SQLite outside the runtime path: tensors stay in their files and the
registry records what each expert is, where it is, and how far along the EICE lifecycle it has got. No model file and
no pack file is written. Provenance (origin_kind, source_*) is metadata only and never steers placement.

Commands
  registry.py [--registry PATH] init                     register both models (read-only: GGUF headers, pack indexes)
  registry.py [--registry PATH] summary                  counts, bytes and shapes per model
  registry.py [--registry PATH] export-strp MODEL PATH   the STRP residency ranking, in the engine's profile format

Fingerprint: the engine's session_model_fingerprint (src/core/conversation_file.cpp). For each entry of the file list
the engine builds for a pack-served model: size, then the first and the last 1 MiB, hashed with SessionHasher (the
engine's xxHash64-style rounds) into a per-file digest; the list digest hashes role and digest per entry. init checks
the value against the engine-written online-tune.txt sidecar of each pack (its first line carries the fingerprint).

numpy is not needed. gguf-py is read from the engine's third_party copy. Run with
  nice -n 19 /home/Projects/hotrod/Strata/.venv/bin/python tools/qdh/registry.py init
"""
from __future__ import annotations

import argparse
import glob
import os
import struct
import sys
import time
import sqlite3

GGUF_PY = "/home/Projects/hotrod/Strata/third_party/llama.cpp/gguf-py"
DEFAULT_REGISTRY = "/mnt/nvme/strata-data/qdh/registry.sqlite"

HOST_GGUF_DIR = "/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL"
HOST_PACK = "/mnt/nvme/qwen4-pack/ud-q4_k_xl"
DONOR_GGUF_DIR = "/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL"
DONOR_PACK = "/mnt/nvme/strata-data/packs/q4kxl"

MODELS = (
    {"model_id": "qwen4-35b-a3b", "name": "Qwen4-35B-A3B UD-Q4_K_XL", "kind": "host",
     "gguf_dir": HOST_GGUF_DIR, "pack": HOST_PACK},
    {"model_id": "qwen3.8-flash-next", "name": "Qwen3.8-Flash-Next UD-Q4_K_XL", "kind": "donor",
     "gguf_dir": DONOR_GGUF_DIR, "pack": DONOR_PACK},
)

# §4.1 vocabularies. origin_kind follows the role: the host's experts are host-native, the donor's are donor-derived
# (a role key, not a per-model branch).
KINDS = ("host", "donor", "successor")
ORIGIN_KINDS = ("host-native", "donor-derived", "consolidated", "specialist", "evolved")
ORIGIN_OF_KIND = {"host": "host-native", "donor": "donor-derived"}
STATUSES = ("draft", "profiled", "aligned", "validated", "retired")
LIFECYCLE = ("draft", "profiled", "aligned", "validated")     # forward order; retired is terminal, reachable from any
EXPORT_RANK = {"validated": 0, "aligned": 1, "profiled": 2, "draft": 3}   # best status first in a residency ranking

# Engine constants (src/core/conversation_file.cpp and include/strata/core/conversation_file.hpp)
M64 = (1 << 64) - 1
HASH_P1, HASH_P2, HASH_P3 = 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9
HASH_P4, HASH_P5 = 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5
FP_MODEL_SEED = 0x5354524154414D44      # "STRATAMD": session_model_fingerprint's builder
FP_FILE_SEED = 0x46494C4553414D50       # "FILESAMP": each file's sample digest
FP_SAMPLE_BYTES = 1 << 20               # the engine reads 1 MiB from each end (buf = 1u << 20)

# STRP header: "STRP", then five little-endian uint32 (version, n_layers, n_expert, slots, n_ranked)
STRP_MAGIC, STRP_VERSION = b"STRP", 1
GB = 1e9                                # decimal gigabytes, for the summary line only

SCHEMA = """
CREATE TABLE IF NOT EXISTS models(
  model_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('host','donor','successor')),
  gguf_fingerprint TEXT NOT NULL,
  n_layers INTEGER NOT NULL CHECK(n_layers > 0),
  n_expert INTEGER NOT NULL CHECK(n_expert > 0),
  n_expert_used INTEGER NOT NULL CHECK(n_expert_used > 0 AND n_expert_used <= n_expert),
  geometry_json TEXT NOT NULL,
  added_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS experts(
  expert_pk INTEGER PRIMARY KEY,
  model_id TEXT NOT NULL REFERENCES models(model_id),
  layer INTEGER NOT NULL CHECK(layer >= 0),
  expert INTEGER NOT NULL CHECK(expert >= 0),
  origin_kind TEXT NOT NULL CHECK(origin_kind IN
    ('host-native','donor-derived','consolidated','specialist','evolved')),
  source_model_id TEXT REFERENCES models(model_id),
  source_layer INTEGER, source_expert INTEGER,
  status TEXT NOT NULL CHECK(status IN ('draft','profiled','aligned','validated','retired')),
  blob_sha256 TEXT, format TEXT,
  bytes INTEGER CHECK(bytes IS NULL OR bytes > 0),
  profile_json TEXT, validated_at TEXT,
  UNIQUE(model_id, layer, expert),
  CHECK((source_model_id IS NULL) = (source_layer IS NULL) AND (source_layer IS NULL) = (source_expert IS NULL)),
  CHECK(validated_at IS NULL OR status IN ('validated','retired')),
  CHECK(status != 'validated' OR validated_at IS NOT NULL));
CREATE TABLE IF NOT EXISTS deltas(
  delta_sha256 TEXT NOT NULL,
  expert_pk INTEGER NOT NULL REFERENCES experts(expert_pk),
  kind TEXT NOT NULL, version INTEGER NOT NULL, gate_json TEXT,
  promoted_at TEXT, rolled_back_at TEXT,
  PRIMARY KEY(delta_sha256, expert_pk));
CREATE TABLE IF NOT EXISTS standins(
  requested_expert_pk INTEGER NOT NULL REFERENCES experts(expert_pk),
  standin_expert_pk INTEGER NOT NULL REFERENCES experts(expert_pk),
  budget REAL, gain REAL, as_of TEXT,
  PRIMARY KEY(requested_expert_pk, standin_expert_pk),
  CHECK(requested_expert_pk != standin_expert_pk));
CREATE TABLE IF NOT EXISTS events(
  pk INTEGER PRIMARY KEY, ts TEXT NOT NULL,
  expert_pk INTEGER REFERENCES experts(expert_pk),
  kind TEXT NOT NULL, payload_json TEXT);
"""


# ---------------------------------------------------------------- the engine's fingerprint, ported
def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & M64


def _round1(acc: int, w: int) -> int:
    return (_rotl((acc + w * HASH_P2) & M64, 31) * HASH_P1) & M64


class SessionHasher:
    """Port of SessionHasher (conversation_file.cpp): four lanes over 32-byte blocks, a tail, then the finaliser."""

    def __init__(self, seed: int = 0):
        self.lane = [(seed + HASH_P1 + HASH_P2) & M64, (seed + HASH_P2) & M64, seed & M64, (seed - HASH_P1) & M64]
        self.pending = b""
        self.total = 0

    def update(self, data: bytes) -> None:
        self.total += len(data)
        buf = self.pending + bytes(data)
        i, lane = 0, self.lane
        while len(buf) - i >= 32:
            w0, w1, w2, w3 = struct.unpack_from("<4Q", buf, i)   # one 32-byte block: four little-endian lanes
            lane[0] = _round1(lane[0], w0)
            lane[1] = _round1(lane[1], w1)
            lane[2] = _round1(lane[2], w2)
            lane[3] = _round1(lane[3], w3)
            i += 32
        self.pending = buf[i:]

    def digest(self) -> int:
        l0, l1, l2, l3 = self.lane
        h = (_rotl(l0, 1) + _rotl(l1, 7) + _rotl(l2, 12) + _rotl(l3, 18)) & M64
        for lane in self.lane:
            h ^= _round1(0, lane)
            h = (h * HASH_P1 + HASH_P4) & M64
        h = (h + self.total) & M64
        p, i, n = self.pending, 0, len(self.pending)   # the tail: whole 8-byte words, then single bytes
        while i + 8 <= n:
            h ^= _round1(0, struct.unpack_from("<Q", p, i)[0])
            h = (_rotl(h, 27) * HASH_P1 + HASH_P4) & M64
            i += 8
        while i < n:
            h ^= (p[i] * HASH_P5) & M64
            h = (_rotl(h, 11) * HASH_P1) & M64
            i += 1
        h ^= h >> 33
        h = (h * HASH_P2) & M64
        h ^= h >> 29
        h = (h * HASH_P3) & M64
        h ^= h >> 32
        return h


class IdentityBuilder:
    """Port of SessionIdentityBuilder: each field is (tag length u64, tag, type byte, data length u64, data)."""

    def __init__(self, seed: int):
        self.h = SessionHasher(seed)

    def _field(self, tag: str, typ: bytes, data: bytes) -> None:
        tb = tag.encode("utf-8")
        self.h.update(struct.pack("<Q", len(tb)))
        self.h.update(tb)
        self.h.update(typ)
        self.h.update(struct.pack("<Q", len(data)))
        self.h.update(data)

    def str(self, tag: str, value: str) -> None:
        self._field(tag, b"s", value.encode("utf-8"))

    def u64(self, tag: str, value: int) -> None:
        self._field(tag, b"u", struct.pack("<Q", value))

    def bytes_(self, tag: str, data: bytes) -> None:
        self._field(tag, b"b", data)

    def digest(self) -> int:
        return self.h.digest()


def file_sample_digest(path: str) -> int:
    """One file's sample: its size, then the first MiB, and the last MiB when the file is longer than one MiB."""
    size = os.path.getsize(path)
    one = IdentityBuilder(FP_FILE_SEED)
    one.u64("size", size)
    with open(path, "rb") as f:
        head = min(size, FP_SAMPLE_BYTES)
        one.bytes_("head", f.read(head))
        if size > FP_SAMPLE_BYTES:
            tail = min(size - head, FP_SAMPLE_BYTES)
            f.seek(size - tail)
            one.bytes_("tail", f.read(tail))
    return one.digest()


def session_model_fingerprint(files: list) -> int:
    """files: [(role, path, optional)] in the engine's order. Port of session_model_fingerprint: a path listed under
    several roles is read once; every role enters the digest (role and that file's sample)."""
    b = IdentityBuilder(FP_MODEL_SEED)
    b.u64("files", len(files))
    seen: dict = {}
    for role, path, optional in files:
        if path not in seen:
            present = os.path.exists(path)
            if not present and not optional:
                raise FileNotFoundError("session fingerprint: %s %s is missing" % (role, path))
            seen[path] = (True, file_sample_digest(path)) if present else (False, 0)
        present, digest = seen[path]
        if not present:
            b.str("absent", role)
            continue
        b.str("role", role)
        b.u64("sample", digest)
    return b.digest()


def fingerprint_hex(value: int) -> str:
    return "%016x" % value


# ---------------------------------------------------------------- reading the models (read-only)
def gguf_module():
    if GGUF_PY not in sys.path:
        sys.path.insert(0, GGUF_PY)
    import gguf
    return gguf


def gguf_shards(gguf_dir: str) -> list:
    """The split shards of one model, in order: name-00001-of-000NN.gguf ... (the first shard names the set)."""
    names = sorted(glob.glob(os.path.join(gguf_dir, "*.gguf")))
    firsts = [n for n in names if "-00001-of-" in os.path.basename(n)]
    if len(firsts) != 1:
        raise ValueError("%s: expected one -00001-of- shard, found %d" % (gguf_dir, len(firsts)))
    count = int(os.path.basename(firsts[0]).split("-of-")[1].split(".")[0])
    shards = [os.path.join(gguf_dir, os.path.basename(firsts[0]).replace("-00001-of-", "-%05d-of-" % (i + 1)))
              for i in range(count)]
    missing = [s for s in shards if not os.path.exists(s)]
    if missing:
        raise FileNotFoundError("missing shards: %s" % missing)
    return shards


def gguf_geometry(shard0: str) -> dict:
    """The engine's geometry keys (gguf_reader.hpp read_geometry): arch must be qwen4exp; the trunk is block_count
    minus the in-file nextn (MTP) block, which is the last of block_count's layers."""
    gguf = gguf_module()
    r = gguf.GGUFReader(shard0, "r")

    def get(key, default=None):
        f = r.fields.get(key)
        if f is None:
            if default is None:
                raise KeyError("%s: missing %s" % (shard0, key))
            return default
        return f.contents()

    arch = get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError("%s: architecture is %r, the engine requires 'qwen4exp'" % (shard0, arch))
    block = int(get("qwen4exp.block_count"))
    nextn = int(get("qwen4exp.nextn_predict_layers", 0))
    if nextn < 0 or nextn >= block:
        raise ValueError("nextn_predict_layers %d not below block_count %d" % (nextn, block))
    return {
        "n_layers": block - nextn, "block_count": block, "nextn_predict_layers": nextn,
        "n_embd": int(get("qwen4exp.embedding_length")),
        "n_expert": int(get("qwen4exp.expert_count")),
        "n_expert_used": int(get("qwen4exp.expert_used_count")),
        "n_ff": int(get("qwen4exp.expert_feed_forward_length")),
        "n_head": int(get("qwen4exp.attention.head_count")),
        "n_head_kv": int(get("qwen4exp.attention.head_count_kv")),
        "head_dim": int(get("qwen4exp.attention.key_length")),
        "split_count": int(get("split.count", 1)),
    }


def ggml_name(code: int) -> str:
    gguf = gguf_module()
    try:
        return gguf.GGMLQuantizationType(code).name
    except ValueError:
        return "type%d" % code


def read_native_experts(path: str) -> tuple:
    """native_experts.txt (v3 host, v4 donor). Columns: layer gu_type d_type offset blob_bytes gate_off up_off
    down_off [shard | gate,up,down shards]. blob_bytes is ONE expert's bytes (the layer stride is n_expert x blob).
    The header carries n_expert and the total bytes. Returns (header dict, rows)."""
    header, rows = None, []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                header = line
                continue
            p = line.split()
            if not p:
                continue
            if len(p) not in (8, 9):
                raise ValueError("%s: a row has %d columns" % (path, len(p)))
            shard = None
            if len(p) == 9:
                shard = p[8].split(",")
                if len(shard) == 1:
                    shard = shard * 3
                if len(shard) != 3:
                    raise ValueError("%s: layer %s names %d shards" % (path, p[0], len(shard)))
            rows.append({"layer": int(p[0]), "gu_type": int(p[1]), "d_type": int(p[2]), "offset": int(p[3]),
                         "blob_bytes": int(p[4]), "shards": shard})
    if header is None:
        raise ValueError("%s: no header line" % path)
    toks = header.replace(",", " ").replace("(", " ").replace(")", " ").replace(";", " ").split()
    head = {"n_expert": int(toks[toks.index("n_expert") + 1]), "total": int(toks[toks.index("total") + 1])}
    return head, rows


def pack_pool_bytes(index_path: str) -> int:
    """The dense pool size from index.txt's '# align 64 pool <bytes> tensors <n>' comment line."""
    with open(index_path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            toks = line.split()
            if "pool" in toks:
                return int(toks[toks.index("pool") + 1])
    raise ValueError("%s: no '# ... pool <bytes>' line" % index_path)


def engine_file_list(spec: dict, shards: list, rows: list) -> tuple:
    """The file list the engine hashes for this model (generate.cpp model_input_files, in its order), for a
    pack-served run with the default GGUF roles. Returns (files, experts_source)."""
    pack = spec["pack"]
    files = [("native shard %d" % i, p, False) for i, p in enumerate(shards)]
    files.append(("pack native_experts.txt", os.path.join(pack, "native_experts.txt"), True))
    if os.path.exists(os.path.join(pack, "experts.bin")):
        # the pack's own experts.bin is the expert source (ExpertSource::record_inputs, from_gguf false)
        files.append(("pack experts.bin", os.path.join(pack, "experts.bin"), False))
        source = "pack experts.bin"
    else:
        # experts read from the GGUF tensors, each (layer, role) from the shard its native_experts row names
        gdir = os.path.dirname(shards[0])
        roles = ("gate", "up", "down")
        for row in rows:
            names = row["shards"] or [os.path.basename(shards[0])] * 3
            for r in range(3):
                files.append(("expert blk.%d.ffn_%s" % (row["layer"], roles[r]), os.path.join(gdir, names[r]), False))
        source = "gguf per-role tensors"
    files.append(("pack index.txt", os.path.join(pack, "index.txt"), False))
    files.append(("pack dense.bin", os.path.join(pack, "dense.bin"), False))
    for n in ("embd.bin", "extra.bin", "manifest.json"):
        files.append(("pack " + n, os.path.join(pack, n), True))
    return files, source


def read_online_tune(pack: str):
    """The engine's own fingerprint sidecar: 'online-tune 2 fingerprint <hex> layers <n> experts <m>'."""
    path = os.path.join(pack, "online-tune.txt")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        toks = f.readline().split()
    return {"fingerprint": toks[toks.index("fingerprint") + 1], "layers": int(toks[toks.index("layers") + 1]),
            "experts": int(toks[toks.index("experts") + 1])}


def describe(spec: dict) -> dict:
    shards = gguf_shards(spec["gguf_dir"])
    geo = gguf_geometry(shards[0])
    if geo["split_count"] != len(shards):
        raise ValueError("%s: split.count %d but %d shards" % (spec["model_id"], geo["split_count"], len(shards)))
    head, rows = read_native_experts(os.path.join(spec["pack"], "native_experts.txt"))
    if head["n_expert"] != geo["n_expert"]:
        raise ValueError("%s: pack has %d experts, GGUF %d" % (spec["model_id"], head["n_expert"], geo["n_expert"]))
    if len(rows) != geo["n_layers"] or [r["layer"] for r in rows] != list(range(geo["n_layers"])):
        raise ValueError("%s: pack rows %d, trunk layers %d" % (spec["model_id"], len(rows), geo["n_layers"]))
    total = sum(r["blob_bytes"] for r in rows) * geo["n_expert"]
    if total != head["total"]:
        raise ValueError("%s: expert bytes %d, pack header says %d" % (spec["model_id"], total, head["total"]))
    src_json = os.path.join(spec["pack"], "experts.bin.src.json")
    if os.path.exists(src_json):
        import json
        with open(src_json) as f:
            src_names = [s["name"] for s in json.load(f)["shards"]]
        if src_names != [os.path.basename(s) for s in shards]:
            raise ValueError("%s: experts.bin.src.json names %s, GGUF shards %s" % (
                spec["model_id"], src_names, [os.path.basename(s) for s in shards]))
    files, source = engine_file_list(spec, shards, rows)
    fp = session_model_fingerprint(files)
    tune = read_online_tune(spec["pack"])
    tune_check = None
    if tune is not None:
        tune_check = {"sidecar_fingerprint": tune["fingerprint"],
                      "match": tune["fingerprint"] == fingerprint_hex(fp) and
                               tune["layers"] == geo["n_layers"] and tune["experts"] == geo["n_expert"]}
    geometry = dict(geo, gguf_dir=spec["gguf_dir"], shards=[os.path.basename(s) for s in shards], pack=spec["pack"],
                    expert_source=source, fingerprint_files=len(files),
                    pack_pool_bytes=pack_pool_bytes(os.path.join(spec["pack"], "index.txt")),
                    expert_bytes_per_expert=sorted({r["blob_bytes"] for r in rows}),
                    engine_fingerprint_check=tune_check, computed_fingerprint=fingerprint_hex(fp),
                    fingerprint_rule="engine session_model_fingerprint")
    # The identity the engine itself wrote for this pack (online-tune.txt) is the one its learned files are keyed by
    # (standin-tune-<fp>.txt, predictor-<fp>.bin, mask-learn-<fp>.bin): when the sidecar is there and its shape agrees,
    # it is the registry's fingerprint.  The value computed here depends on the serving run's file list (embedding and
    # drafter roles), which is not on disk; it is kept beside it as computed_fingerprint.
    if tune is not None and tune["layers"] == geo["n_layers"] and tune["experts"] == geo["n_expert"]:
        fp = int(tune["fingerprint"], 16)
        geometry["fingerprint_rule"] = "the engine's own sidecar (online-tune.txt)"
    experts = []
    for r in rows:
        fmt = "gate_up=%s down=%s" % (ggml_name(r["gu_type"]), ggml_name(r["d_type"]))
        for e in range(geo["n_expert"]):
            experts.append((r["layer"], e, r["blob_bytes"], fmt))
    return {"spec": spec, "geo": geo, "geometry": geometry, "fingerprint": fp, "experts": experts}


# ---------------------------------------------------------------- the registry
def connect(path: str) -> sqlite3.Connection:
    if path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def register_model(conn, spec, desc) -> None:
    import json
    geo = desc["geo"]
    conn.execute(
        """INSERT INTO models(model_id, name, kind, gguf_fingerprint, n_layers, n_expert, n_expert_used,
                              geometry_json, added_at) VALUES(?,?,?,?,?,?,?,?,?)
           ON CONFLICT(model_id) DO UPDATE SET name=excluded.name, kind=excluded.kind,
             gguf_fingerprint=excluded.gguf_fingerprint, n_layers=excluded.n_layers, n_expert=excluded.n_expert,
             n_expert_used=excluded.n_expert_used, geometry_json=excluded.geometry_json""",
        (spec["model_id"], spec["name"], spec["kind"], fingerprint_hex(desc["fingerprint"]), geo["n_layers"],
         geo["n_expert"], geo["n_expert_used"], json.dumps(desc["geometry"], sort_keys=True), now()))
    origin = ORIGIN_OF_KIND[spec["kind"]]
    for layer, expert, nbytes, fmt in desc["experts"]:
        # ON CONFLICT keeps status: a re-run of init never moves an expert back through the lifecycle
        conn.execute(
            """INSERT INTO experts(model_id, layer, expert, origin_kind, status, bytes, format)
               VALUES(?,?,?,?,'draft',?,?)
               ON CONFLICT(model_id, layer, expert) DO UPDATE SET bytes=excluded.bytes, format=excluded.format,
                 origin_kind=excluded.origin_kind""",
            (spec["model_id"], layer, expert, origin, nbytes, fmt))
    conn.commit()


def expert_pk(conn, model_id: str, layer: int, expert: int) -> int:
    row = conn.execute("SELECT expert_pk FROM experts WHERE model_id=? AND layer=? AND expert=?",
                       (model_id, layer, expert)).fetchone()
    if row is None:
        raise KeyError("no expert (%s, %d, %d)" % (model_id, layer, expert))
    return row[0]


def advance(conn, pk: int, to: str) -> None:
    """Lifecycle: one forward step at a time (draft -> profiled -> aligned -> validated); retired from any state, and
    terminal. Validation stamps validated_at (the schema requires it)."""
    if to not in STATUSES:
        raise ValueError("unknown status %r" % to)
    cur = conn.execute("SELECT status FROM experts WHERE expert_pk=?", (pk,)).fetchone()
    if cur is None:
        raise KeyError("no expert pk %d" % pk)
    cur = cur[0]
    if cur == "retired":
        raise ValueError("expert %d is retired; retirement is terminal" % pk)
    if to == "retired":
        pass
    elif LIFECYCLE.index(to) != LIFECYCLE.index(cur) + 1:
        raise ValueError("expert %d: %s -> %s skips a step" % (pk, cur, to))
    stamp = now() if to == "validated" else None
    if to == "validated":
        conn.execute("UPDATE experts SET status=?, validated_at=? WHERE expert_pk=?", (to, stamp, pk))
    else:
        conn.execute("UPDATE experts SET status=? WHERE expert_pk=?", (to, pk))
    conn.commit()


def ranked_pairs(conn, model_id: str) -> list:
    """Non-retired experts, best status first (validated > aligned > profiled > draft), then (layer, expert)."""
    rows = conn.execute("SELECT layer, expert, status FROM experts WHERE model_id=? AND status!='retired'",
                        (model_id,)).fetchall()
    rows.sort(key=lambda r: (EXPORT_RANK[r[2]], r[0], r[1]))
    return [(r[0], r[1]) for r in rows]


def strp_bytes(n_layers: int, n_expert: int, ranked: list) -> bytes:
    """Byte layout of the engine's write_expert_profile (expert_cache.cpp): 'STRP', then uint32 version, n_layers,
    n_expert, slots, n_ranked (slots = n_ranked here), then n_ranked (uint16 layer, uint16 expert) pairs, then the
    n_layers x n_expert int32 table of each pair's rank (-1: not ranked). Little-endian."""
    if not (0 < n_layers <= 65535 and 0 < n_expert <= 65535):
        raise ValueError("the model's layout does not fit the format")
    table = [-1] * (n_layers * n_expert)
    for rank, (lay, ex) in enumerate(ranked):
        if not (0 <= lay < n_layers and 0 <= ex < n_expert):
            raise ValueError("a ranked pair (%d, %d) is out of range" % (lay, ex))
        table[lay * n_expert + ex] = rank
    n = len(ranked)
    out = bytearray(STRP_MAGIC)
    out += struct.pack("<5I", STRP_VERSION, n_layers, n_expert, n, n)
    for lay, ex in ranked:
        out += struct.pack("<HH", lay, ex)
    out += struct.pack("<%di" % len(table), *table)
    return bytes(out)


def export_strp(conn, model_id: str, path: str) -> int:
    row = conn.execute("SELECT n_layers, n_expert FROM models WHERE model_id=?", (model_id,)).fetchone()
    if row is None:
        raise KeyError("no model %r" % model_id)
    ranked = ranked_pairs(conn, model_id)
    data = strp_bytes(row[0], row[1], ranked)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return len(ranked)


def summary(conn) -> str:
    out = []
    for model_id, name, kind, nl, ne, nu, fp in conn.execute(
            "SELECT model_id, name, kind, n_layers, n_expert, n_expert_used, gguf_fingerprint FROM models "
            "ORDER BY kind, model_id"):
        cnt, nbytes = conn.execute("SELECT COUNT(*), COALESCE(SUM(bytes),0) FROM experts WHERE model_id=?",
                                   (model_id,)).fetchone()
        by_status = dict(conn.execute("SELECT status, COUNT(*) FROM experts WHERE model_id=? GROUP BY status",
                                      (model_id,)).fetchall())
        fmts = [r[0] for r in conn.execute("SELECT DISTINCT format FROM experts WHERE model_id=?", (model_id,))]
        out.append("%s (%s): %s" % (model_id, kind, name))
        out.append("  shape: %d layers x %d experts, top-%d, fingerprint %s" % (nl, ne, nu, fp))
        sizes = _per_expert(conn, model_id)
        out.append("  experts: %d rows = %d x %d; bytes %d (%.2f GB); bytes per expert %d-%d"
                   % (cnt, nl, ne, nbytes, nbytes / GB, min(sizes), max(sizes)))
        out.append("  status: %s" % ", ".join("%s=%d" % (s, by_status.get(s, 0)) for s in STATUSES if s in by_status))
        out.append("  formats: %s" % "; ".join(fmts))
    for table in ("deltas", "standins", "events"):
        out.append("%s rows: %d" % (table, conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]))
    return "\n".join(out)


def _per_expert(conn, model_id: str) -> list:
    return [r[0] for r in conn.execute("SELECT DISTINCT bytes FROM experts WHERE model_id=?", (model_id,))]


def cmd_init(conn) -> None:
    for spec in MODELS:
        desc = describe(spec)
        register_model(conn, spec, desc)
        g = desc["geometry"]
        chk = g["engine_fingerprint_check"]
        print("%s: %d layers x %d experts, %d shards, %d fingerprint files (%s), engine sidecar %s" % (
            spec["model_id"], g["n_layers"], g["n_expert"], len(g["shards"]), g["fingerprint_files"],
            g["expert_source"], "match" if chk and chk["match"] else ("MISMATCH" if chk else "none")))


def cmd_summary(conn) -> None:
    print(summary(conn))


def cmd_export(conn, model_id: str, path: str) -> None:
    n = export_strp(conn, model_id, path)
    print("wrote %s: %d ranked pairs, %d bytes" % (path, n, os.path.getsize(path)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("summary")
    ex = sub.add_parser("export-strp")
    ex.add_argument("model")
    ex.add_argument("path")
    args = ap.parse_args(argv)
    conn = connect(args.registry)
    try:
        if args.cmd == "init":
            cmd_init(conn)
        elif args.cmd == "summary":
            cmd_summary(conn)
        else:
            cmd_export(conn, args.model, args.path)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
