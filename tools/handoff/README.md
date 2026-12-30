# Hand-off map tools (Qwen session -> DeepSeek hybrid slot)

Converter that turns a saved Qwen session into a DeepSeek hybrid slot at a Qwen -> DeepSeek switch.
It is run as a subprocess by the sequential hand-off mode (serve/sequential.py, on branch `wt_seq`
in the duo worktrees; it is not on `living-ds`).

## Files

- `handoff_map.py`: the conversion. `make_hybrid(...)` reads the Qwen session (strsess), the DeepSeek
  kept head (ds4slot), applies the saved per-layer maps (`map_src{2,8,14,20}.pt`), and writes the
  `.bin` + `.meta` pair. `device=None` is the original numpy arithmetic; `device="cpu"|"cuda"|"auto"`
  runs the numeric stages (unrope, QSA mean, MLP, FP4 quant) as torch ops. The CUDA power-of-two
  table (`pow2`, exact 2**k in float64) is built on the device, not with `ldexp`.
- `handoff_map_cli.py`: command-line wrapper around `make_hybrid`. Modes:
  - default: `--qwen-slot QS --ds-head HEAD --head-len N --session-ids IDS --out HYB [--device auto|cpu|cuda|none] [--tail 256]`
    writes `HYB.bin` and `HYB.meta` and prints one JSON stats line.
  - `--print-ids --qwen-slot QS --ids-out IDS.txt`: the Qwen session's own token ids (no prefix flag).
  - `--print-text --qwen-slot QS --text-out TXT.txt`: the session's own text; the donor encodes it.
- `test_handoff_device.py`: equality test. Runs the numpy path and the torch device path on one
  recorded session and compares every intermediate (F, X, Y per layer, FP4 bytes), the final `.bin`
  and `.meta` bytes, and the quant and unrope kernels on random data.
- `align.py`, `strsess.py`, `ds4slot.py`, `build_hybrid.py`: vendored readers (copied unchanged from
  the transfer pipeline, except `build_hybrid.py`, whose hard-coded `sys.path` entry now points at its own directory).
  `ds4slot.py` has no licence header; it is internal project code.

## How the sequential mode calls the CLI

`map_argv` runs `[map_python, map_cmd, --qwen-slot, ..., --device <map_device>, --tail <tail>]`
under a `systemd-run --scope` memory cap. `map_cmd` is the path of `handoff_map_cli.py` in the
serving tree (config key `map_cmd`); `map_device` defaults to `auto`. `ids_argv` and `text_argv`
use the `--print-ids` and `--print-text` modes.

## Device options

- `none` (CLI) / `device=None`: original numpy arithmetic, the reference.
- `cpu`: torch on the CPU. Byte-identical to the reference (test below).
- `cuda` / `auto`: torch on the GPU. Measured on the recorded fixture: 15 of 4,934,150 output bytes
  differ from the numpy reference (cause not isolated).

## Fixtures and environment

The test does not copy fixtures into git. Paths come from environment variables with defaults:

- `HANDOFF_REC` (default `/mnt/nvme/strata-data/transfer`): recorded `relay_slots_q/qs_938164_1.bin`,
  `relay_slots_d/head_d083.bin` and `relay_slots_d/hyb_938164_1.meta`.
- `HANDOFF_FEATS` (default `/mnt/nvme/strata-data/transfer/feats`): the four `map_src*.pt` files (~88 MB each).
- `HANDOFF_QTOK` (default `/home/Projects/serving/qwen4-rco-pack/pack_hcbf16/tokenizer`) and
  `HANDOFF_DTOK` (default `/mnt/nvme/strata-data/packs/ds1214/tokenizer`): the two tokenizers.

## Running the test

    /mnt/nvme/strata-data/venvs/torchvenv/bin/python tools/handoff/test_handoff_device.py --device cpu --out <scratch-dir>

`--out` keeps the converted `.bin`/`.meta` outside the repo (default is `tools/handoff/out/`; do not commit it).
CPU result: `all_exact: true`, exit 0 (the CPU path must be byte-identical). Run with `--device cuda` for the
GPU difference report; that mode prints the differences and does not pass or fail.
