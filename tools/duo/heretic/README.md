Qwen4-35B-A3B Uncensored Heretic v3 (UD-Q4_K_XL) as the duo host, with the RCO model's n-gram table (22 Dec).

Reference copies of the files that run on this PC; the paths are this PC's.

- `host_start.sh`: the duo start script (step mode) for this model.
- `q4_variant.json`: its engine settings. The difference from the RCO model's that matters is `--resident-budget-gib auto`:
  these experts are 21.4 GB, and without it the engine page-locks all of them and the K/V's host copy cannot grow
  (a request at about 126K tokens ended with "cannot grow").

The pack is built with `tools/iq_pack.py --compat-bf16`; file 2 of 2 beside the GGUF is a link to the RCO n-gram table.
Learned files and the prompt cache have their own folders, apart from the RCO model's.

The engine is built from this branch, `hotrod-duo` (the `Q4TREE` path in `host_start.sh` is this PC's older copy), with `STRATA_RAM_RESTORE_PROMPT=1`: experts a
long read took out of RAM are read back before decode. One run at 121K tokens: decode 53 -> 64 tok/s, reading the same.
