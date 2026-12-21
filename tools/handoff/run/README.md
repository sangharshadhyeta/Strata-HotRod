# Run scripts for the sequential donor hand-off (Qwen host on 8095, DeepSeek donor on 8102)

These are the scripts used on the RTX 3060 / 31 GB box on 20-21 Dec 2026. They hold absolute paths
(`/root/.claude/jobs/743230e4/tmp/...`) and the 8095 lock; read and adapt before using them elsewhere.

| File | What it does |
|---|---|
| `host_start_step.sh` | Qwen host on 8095 in step mode (config `sequential.mode = step`, `donor_model`, `--expert-cache 686 --vram-elastic`, `STRATA_VRAM_COMPLEMENT=1`, `STRATA_DENSE_VMM=1`), server code from the page worktree. |
| `host_start_resident_flag.sh` | The same with `--resident-budget-gib auto` (the only start where the `RAM` give-back works). Measured: Qwen 67-70 tok/s fresh (vs 73-78 without), 4.7-8.2 tok/s for about 5 minutes after `RAM release` (the tier re-reads from the drive). Not the default. |
| `donor_start.sh` | DeepSeek donor on 8102 through `donor_launch.py`: `STRATA_ROUTE_WMAX=0.2` (the sweep's only variant with 5/5 clean answers; without it the donor loops), `MEM_CAP_MIB=14000`, kv-grow on, `DS4_RING=0`. |
| `donor_start_computed_cap.sh` | The same with the memory cap computed from MemAvailable less 8% of MemTotal. With Qwen's RAM given back the donor sizes a 16 GB store and is killed by this cap (its sizing ignores its 7 GB of shared memory). |
| `donor_launch.py` | Starts the donor server with the base config, merges the host config's `sequential.donor_env` (the About page's Donor engine rows) into its environment. |
| `legs_d103.py` | One step request (panel prompt d103) through 8095; writes the streamed parts, the step record and `/metrics` samples. |
| `ram_giveback_experiment.sh` | The single clean experiment: host with the flag, Qwen warm speed, `RAM` give-back, donor on the freed RAM, release, Qwen after, restore. |
| `deploy_host_donor_d103.sh` | Waits for the host, starts the donor, waits for a go file, runs `legs_d103.py`. |

Results and the open problems: `docs/HANDOFF.md`.
