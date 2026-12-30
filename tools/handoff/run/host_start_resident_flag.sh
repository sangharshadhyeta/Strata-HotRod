#!/bin/bash
# Qwen host on 8095 in STEP mode (serve/step_mode.py from the handoff/step-mode worktree): PARK-capable Qwen build (q4_park_tree),
# --vram-elastic, STRATA_VRAM_COMPLEMENT=1, STRATA_DENSE_VMM=1 (as duo/seq_host_start.sh). Stops the plain 8095 first (start_8095_q4model.sh).
T=/root/.claude/jobs/743230e4/tmp; D=$T/duo; SS=$T/seq_step; WT=$D/wt_step
KEY=$(python3 -I -c "import json;print(json.load(open('$T/lan_server.info'))['api_key'])")
CFG_EXTRA=$(python3 -I -c "
import json
key='$KEY'
print(json.dumps({'vram_elastic': True, 'prompt_cache_path': '/mnt/nvme/strata-data/transfer/seq_real_slots/qpc', 'donor_model': 'DeepSeek-V4.1-Flash',
  'sequential': {'mode': 'step', 'model': 'DeepSeek-V4.1-Flash', 'donor_url': 'http://127.0.0.1:8102', 'donor_key': key,
    'host_url': 'http://127.0.0.1:8095', 'host_key': key, 'host_model': 'q',
    'donor_trace': '$T/seq_real/donor_trace.txt', 'record_dir': '$SS/records',
    'step': {'cap': 700, 'win': 32}}}))")
export CFG_EXTRA
export EXTRA_ARGS="--expert-cache 686 --resident-budget-gib auto --vram-elastic"
export DROP_ARG="--expert-cache"
export EXTRA_ENV="STRATA_VRAM_COMPLEMENT=1,STRATA_DENSE_VMM=1"
export Q4TREE=$D/q4_park_tree Q4_NOFLAG=1 Q4_SERVE=$WT
timeout 900 bash $T/start_8095_q4model.sh > $SS/host_start_resident.out 2>&1
cat $SS/host_start_resident.out
