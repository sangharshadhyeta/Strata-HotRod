#!/bin/bash
# Qwen host on 8095 in STEP mode (serve/step_mode.py from the handoff/step-mode worktree): PLAIN Qwen (default 8095 build and flags), experts read from the NVMe copy; the evict flow needs no park.
# --vram-elastic, STRATA_VRAM_COMPLEMENT=1, STRATA_DENSE_VMM=1 (as duo/seq_host_start.sh). Stops the plain 8095 first (start_8095_q4model.sh).
T=/root/.claude/jobs/743230e4/tmp; D=$T/duo; SS=$T/seq_step; WT=$D/wt_duo
KEY=$(python3 -I -c "import json;print(json.load(open('$T/lan_server.info'))['api_key'])")
CFG_EXTRA=$(python3 -I -c "
import json
key='$KEY'
x = ({'prompt_cache_path': '/home/Projects/serving/qwen4-heretic-pack/prompt-cache', 'donor_model': 'DeepSeek-V4.1-Flash',
  'sequential': {'mode': 'step', 'model': 'DeepSeek-V4.1-Flash', 'donor_url': 'http://127.0.0.1:8102', 'donor_key': key,
    'host_url': 'http://127.0.0.1:8095', 'host_key': key, 'host_model': 'q',
    'record_dir': '$SS/records',
    'all_requests': True, 'step': {'cap': 700, 'win': 32}, 'donor_settings': {'max_context': 32768},
    'donor_launch': {'command': ['bash', '$SS/donor_launch_solo.sh'], 'env': {'CFG': '$T/ds1214_serve_cfg.json'}, 'info': '$T/seq_real/donor_server.info', 'port': 8102,
      'health_url': 'http://127.0.0.1:8102/health', 'health_model': 'deepseek-v4.1-flash', 'ready_timeout_s': 900, 'stop_wait_s': 60, 'log': '$T/seq_real/donor_launch.log'},
    'donor_profiles': {'solo': {'args': [], 'env': {'STRATA_ROUTE_WMAX': '0.2', 'STRATA_DS4_SLOT_MIN': '1'}},
                       'beside': {'args': ['--reserve-mib', '700', '--vram-experts', '0.5'], 'env': {'DS4_RING': '0', 'DS4_LEND': '0', 'DS4_DENSE_RING': '5', 'STRATA_ROUTE_WMAX': '0.2'}}},
    'profile': 'solo'}})
try:   # what was saved on the About page (step, sampling, donor start settings) stays over a restart
    old = json.load(open('$T/lan_cfg.json')).get('sequential') or {}
except (OSError, ValueError):
    old = {}
for k in ('step', 'donor_sampling', 'donor_settings'):
    if old.get(k):
        x['sequential'][k] = {**x['sequential'].get(k, {}), **old[k]}
print(json.dumps(x))")
export CFG_EXTRA



export Q4_NOFLAG=1 Q4_SERVE=$WT Q4_GGUF=/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf Q4_PACK=/home/Projects/serving/qwen4-heretic-pack/pack Q4_NAME=qwen4-35b-a3b-heretic-v3-q4kxl RT_PROFILE_DIR=/home/Projects/serving/qwen4-heretic-pack/learned Q4_VARIANT=$T/q4_variant_heretic.json Q4TREE=/home/Projects/hotrod/experiments/tierret
timeout 900 bash $T/start_8095_q4model.sh > $SS/host_start_evict.out 2>&1
cat $SS/host_start_evict.out
