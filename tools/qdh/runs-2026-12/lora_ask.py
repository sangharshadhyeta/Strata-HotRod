import json
import sys
import urllib.request

out_path, prompts_json = sys.argv[1], sys.argv[2]
cfg = json.load(open("/root/.claude/jobs/743230e4/tmp/qwen4_cfg.json"))
key = json.load(open("/root/.claude/jobs/743230e4/tmp/lan_server.info"))["api_key"]
with open(out_path, "w") as out:
    for i, p in enumerate(json.loads(prompts_json)):
        body = {"model": cfg.get("model_name", "qwen4"), "messages": [{"role": "user", "content": p}],
                "temperature": 0, "max_tokens": 700, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        j = json.load(urllib.request.urlopen(req, timeout=900))
        m = j["choices"][0]["message"]
        out.write(json.dumps({"id": i, "tokens": j.get("usage", {}).get("completion_tokens"), "content": m.get("content")},
                             ensure_ascii=False) + "\n")
