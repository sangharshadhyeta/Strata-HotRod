import json, struct, sys, os, shutil
src, dst, pats = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
os.makedirs(dst, exist_ok=True)
shutil.copy(os.path.join(src, "adapter_config.json"), dst)
raw = open(os.path.join(src, "adapter_model.safetensors"), "rb").read()
n = struct.unpack("<Q", raw[:8])[0]; hdr = json.loads(raw[8:8+n]); data = raw[8+n:]
keep = {k: v for k, v in hdr.items() if k != "__metadata__" and any(p in k for p in pats)}
out = {}; blob = b""
for k, v in keep.items():
    a, b = v["data_offsets"]; chunk = data[a:b]
    out[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [len(blob), len(blob) + len(chunk)]}; blob += chunk
if "__metadata__" in hdr: out["__metadata__"] = hdr["__metadata__"]
h = json.dumps(out).encode(); h += b" " * ((8 - len(h) % 8) % 8)
open(os.path.join(dst, "adapter_model.safetensors"), "wb").write(struct.pack("<Q", len(h)) + h + blob)
print(dst, len(keep), "tensors")
