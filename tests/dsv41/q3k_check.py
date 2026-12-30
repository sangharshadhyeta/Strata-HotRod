"""Compares the GPU Q3_K decode of q3k_dump with llama.cpp's gguf-py dequantiser (an independent implementation).
   python q3k_check.py DIR [GGUF_PY_DIR]"""
import sys
import numpy as np
d = sys.argv[1]
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else "/home/Projects/hotrod/Strata/third_party/llama.cpp/gguf-py")
from gguf import quants, GGMLQuantizationType
blocks = np.fromfile(d + "/q3k_blocks.bin", dtype=np.uint8).reshape(-1, 110)
gpu = np.fromfile(d + "/q3k_gpu.f32", dtype=np.float32).reshape(-1, 256)
ref = quants.dequantize(blocks, GGMLQuantizationType.Q3_K).astype(np.float32).reshape(-1, 256)
same = np.array_equal(gpu.view(np.uint32), ref.view(np.uint32))
print(f"{len(blocks)} blocks: identical bits: {same}; max |diff| {np.abs(gpu - ref).max():.3g}; values differing: {(gpu != ref).sum()} of {gpu.size}")
sys.exit(0 if same else 1)
