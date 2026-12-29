import torch
from qtorch import *; from fastdq import dequant_t
kinds = {}
for n, t in T_.items():
    if 'exps' in n: kinds.setdefault((t.tensor_type.name, n.split('.')[2]), []).append(n)
for k, v in sorted(kinds.items()):
    for n in (v[0], v[-1]):
        t = T_[n]; print(k, n, 'max gap', float((dq(t, t.data[7]) - dequant_t(t.data[7], t.tensor_type.name, 'cpu')).abs().max()), len(v))
