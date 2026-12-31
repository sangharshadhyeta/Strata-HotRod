"""Unpack Q8_0 / Q4_K / Q5_K / Q6_K rows with torch on any device (the layouts of gguf-py's quants.py)."""
import numpy as np, torch

def _f16(b):
    return (b[:, :2].contiguous().view(torch.float16).float())

def dequant_t(data, type_name, device):
    """data: the file's uint8/int8 array [..., row_bytes]; returns float32 [..., n]."""
    lead = data.shape[:-1]
    size, qk = {'Q8_0': (34, 32), 'Q4_K': (144, 256), 'Q5_K': (176, 256), 'Q6_K': (210, 256)}[type_name]
    b = torch.from_numpy(np.array(data, copy=True).view(np.uint8)).to(device).reshape(-1, size)
    d = _f16(b[:, :2])
    if type_name == 'Q8_0':
        return (b[:, 2:].contiguous().view(torch.int8).float() * d).reshape(*lead, -1)
    if type_name == 'Q6_K':   # ql[128], qh[64], int8 scales[16], f16 d
        ql = b[:, 0:128].reshape(-1, 2, 1, 64); qh = b[:, 128:192].reshape(-1, 2, 1, 32)
        low = torch.cat([ql & 0x0F, ql >> 4], 2).reshape(-1, 8, 32)
        high = ((qh >> torch.arange(0, 8, 2, device=device, dtype=torch.uint8).reshape(1, 1, 4, 1)) & 3).reshape(-1, 8, 32)
        v = (low | (high << 4)).reshape(-1, 16, 16).float() - 32.0
        sc = b[:, 192:208].contiguous().view(torch.int8).float()
        return (v * (sc * _f16(b[:, 208:210]))[:, :, None]).reshape(*lead, -1)
    dmin = _f16(b[:, 2:4])
    s = b[:, 4:16]; a, m, md = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc = torch.cat([a & 0x3F, (md & 0x0F) | ((a >> 2) & 0x30)], 1).float()
    mn = torch.cat([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], 1).float()
    d = (d * sc)[:, :, None]; dm = (dmin * mn)[:, :, None]
    if type_name == 'Q4_K':
        q = b[:, 16:144].reshape(-1, 4, 32)
        v = torch.stack([q & 0x0F, q >> 4], 2).reshape(-1, 8, 32)
    else:
        qh = b[:, 16:48].reshape(-1, 1, 1, 32); ql = b[:, 48:176].reshape(-1, 4, 1, 32)
        low = torch.cat([ql & 0x0F, ql >> 4], 2).reshape(-1, 8, 32)
        high = ((qh >> torch.arange(8, device=device, dtype=torch.uint8).reshape(1, 1, 8, 1)) & 1).reshape(-1, 8, 32)
        v = low | (high << 4)
    return (d * v.float() - dm).reshape(*lead, -1)
