"""Token alignment (HeteroFold 'TA') for two byte-level BPE vocabularies read from our packs (vocab.json: piece -> id, GPT-2 byte map).
Offsets are in BYTES of the decoded text; special/control pieces (not made of byte-map characters) are zero-width.
   Vocab(dir).bytes_of(ids)   -> list of bytes per token
   ends(pieces)               -> cumulative end offsets
   align(recv_ends, send_ends)-> for each receiver token the index of the sender token that ends at the same offset, else the sender token
                                 ending at the last SHARED boundary before it (index 0 when none)."""
import bisect, json

def _byte_map():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}
_BM = _byte_map()

class Vocab:
    def __init__(self, d):
        v = json.load(open(d + "/vocab.json"))
        self.inv = {i: p for p, i in v.items()}
        tt = json.load(open(d + "/token_type.json")); self.ctl = {i for i, t in enumerate(tt) if t == 3}   # control tokens: zero width
    def piece(self, i):
        p = self.inv.get(i)
        if p is None or i in self.ctl: return b""
        try: return bytes(_BM[c] for c in p)
        except KeyError: return b""        # a special/control piece: zero width
    def bytes_of(self, ids): return [self.piece(i) for i in ids]

def ends(pieces):
    e = 0; out = []
    for p in pieces: e += len(p); out.append(e)
    return out

def align(recv_ends, send_ends):
    last = {}                                # end offset -> last sender index ending there (zero-width tokens repeat an offset)
    for i, e in enumerate(send_ends): last[e] = i
    shared = sorted(set(send_ends) & set(recv_ends))
    res = []
    for e in recv_ends:
        if e in last and e in set_cache(recv_ends): res.append(last[e]); continue
        k = bisect.bisect_left(shared, e) - 1
        res.append(last[shared[k]] if k >= 0 else 0)
    return res

_cache = {}
def set_cache(x):
    k = id(x)
    if k not in _cache: _cache.clear(); _cache[k] = set(x)
    return _cache[k]
