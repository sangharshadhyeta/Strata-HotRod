"""Run with the official IQ3_S header on a sparse-file capable filesystem."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from gguf_reader import GGUFFile


def test_decode(exe, source):
    model = GGUFFile(source)
    tensors = {t.name: t for t in model.tensors}
    assert tensors["output.weight"].type_name == "Q4_K"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "fixture.gguf"
        with path.open("wb") as f, source.open("rb") as src:
            f.write(src.read(model.data_start))
            f.truncate(source.stat().st_size)

            def put(key, data, offset=0):
                f.seek(model.data_start + tensors[key].offset + offset)
                f.write(data)

            # Identity residual, no mixer or FFN update. Map BOS -> 42 -> EOS.
            for name in tensors:
                if name.endswith("_mix.weight"):
                    put(name, struct.pack("<9f", 1,0,0,0,1,0,0,0,1))
            put("hc_head_read.weight", struct.pack("<3f", 1,0,0))
            put("output_norm.weight", struct.pack("<3072f", *([1.] * 3072)))
            for token, target, channel in [(1, 42, 0), (42, 2, 1)]:
                put("token_embd.weight", struct.pack("<H", 0x3f80), (token*3072+channel)*2)
                block = bytearray(144)
                struct.pack_into("<e", block, 0, 1.)
                block[4] = block[16+channel] = 1
                put("output.weight", block, target*12*144)
        cmd = [exe, "nemo", str(path)]
        profile = Path(folder) / "nano.bin"
        out = subprocess.check_output(cmd + ["--tokens", "1", "--predict", "3", "--pool-workers", "4",
                                             "--kv", "int8", "--expert-profile-save", str(profile)], text=True)
        data = profile.read_bytes()
        assert struct.unpack_from("<4s5I", data) == (b"STRP", 1, 40, 512, 280, 280)
        assert sum(struct.unpack_from("<20480I", data, 24+280*4)) == 560
        rows = [s.split() for s in out.splitlines() if s.startswith("token ")]
        assert [r[1] for r in rows] == ["42", "2"], rows
        for row in rows:
            assert math.isclose(float(row[3].split("=")[1]), (1/3072+1e-5)**-0.5, rel_tol=1e-5)
        with path.open("r+b") as f:
            f.truncate(model.data_start+128)
        assert subprocess.run(cmd+["--check"]).returncode == 2
        print("PASS: native greedy decode, EOS, RMS/logit, truncated file rejection")


if __name__ == "__main__":
    test_decode(sys.argv[1], Path(sys.argv[2]))
