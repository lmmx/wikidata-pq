"""finish.py DIR: DIR/body.bz2 (the dump's first blocks, bit for bit, as one stream) completed
to a line boundary from DIR/prefix.bz2's next block, as a second tiny stream: DIR/slice.json.bz2.
Writes DIR/reference.json: the slice's decoded sha256, length and line count by Python's bz2."""
import bz2, hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
def decoded(path, limit=None):
    dec, n = bz2.BZ2Decompressor(), 0
    with open(path, "rb") as f:
        while (b := f.read(4 << 20)) and not dec.eof:
            out = dec.decompress(b)
            yield out
            n += len(out)
            if limit and n > limit:
                return
h, body_len, tail_line = hashlib.sha256(), 0, b""
for out in decoded(d / "body.bz2"):
    h.update(out); body_len += len(out)
    tail_line = (tail_line + out).rsplit(b"\n", 1)[-1] if b"\n" in out else tail_line + out
print("body decoded", body_len, "partial line", len(tail_line), tail_line[:40])
seen, rest = 0, b""
for out in decoded(d / "prefix.bz2", body_len + (64 << 20)):
    if seen + len(out) > body_len:
        rest += out[max(0, body_len - seen):]
    seen += len(out)
    if b"\n" in rest:
        break
tail = rest[: rest.index(b"\n") + 1] + b"]\n"
print("completion", len(tail), tail[-60:])
(d / "slice.json.bz2").write_bytes((d / "body.bz2").read_bytes() + bz2.compress(tail, 9))
h.update(tail)
total = body_len + len(tail)
# the slice as written decoded whole by Python's bz2: every block CRC and both streams' CRCs
# checked (the cut's combined CRC among them), and its bytes the reference's
# (bz2.open reads every stream; a BZ2Decompressor stops at the first's end)
check = hashlib.sha256()
with bz2.open(d / "slice.json.bz2") as f:
    while b := f.read(4 << 20):
        check.update(b)
assert check.hexdigest() == h.hexdigest(), "the slice does not decode to the reference"
ref = {"sha256": h.hexdigest(), "bytes": total, "body_bytes": body_len}
(d / "reference.json").write_text(json.dumps(ref))
print(ref)
