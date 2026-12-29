"""Pace a cached file into the real split follower. No network, no pre-existing output."""
import hashlib
import json
import sys
import time
from pathlib import Path


def feed(source, target, profile):
    part = target.with_suffix(target.suffix + ".part")
    duration = profile["source_s"] / profile["clock"]
    size = source.stat().st_size
    digest = hashlib.sha256()
    begin = time.monotonic()
    if target.exists():
        raise FileExistsError(target)
    with source.open("rb") as f, part.open("xb", buffering=0) as out:
        while block := f.read(256 * 1024):
            digest.update(block)
            time.sleep(max(0, begin + duration * f.tell() / size - time.monotonic()))
            if out.write(block) != len(block):
                raise OSError("short write")
    if digest.hexdigest() != profile["sha"]:
        raise ValueError("profile source differs")
    part.replace(target)


if __name__ == "__main__":
    feed(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
