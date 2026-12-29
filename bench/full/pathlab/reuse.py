"""Offline inventory. Could the final Parquet be assembled from the uploaded groups?"""
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def parts(path):
    # Include dictionaries, compressed pages and page headers. Never count
    # Parquet metadata as reusable under this scheme. Confirm actual bytes.
    m = pq.read_metadata(path)
    with path.open("rb") as f:
        for i in range(m.num_row_groups):
            rg = m.row_group(i)
            for j in range(rg.num_columns):
                col = rg.column(j)
                start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                size = col.total_compressed_size
                if size:
                    assert start >= 4 and start + size <= path.stat().st_size
                    f.seek(start)
                    data = f.read(size)
                    assert len(data) == size
                    yield size, hashlib.sha256(data).digest()


def inventory(out):
    meta = json.loads((out / "meta.json").read_text())
    root = Path(meta["work"]) / "fakehub"
    branch = f"*/build-{meta['release']}/**/*.parquet"
    groups = root / ".bench/groups"
    assert meta["ok"] and groups.exists()
    files, chunks = set(), set()
    results = defaultdict(Counter)
    t, c = time.monotonic(), time.process_time()
    for phase, tree in [("group", groups), ("published", root)]:
        for path in sorted(tree.glob(branch)):
            row = results[path.relative_to(tree).parts[0].split("__", 1)[1]]
            row[phase + "_files"] += 1
            size = path.stat().st_size
            row[phase + "_bytes"] += size
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").digest()
            if phase == "group":
                files.add(digest)
                chunks.update(parts(path))
            else:
                row["file_match_bytes"] += size * (digest in files)
                row["chunk_match_bytes"] += sum(n for n, key in parts(path) if (n, key) in chunks)
    total = Counter()
    for row in results.values():
        total.update(row)
    assert total["group_bytes"] == sum(json.loads(line)["bytes"] for line in
                                       (out / "hub_restored.jsonl").read_text().splitlines())
    assert total["published_bytes"] == sum(t["bytes"] for s in meta["post"]["published"].values()
                                           for t in s.values())
    return dict(published_digest=meta["post"]["published_digest"], per_repo=results, total=total,
                elapsed_s=time.monotonic() - t, cpu_s=time.process_time() - c)


if __name__ == "__main__":
    print(json.dumps(inventory(Path(sys.argv[1])), indent=2))
