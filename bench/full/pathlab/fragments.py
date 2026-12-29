"""Ideal within-release reuse at the archived Xet chunk boundaries, from local files only."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

OCT = Path(__file__).resolve().parents[3] / "docs/journal/2026-10-26-xet-dedup"
sys.path.insert(0, str(OCT))
from xet import chunk_ends


def chunks(path):
    data = path.read_bytes()
    start = 0
    for end in chunk_ends(data):
        yield end - start, hashlib.sha256(memoryview(data)[start:end]).digest()
        start = end
    if start != len(data):
        raise ValueError(f"incomplete chunking of {path}")


def case(out):
    result = json.loads((out / "result.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    if not result["ok"] or not all(result["finalised"].values()) or result["post"]["placed_changed"]:
        raise ValueError("incomplete case")
    return Path(meta["work"]) / "fakehub", result


def scan(root, known, expected):
    """Allow any chunk in any repo, without a shard, range or cache penalty."""
    seen = set()
    by_repo = defaultdict(Counter)
    for path in sorted(root.glob("*/build-20261221/**/*.parquet")):
        row = by_repo[path.relative_to(root).parts[0]]
        row["files"] += 1
        for part in chunks(path):
            size = part[0]
            row["chunks"] += 1
            row["bytes"] += size
            row["matched_bytes"] += size * (part in known)
            row["repeated_bytes"] += size * (part in seen)
            seen.add(part)
    total = Counter()
    for row in by_repo.values():
        total.update(row)
    if not expected or total["bytes"] != expected:
        raise ValueError(f"expected {expected} bytes, observed {total['bytes']}")
    return seen, dict(total=total, repos=by_repo)


def publication(out, known):
    root, result = case(out)
    sizes = result["post"]["published"]
    expected = sum(t["bytes"] for tables in sizes.values() for t in tables.values())
    seen, stats = scan(root, known, expected)
    stats["digest"] = result["post"]["published_digest"]
    return seen, stats


def measure(out, other):
    hub, result = case(out)
    if result["dump"]["sha256"] != case(other)[1]["dump"]["sha256"]:
        raise ValueError("different sources")
    n = sum(json.loads(line)["bytes"] for line in (out / "hub_restored.jsonl").read_text().splitlines())
    groups, original = scan(hub / ".bench/groups", set(), n)
    published, targets = publication(out, groups)
    _, changed = publication(other, published)
    return dict(input=result["dump"]["sha256"], chunker_sha256=hashlib.sha256((OCT / "xetchunk.c").read_bytes()).hexdigest(),
                groups=original, published_from_groups=targets, multipart_from_published=changed)


if __name__ == "__main__":
    print(json.dumps(measure(*map(Path, sys.argv[1:])), indent=2))
