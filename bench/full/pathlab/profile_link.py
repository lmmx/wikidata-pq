"""A separate replay of #267's release payloads over real local stage dependencies."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path


def make(receipt):
    from model import GROUP, PUB
    from release import RELEASE_DUMP_BYTES, RELEASE_DOWNLOAD_RATE

    with gzip.open(receipt) as f:
        r = json.load(f)
    if r["summary"]["arm"] != "base":
        raise ValueError("profile must use a reference case")
    profile = dict(clock=64, source_s=RELEASE_DUMP_BYTES / RELEASE_DOWNLOAD_RATE, sha=r["dump"]["sha256"],
                   group={}, published={})
    if "fine" in r:
        profile["fine"] = r["fine"]
    # Allocate an entire release table across the actual calls for that table.
    for field, kind, model in [("group", "group", GROUP), ("published", "commit", PUB)]:
        sizes = Counter()
        for e in r["uploads"]:
            if e["kind"] == kind:
                sizes[e["repo"]] += e["bytes"]
        for (s, t), payload in model.items():
            repo = "permutans/wikidata-" + ("scholar-" if s == "scholar" else "") + t
            profile[field][repo] = dict(sample=sizes[repo], release=round(payload))
            assert sizes[repo] > 0
    return profile


def delay_ns(profile, kind, repo, size, rate):
    if not rate:
        return 0
    if not profile or kind == "file":
        return round(size * 1000 / rate)
    key = {"group": "group", "snapshot": "group", "commit": "published"}[kind]
    info = profile[key][repo]
    return round(size * info["release"] * 1000 / (info["sample"] * rate * profile["clock"]))


if __name__ == "__main__":
    print(json.dumps(make(Path(sys.argv[1])), indent=2, sort_keys=True))
