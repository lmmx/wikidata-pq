"""A separate replay of #267's release payloads over real local stage dependencies."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path


def require_fine_reference(r, stock):
    """Only an unpaced calibration with the stock input and publication may set service."""
    if r.get("profile") is not None or (r["summary"]["arm"], r["summary"]["rate"]) != ("base", 0):
        raise ValueError("expected an unpaced reference")
    if (not all(r["finalised"].values()) or r["post"]["placed_changed"]
            or r["dump"]["sha256"] != stock["dump"]["sha256"]
            or r["outputs"]["entities"] != stock["outputs"]["entities"]
            or r["outputs"]["split_chunks"] != 30 or r["fine"]["entities_per_chunk"] != 2557):
        raise ValueError("different input or incomplete calibration")
    for name in ("main", "scholar"):
        parts = r["outputs"][name]["parts"]
        if (r["outputs"][name]["rows"] != stock["outputs"][name]["rows"]
                or not 0 < parts <= 30 or r["fine"]["groups"][name] != list(range(parts))):
            raise ValueError(f"incorrect {name} row count or group cadence")
    if (r["post"]["published"] != stock["post"]["published"]
            or r["post"]["published_digest"] != stock["post"]["published_digest"]
            or r["summary"]["all_files"] != stock["all_files"]):
        raise ValueError("fine publication differs from stock")


def make(receipt):
    from model import DATA, GROUP, PUB
    from release import RELEASE_DUMP_BYTES, RELEASE_DOWNLOAD_RATE

    with gzip.open(receipt) as f:
        r = json.load(f)
    if r["summary"]["arm"] != "base":
        raise ValueError("profile must use a reference case")
    profile = dict(clock=64, source_s=RELEASE_DUMP_BYTES / RELEASE_DOWNLOAD_RATE, sha=r["dump"]["sha256"],
                   group={}, published={})
    if "fine" in r:
        require_fine_reference(r, json.loads((DATA / "stock.json").read_text()))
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
