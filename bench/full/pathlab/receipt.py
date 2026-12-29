"""Check and collect a pathlab run. Keep individual calls, not harness extrapolations."""
import gzip
import hashlib
import json
import sys
from pathlib import Path


def collect(out, arm, rate):
    def rows(name):
        path = out / (name + ".jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    r = json.loads((out / "result.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    hub = Path(meta["work"]) / "fakehub"
    files = sorted(p for p in hub.glob("*/build-20261221/**/*") if p.is_file())
    assert r["ok"] and all(r["finalised"].values()) and r["post"]["placed_changed"] == 0
    assert all(len(t) == 7 for t in r["post"]["published"].values())
    assert files and not any(p.name.startswith("chunks-") for p in files)
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.relative_to(hub)}\0".encode())
        with f.open("rb") as data:
            h.update(hashlib.file_digest(data, "sha256").digest())
    link = rows("hub_link")
    assert link
    up, down = rows("hub_uploads"), rows("hub_downloads")
    for direction, calls in [("up", up), ("down", down)]:
        clock = 0
        events = sorted((e for e in link if e["direction"] == direction), key=lambda e: e["start"])
        assert sum(e["bytes"] for e in events) == sum(c["bytes"] for c in calls)
        for e in events:
            service = round(e["bytes"] * 1000 / (rate if direction == "up" else 75)) if rate else 0
            assert e["start"] >= max(e["arrived"], clock) and e["ack"] >= e["end"]
            assert e["end"] - e["start"] == service
            clock = e["end"]
    restored = rows("hub_restored")
    if arm in ("local", "both", "last"):
        assert not any(c["kind"] == "group" for c in up) and len(restored) == 12
    else:
        assert not restored and any(c["kind"] == "group" for c in up)
    summary = dict(arm=arm, rate=rate, sha=r["code"].get("commit"), t0=meta["t0"],
                   digest=r["post"]["published_digest"], all_files=h.hexdigest(),
                   up=sum(c["bytes"] for c in up), down=sum(c["bytes"] for c in down),
                   local=sum(c["bytes"] for c in restored), **r["total"])
    raw = {k: r[k] for k in ("config", "code", "post", "finalised", "dump", "outputs", "stages",
                             "finalise_runs", "standin_overhead")}
    raw.update(summary=summary, link=link, uploads=up, downloads=down, restored=restored, spans=rows("spans"))
    return raw


if __name__ == "__main__":
    out, arm, rate, dest = sys.argv[1:]
    record = collect(Path(out), arm, int(rate))
    with gzip.open(dest, "xt") as f:
        json.dump(record, f, separators=(",", ":"))
    print(json.dumps(record["summary"]))
