"""Check and collect a pathlab run. Keep individual calls, not harness extrapolations."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

from case import ARMS

TABLES = ["labels", "descriptions", "aliases", "links", "entities"]


def verify_arm(r, arm, spans):
    store, order, gate = ARMS[arm]
    observed = {}
    for name in ("main", "scholar"):
        cfg = r["config"][name]
        assert cfg["FINALISE_CROSS_RUN"] == (store != "lean")
        assert cfg["FINALISE_CROSS_RUN_BYTES"] == gate * 10**9
        assert cfg["KEEP_GROUP_FILES"] == (store == "keep")
        expected = TABLES.copy()
        last = order == "last" or (order == "asymmetric" and name == "main")
        expected.insert(5 if last else 0, "claims")
        assert set(r["post"]["published"][name]) == set(expected + ["claims_labels"])
        observed[name] = [s["of"] for s in spans if s["fn"] == "compact_table" and s["set"] == name][:6]
        assert observed[name] == expected, observed
    return observed


def collect(out, arm, rate):
    def rows(name):
        path = out / (name + ".jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    r = json.loads((out / "result.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    observed = verify_arm(r, arm, rows("spans"))
    case = out / "case.json"
    if case.exists():
        assert json.loads(case.read_text()) == dict(arm=arm, rate=rate, settings=list(ARMS[arm]))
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
    if ARMS[arm][0] in ("disk", "keep"):
        assert not any(c["bytes"] for c in down if c["kind"] == "snapshot")
    if ARMS[arm][0] == "disk":
        assert not any(c["kind"] == "group" for c in up) and len(restored) == 12
    elif arm == "lean":
        assert len(restored) == 6
        assert {c["set"] for c in up if c["kind"] == "group"} == {"scholar"}
        assert sum(c["bytes"] for c in up if c["kind"] == "group") == sum(
            c["bytes"] for c in down if c["kind"] == "snapshot")
    elif arm == "spill":
        assert len(restored) == 11
        sent = [c for c in up if c["kind"] == "group"]
        assert {(c["set"], c["table"]) for c in sent} == {("scholar", "claims")}
        assert sum(c["bytes"] for c in sent) == sum(c["bytes"] for c in down if c["kind"] == "snapshot")
    else:
        assert not restored and any(c["kind"] == "group" for c in up)
    checkpoint = hub / ".bench/groups"
    private = {}
    if restored:
        assert checkpoint.is_dir()
    if checkpoint.exists():
        def log(kind):
            return [json.loads(line) for line in (checkpoint / ".bench" / (kind + ".jsonl")).read_text().splitlines()]

        private["uploads"] = log("uploads")
        assert sum(c["bytes"] for c in private["uploads"]) == sum(c["bytes"] for c in restored)
        hashes = log("hashes")
        private["hash_bytes"] = sum(c["bytes"] for c in hashes)
        private["hash_cpu_s"] = sum(c["cpu"] for c in hashes)
        placed = [c for c in log("placed") if Path(c["path"]).is_relative_to(checkpoint)]
        if arm == "lean":
            private["reclaimed"] = rows("hub_reclaimed")
            assert sum(c["files"] for c in private["reclaimed"]) == len(placed)
            assert {c["repo"]: c["files"] for c in private["reclaimed"]} == {
                c["repo"]: c["files"] for c in restored if c["files"]}
            first_scholar = min(s["t0"] for s in rows("spans")
                                if s["set"] == "scholar" and s["fn"] == "compact_table")
            assert max(c["t"] for c in private["reclaimed"]) < first_scholar
            assert not list(checkpoint.rglob("*.parquet"))
            placed = []
        for entry in placed:
            st = Path(entry["path"]).stat()
            assert (st.st_ino, st.st_size, st.st_mtime_ns) == (entry["ino"], entry["size"], entry["mtime_ns"])
        private["checked"] = len(placed)
    summary = dict(arm=arm, rate=rate, sha=r["code"].get("commit"), t0=meta["t0"],
                   digest=r["post"]["published_digest"], all_files=h.hexdigest(),
                   up=sum(c["bytes"] for c in up), down=sum(c["bytes"] for c in down),
                   local=sum(c["bytes"] for c in restored), **r["total"])
    raw = {k: r[k] for k in ("config", "code", "post", "finalised", "dump", "outputs", "stages",
                             "finalise_runs", "standin_overhead")}
    raw.update(private=private, observed_order=observed, summary=summary, link=link, uploads=up, downloads=down, restored=restored, spans=rows("spans"))
    return raw


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("checks require normal Python mode")
    out, arm, rate, dest = sys.argv[1:]
    record = collect(Path(out), arm, int(rate))
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".part")
    with gzip.open(tmp, "wt") as f:
        json.dump(record, f, separators=(",", ":"))
    tmp.replace(dest)
    print(json.dumps(record["summary"]))
