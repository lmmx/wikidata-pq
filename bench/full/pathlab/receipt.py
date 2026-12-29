"""Check and collect a pathlab run. Keep individual calls, not harness extrapolations."""
import gzip
import hashlib
import json
import sys
from collections import Counter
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


def branch_digest(hub):
    files = sorted(p for p in hub.glob("*/build-20261221/**/*") if p.is_file())
    assert files and not any(p.name.startswith("chunks-") for p in files)
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.relative_to(hub)}\0".encode())
        with f.open("rb") as data:
            h.update(hashlib.file_digest(data, "sha256").digest())
    return h.hexdigest()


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
    assert r["ok"] and all(r["finalised"].values()) and r["post"]["placed_changed"] == 0
    assert all(len(t) == 7 for t in r["post"]["published"].values())
    all_files = branch_digest(hub)
    profile_path = out / "profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else None
    if profile:
        assert profile["sha"] == r["dump"]["sha256"]
        source = next(s for s in r["stages"] if s["stage"] == "download")
        assert {c["repo"]: c["pending"] for c in rows("hub_gauge")} == {
            repo: v["release"] for repo, v in profile["published"].items()}
        if arm != "lean":
            assert rows("hub_gate")
        assert source["wall_s"] >= profile["source_s"] / profile["clock"] - .01
    link = rows("hub_link")
    assert link
    up, down = rows("hub_uploads"), rows("hub_downloads")
    for direction, calls in [("up", up), ("down", down)]:
        clock = 0
        events = sorted((e for e in link if e["direction"] == direction), key=lambda e: e["start"])
        assert sum(e["bytes"] for e in events) == sum(c["bytes"] for c in calls)
        for e in events:
            payload = e["bytes"]
            if profile and e["kind"] != "file":
                field = "published" if e["kind"] == "commit" else "group"
                weight = profile[field][e["repo"]]
                payload *= weight["release"] / weight["sample"] / profile["clock"]
            service = round(payload * 1000 / (rate if direction == "up" else 75)) if rate else 0
            assert e["start"] >= max(e["arrived"], clock) and e["ack"] >= e["end"]
            assert abs(e["end"] - e["start"] - service) <= 1
            clock = e["end"]
    feed_path = out / "feed.json"
    if feed_path.exists():
        feed = json.loads(feed_path.read_text())
        assert not profile and feed == dict(sha=r["dump"]["sha256"], clock=1, source_s=r["dump"]["bytes"] / 14.5e6)
        source = next(stage for stage in r["stages"] if stage["stage"] == "download")
        assert source["wall_s"] >= feed["source_s"] - .01
        assert sum(e["files"] for e in link) == sum(c["files"] for c in up + down)
        assert sum(e["files"] for e in link) == r["post"]["placed_files"] == r["post"]["placed_copies"]
        for direction in ("up", "down"):
            previous_ack = 0
            for e in sorted((e for e in link if e["direction"] == direction), key=lambda e: e["start"]):
                assert e["received"] == e["bytes"] and len(bytes.fromhex(e["stream_sha256"])) == 32
                assert e["start"] >= previous_ack
                previous_ack = e["ack"]
    else:
        assert not any("received" in e for e in link)
    restored = rows("hub_restored")
    if profile:
        for field, kind in (("published", "commit"), ("group", "group")):
            for repo, weight in profile[field].items():
                expected = weight["sample"]
                if kind == "group":
                    local = (ARMS[arm][0] == "disk"
                             or (arm == "lean" and not repo.startswith("permutans/wikidata-scholar-"))
                             or (arm == "spill" and repo != "permutans/wikidata-scholar-claims"))
                    assert sum(e["bytes"] for e in restored if e["repo"] == repo) == (expected if local else 0)
                    if local:
                        expected = 0
                    returned = sum(e["bytes"] for e in down if e["repo"] == repo and e["kind"] == "snapshot")
                    assert returned == (0 if arm == "keep" else expected)
                assert sum(e["bytes"] for e in up if e["repo"] == repo and e["kind"] == kind) == expected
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
    retire = arm in ("retire", "retire-first")
    marker = hub / ".bench/checkpoint-mode.json"
    if retire or marker.exists():
        private["mode"] = json.loads(marker.read_text())
        assert private["mode"] == dict(store=ARMS[arm][0], retire=retire)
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
        all_placed = log("placed")
        placed = [c for c in all_placed if Path(c["path"]).is_relative_to(checkpoint)]
        if arm == "lean" or retire:
            private["reclaimed"] = rows("hub_reclaimed")
            assert sum(c["files"] for c in private["reclaimed"]) == len(placed)
            assert {c["repo"]: c["files"] for c in private["reclaimed"]} == {
                c["repo"]: c["files"] for c in restored if c["files"]}
            if retire:
                assert all(c["how"] == "link" for c in all_placed)
                private["linked"] = len(all_placed)
                def inodes(entries):
                    return Counter((c["ino"], c["size"], c["mtime_ns"]) for c in entries)

                copies = [c for c in all_placed if not Path(c["path"]).is_relative_to(checkpoint)]
                assert len(all_placed) == 2 * len(placed)
                assert inodes(placed) == inodes(copies)
                private["matched_inodes"] = len(copies)
                assert {c["repo"]: c["bytes"] for c in private["reclaimed"]} == {
                    c["repo"]: c["bytes"] for c in restored if c["files"]}
                spans = rows("spans")
                for e in private["reclaimed"]:
                    assert e["stage"] == "sourced"
                    name = "scholar" if e["scholar"] else "main"
                    assert any(s["fn"] == "sort_table" and s["set"] == name and s["of"] == e["table"]
                               and s["ok"] and s["t0"] <= e["t"] <= s["t1"] for s in spans)
            else:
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
                   digest=r["post"]["published_digest"], all_files=all_files,
                   up=sum(c["bytes"] for c in up), down=sum(c["bytes"] for c in down),
                   local=sum(c["bytes"] for c in restored), **r["total"])
    if marker.exists():
        # Outside the clock. Measure final occupancy separately from
        # the periodic peak samples. The stand-in is on this same disk.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from monitor import du
        summary["end_work_tree_bytes"] = du(hub.parent)
    raw = {k: r[k] for k in ("config", "code", "post", "finalised", "dump", "outputs", "stages",
                             "finalise_runs", "standin_overhead")}
    if feed_path.exists():
        raw["pipe"] = feed
    if r["config"]["main"]["GROUP_SOURCE_GB"] == 1 / 1024**3:
        assert r["outputs"]["split_chunks"] == 30
        assert "chunks of 2,557 entities" in (out / "run.log").read_text()
        groups = {}
        for name, suffix in [("main", ""), ("scholar", "-scholar")]:
            assert r["config"][name]["GROUP_SOURCE_GB"] == 1 / 1024**3
            ledger = hub.parent / "releases" / ("20261221" + suffix) / "state/groups.jsonl"
            entries = [json.loads(line) for line in ledger.read_text().splitlines()]
            groups[name] = [e["first"] for e in entries if e["stage"] == "done"]
            assert all(e["first"] == e["last"] for e in entries)
            assert groups[name] == list(range(r["outputs"][name]["parts"]))
        raw["fine"] = dict(entities_per_chunk=2557, groups=groups)
    if settings := rows("hub_planner"):
        assert {r["scholar"] for r in settings} == {True, False}
        assert all(t["claims"]["files"] > 1 for t in r["post"]["published"].values())
        bucketed = [s for s in (out / "run.log").read_text().splitlines()
                    if "[sort] claims/" in s and "sorting through buckets" in s]
        assert len(bucketed) == 2
        raw.update(planner=settings, bucketed=bucketed)
    raw.update(profile=profile, gauge=rows("hub_gauge"), gate=rows("hub_gate"), private=private,
               observed_order=observed, summary=summary, link=link, uploads=up, downloads=down,
               restored=restored, spans=rows("spans"))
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
