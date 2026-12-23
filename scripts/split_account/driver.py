"""driver.py --src SRC --dump DUMP --out OUT --rounds N ARM...: instrumented split runs (split_run.py),
each a fresh process in a fresh directory, the arms' order balanced over the rounds (rotated, and
reversed every other cycle, so each arm runs in each position equally often).

ARM is NAME[,ext=DIR][,src=DIR][,VAR=VALUE...]: the wikidata_reshape build to import, the src/ to run in
place of --src, and the environment to set.
Every run's files (chunks, built tables, manifests; not the dump) are hashed and must match the first
run's byte for byte. Each thread's CPU and run-queue wait are sampled from /proc/PID/task/*/schedstat
every 0.1 s (the last sample of a thread that ends is kept), with the process's RssAnon.
--stream MBPS writes the dump as a growing .part at that rate, renamed at its end, as download-dump does.
Appends a line a run to OUT/runs.jsonl (summarised by account.py, which reads nothing else)."""
import argparse, hashlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from account import account

ap = argparse.ArgumentParser()
for a in ("--src", "--dump", "--out"):
    ap.add_argument(a, type=Path, required=True)
ap.add_argument("--release", default="20261214")
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--stream", type=float, help="MB/s")
ap.add_argument("--gap", type=float, default=2.0, help="seconds between runs (dirty pages are synced first)")
ap.add_argument("arms", nargs="+")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
arms = {}
for spec in a.arms:
    name, *kv = spec.split(",")
    env = dict(x.split("=", 1) for x in kv)
    arms[name] = (env.pop("ext", ""), env.pop("src", a.src), env)


def order(names, r):
    n = len(names)
    out = [names[(i + r) % n] for i in range(n)]
    return out if (r // n) % 2 == 0 else out[::-1]


def threads(pid, seen):
    for t in os.scandir(f"/proc/{pid}/task"):
        try:
            with open(f"{t.path}/schedstat") as f:
                run, wait, _ = map(int, f.read().split())
            if t.name not in seen or seen[t.name][0] in ("python", "python3"):
                with open(f"{t.path}/comm") as f:
                    comm = f.read().strip()
            else:
                comm = seen[t.name][0]
            seen[t.name] = (comm, run / 1e9, wait / 1e9)
        except (OSError, ValueError):
            pass  # (it ended between the two reads)


def rss(pid):
    with open(f"/proc/{pid}/status") as f:
        d = dict(line.split(":", 1) for line in f)
    return {k: int(d[k].split()[0]) / 1024 for k in ("RssAnon", "VmRSS")}


def hashes(root):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.parent.name != "dump":
            with p.open("rb") as f:
                out[str(p.relative_to(root))] = hashlib.file_digest(f, "sha256").hexdigest()
    return out


def trickle(src, part, dst, rate):
    t0, n = time.monotonic(), 0
    with src.open("rb") as f, part.open("ab") as out:
        while b := f.read(1 << 20):
            time.sleep(max(0, t0 + (n + len(b)) / rate - time.monotonic()))
            out.write(b); out.flush(); n += len(b)
    part.replace(dst)


first, bad = None, 0
log = a.out / "runs.jsonl"
for r in range(a.rounds):
    for pos, name in enumerate(order(list(arms), r)):
        ext, src, extra = arms[name]
        work = a.out / "work"
        shutil.rmtree(work, ignore_errors=True)
        d = work / "releases" / a.release / "dump"
        d.mkdir(parents=True)
        dst = d / f"wikidata-{a.release}-all.json.bz2"
        feeder = None
        if a.stream:
            part = dst.with_suffix(".bz2.part"); part.touch()
            feeder = threading.Thread(target=trickle, args=(a.dump, part, dst, a.stream * 1e6), daemon=True)
        else:
            os.link(a.dump, dst)
        os.sync(); time.sleep(a.gap)
        env = {**os.environ, "WIKIDATA_RELEASE": a.release, **extra}
        with open(a.out / f"{name}-{r}.log", "w") as lf:
            t = time.time()
            p = subprocess.Popen([sys.executable, str(Path(__file__).with_name("split_run.py")), str(Path(src).resolve()),
                                  str(work.resolve()), *([str(Path(ext).resolve())] if ext else [])],
                                 stdout=lf, stderr=subprocess.STDOUT, env=env)
            if feeder:
                feeder.start()
            seen, series, peak = {}, [], {"RssAnon": 0, "VmRSS": 0}
            while p.poll() is None:
                try:
                    threads(p.pid, seen)
                    m = rss(p.pid)
                    peak = {k: max(peak[k], m[k]) for k in peak}
                    by = {}
                    for tid, (comm, run, w) in seen.items():
                        by[tid] = (comm, round(run, 4), round(w, 4))
                    series.append((time.time(), by))
                except (OSError, KeyError):
                    pass
                time.sleep(0.1)
        if p.returncode:
            raise SystemExit(f"{name} round {r} exited {p.returncode}: {a.out / f'{name}-{r}.log'}")
        made = hashes(work / "releases")
        first = first or made
        same = made == first
        if not same:
            bad += 1
            print("PARITY", name, r, sorted(k for k in made.keys() | first.keys() if made.get(k) != first.get(k))[:8])
        row = {"round": r, "pos": pos, "arm": name, "proc_wall": time.time() - t, "parity": same, "files": len(made),
               "digest": hashlib.sha256(json.dumps(made, sort_keys=True).encode()).hexdigest()[:16],
               "peak_anon_mb": peak["RssAnon"], "peak_rss_mb": peak["VmRSS"],
               **account(json.loads((work / "account.json").read_text()), series)}
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{r} {name:14} wall {row['wall']:.2f} cpu {row['cpu']:.1f} anon {row['peak_anon_mb']:.0f} parity {same}", flush=True)
        shutil.rmtree(work)
raise SystemExit(1 if bad else 0)
