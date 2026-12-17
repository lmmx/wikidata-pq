"""driver.py SRC SLICE OUTDIR ROUNDS [ARMS...]: split runs of each arm (WIKIDATA_BZ2_DECODER),
ABBA-ordered over the rounds, each in a fresh directory and process. Samples the process's
RssAnon and RssFile every 0.1 s (their peaks: the mmap's file pages show in RssFile). After
each run, every file the split wrote is hashed; arms' files must match byte for byte.
Appends JSON lines to OUTDIR/results.jsonl."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
src, slice_, outdir, rounds = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
arms = sys.argv[5:] or ["native", "native-mem"]
here = Path(__file__).parent
py = os.environ.get("PY", sys.executable)
release = "20261214"
outdir.mkdir(parents=True, exist_ok=True)
def status(pid):
    d = {}
    for line in open(f"/proc/{pid}/status"):
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile", "VmRSS", "VmHWM"):
            d[k] = int(v.split()[0]) // 1024
    return d
def files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p.parent.name != "dump"}
ref_files = {}
for r in range(rounds):
    order = arms if r % 2 == 0 else arms[::-1]
    for arm in order:
        work = outdir / f"work-{arm}"
        shutil.rmtree(work, ignore_errors=True)
        dd = work / "releases" / release / "dump"; dd.mkdir(parents=True)
        os.link(slice_, dd / f"wikidata-{release}-all.json.bz2")
        env = dict(os.environ, WIKIDATA_RELEASE=release, WIKIDATA_BZ2_DECODER=arm)
        log = open(outdir / f"log-{arm}-r{r}.txt", "w")
        t = time.perf_counter()
        p = subprocess.Popen([py, str(here / "split_run.py"), src, str(work)], stdout=subprocess.PIPE, stderr=log, env=env, text=True)
        peak = {"RssAnon": 0, "RssFile": 0, "VmRSS": 0}
        while p.poll() is None:
            try:
                s = status(p.pid)
                for k in peak: peak[k] = max(peak[k], s.get(k, 0))
            except OSError:
                pass
            time.sleep(0.1)
        out, _ = p.communicate()
        wall = time.perf_counter() - t
        log.write(out); log.close()
        if p.returncode:
            raise SystemExit(f"{arm} round {r} failed: see log")
        res = json.loads(out.strip().splitlines()[-1])
        made = files(work / "releases")
        digest = hashlib.sha256(json.dumps(made, sort_keys=True).encode()).hexdigest()
        ref_files.setdefault("first", made)
        same = made == ref_files["first"]
        if not same:
            diff = sorted(k for k in made.keys() | ref_files["first"].keys() if made.get(k) != ref_files["first"].get(k))
            print("PARITY FAIL", arm, r, diff[:10], file=sys.stderr)
        row = {"round": r, "arm": arm, "proc_wall": round(wall, 2), **res, "peak_rss_anon_mb": peak["RssAnon"],
               "peak_rss_file_mb": peak["RssFile"], "peak_vmrss_mb": peak["VmRSS"], "files": len(made),
               "files_sha256": digest, "parity_ok": same}
        print(json.dumps(row), flush=True)
        with open(outdir / "results.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
        shutil.rmtree(work)
