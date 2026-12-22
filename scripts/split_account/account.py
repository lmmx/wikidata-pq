"""account.py RUNS.jsonl [--control ARM]: the arms' figures and their paired ratios to the control's.
Also `account(...)`, one run's figures from split_run.py's account.json and driver.py's samples.

Stages overlap, so nothing here sums walls. Three separate accounts:

- **CPU** by role (cpu_*): adds up to the process's.
- **The main thread's wall** (main_*): one thread, so its parts are disjoint and add up to the split's
  wall. It is the split's serial section: wait for the decoder / cut lines / wait for the workers /
  number the parts / drain / the rest.
- **Overlap** over the steady window (first record to last): the cores busy, and the share of the wall
  with 0, 1, 2.. parse workers in a chunk."""
import json, math, statistics as st, sys

T = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}


def account(a, series):
    s, m, t0, t1 = a["spans"], a["marks"], a["start"], a["end"]
    wall = lambda k: sum(x[1] - x[0] for x in s.get(k, ()))
    cpu = lambda k: sum(x[2] for x in s.get(k, ()))
    roles = {str(k): v for k, v in a["roles"].items()}

    def role(tid, comm):
        if tid in roles: return roles[tid]
        if comm == "mibz2-scan": return "decode_scan"
        if comm.startswith("mibz2"): return "decode_workers"
        return "pools"  # (rayon's, Polars' and Arrow's: the writers')

    final = series[-1][1]
    by, waits = {}, {}
    for tid, (comm, run, w) in final.items():
        by[role(tid, comm)] = by.get(role(tid, comm), 0) + run
        waits[role(tid, comm)] = waits.get(role(tid, comm), 0) + w
    first, last = m["first_record"], m["last_record"]
    lines_wall = last - m["lines_start"]
    read_wait = wall("read_decoded") - cpu("read_decoded")
    out = {"wall": t1 - t0, "cpu": a["cpu"], "stime": a["stime"], "ttfr": first - t0, "decode_end": last - t0,
           "json_gb": m["json_bytes"] / 1e9, "records": m["records"], "minflt": a["minflt"],
           "decoder_threads": a["decoder_threads"], "slots": a["slots_asked"]}
    out |= {f"cpu_{k}": v for k, v in by.items()} | {f"runq_{k}": v for k, v in waits.items()}
    # the CPU of the workers' own threads by step (the pools' work for them is in cpu_pools)
    out |= {"cpu_worker_reshape": cpu("reshape"), "cpu_worker_write": cpu("write"), "wall_reshape": wall("reshape"),
            "wall_write": wall("write"), "wall_write_claims": wall("write_claims"), "wall_write_terms": wall("write_terms"),
            "wall_write_entities": wall("write_entities"), "wall_census": wall("census"), "wall_chunk": wall("chunk")}
    # the main thread, disjoint
    parts = {"main_decoder_wait": read_wait, "main_decoded_copy": cpu("read_decoded"), "main_window_full": wall("window_full"),
             "main_drain": wall("drain"), "main_number": wall("number"), "main_route": wall("route")}
    parts["main_lines"] = lines_wall - wall("read_decoded") - wall("window_full") \
        - sum(x[1] - x[0] for x in s.get("number", ()) if x[1] <= last)
    parts["main_rest"] = (t1 - t0) - sum(parts.values())
    out |= parts
    feed = s["feed"][0]
    out |= {"feed_blocked": wall("feed_write") - cpu("feed_write"), "feed_cpu": feed[2], "feed_wall": feed[1] - feed[0]}
    # overlap in the steady window
    ev = sorted([(max(x[0], first), 1) for x in s["chunk"] if x[1] > first and x[0] < last]
                + [(min(x[1], last), -1) for x in s["chunk"] if x[1] > first and x[0] < last])
    at, n, hist = first, 0, {}
    for t, d in ev:
        hist[n] = hist.get(n, 0) + t - at
        at, n = t, n + d
    hist[n] = hist.get(n, 0) + last - at
    out["workers_busy_share"] = {str(k): round(v / (last - first), 4) for k, v in sorted(hist.items())}
    ep = a["epoch"]
    tot = lambda b: sum(v[1] for v in b.values())
    win = [(t - ep, tot(b)) for t, b in series if first <= t - ep <= last]
    out["cores_steady"] = (win[-1][1] - win[0][1]) / (win[-1][0] - win[0][0]) if len(win) > 1 else None
    done = sum(x[4] * max(0, min(x[1], last) - max(x[0], first)) / (x[1] - x[0]) for x in s["chunk"])
    out["steady_mb_s"] = done / 1e6 / (last - first)  # JSON through the workers, in the steady window
    # chunks queued behind busy workers are the window's own; the workers' starvation is hist 0..n-1
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def ratio(xs, ys):
    logs = [math.log(y / x) for x, y in zip(xs, ys)]
    g, h = st.mean(logs), T[len(logs) - 1] * st.stdev(logs) / math.sqrt(len(logs)) if len(logs) > 1 else math.inf
    return math.exp(g), math.exp(g - h), math.exp(g + h)


def main():
    path = sys.argv[1]
    rows = [json.loads(x) for x in open(path)]
    arms = list(dict.fromkeys(r["arm"] for r in rows if r["round"] == 0))
    control = sys.argv[sys.argv.index("--control") + 1] if "--control" in sys.argv else arms[0]
    by = {(r["round"], r["arm"]): r for r in rows}
    rounds = sorted({r["round"] for r in rows if all((r["round"], x) in by for x in arms)})
    print(f"{path}: {len(rounds)} rounds; parity {all(r['parity'] for r in rows)}; digests {sorted({r['digest'] for r in rows})}; "
          f"{rows[0]['files']} files; decoder threads {({x: by[0, x]['decoder_threads'] for x in arms})}")
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)
            and k not in ("round", "pos", "files", "decoder_threads", "slots", "json_gb", "records")]
    head = ("wall", "cpu", "steady_mb_s", "peak_anon_mb", "ttfr", "decode_end")
    print("\nPaired ratio to", control, "[95% t interval, log scale]")
    for k in head:
        print(f"  {k:14}", *(f"{x}: {st.median(by[r, x][k] for r in rounds):.4g}"
              + ("" if x == control else " {:.3f} [{:.3f}, {:.3f}]".format(*ratio([by[r, control][k] for r in rounds], [by[r, x][k] for r in rounds])))
              for x in arms), sep="  ")
    print("\nMedians")
    print(f"  {'':22}", *(f"{x[:13]:>13}" for x in arms))
    for k in keys:
        if k in head: continue
        print(f"  {k:22}", *(f"{st.median(by[r, x].get(k) or 0 for r in rounds):>13.3f}" for x in arms))
    for x in arms:
        print(f"  workers busy, {x}: {by[rounds[-1], x]['workers_busy_share']}")


if __name__ == "__main__":
    main()
