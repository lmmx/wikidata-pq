"""analyse.py RESULTS.jsonl...: per metric, each arm's median, and native-mem/native as paired
per-round ratios: geometric mean with a 95% t-interval (log scale)."""
import json, math, statistics as st, sys
T = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    by = {}
    for r in rows: by.setdefault(r["round"], {})[r["arm"]] = r
    print(f"\n{path}  rounds={len(by)}  parity_ok={all(r['parity_ok'] for r in rows)}  "
          f"files={sorted({r['files'] for r in rows})}  digests={len({r['files_sha256'] for r in rows})}")
    print(f"{'metric':22}{'native':>10}{'native-mem':>12}{'ratio':>8}  95% interval")
    for m in ("ttfr", "decode_end", "split_wall", "proc_wall", "cpu", "peak_vmrss_mb", "peak_rss_anon_mb", "peak_rss_file_mb"):
        a = [by[k]["native"][m] for k in sorted(by)]; b = [by[k]["native-mem"][m] for k in sorted(by)]
        logs = [math.log(y / x) for x, y in zip(a, b) if x > 0 and y > 0]
        g = math.exp(st.mean(logs)); h = T[len(logs) - 1] * st.stdev(logs) / math.sqrt(len(logs))
        print(f"{m:22}{st.median(a):>10.3f}{st.median(b):>12.3f}{g:>8.3f}  [{math.exp(st.mean(logs)-h):.3f}, {math.exp(st.mean(logs)+h):.3f}]")
