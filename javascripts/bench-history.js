// The wikidata-pq benchmark history dashboard (docs/guide/bench-history.md):
// a focused pipeline-performance dashboard built on a hierarchical selector
// (group -> timing-boundary scope -> All or individual metric) over shared,
// physically compatible axes, from docs/assets/bench-history.json
// (scripts/bench_history.py), in plain SVG.
// Runs on any page with #bench-hero / #bench-history, on load and on each of
// Material's instant navigations (document$).
(() => {
  "use strict";
  const SVG = "http://www.w3.org/2000/svg";
  const REPO = "https://github.com/lmmx/wikidata-pq";
  const STORE = "bench-history-3";
  const LEGACY_STORE = "bench-history-2";
  const SINCE_PR = 133;
  const SHIFT_LEFT_PRS = new Set([134, 140, 148]);

  const MODES = [
    ["cpu", "One runner CPU"],
    ["absolute", "All runners (mixed)"],
    ["paired", "Paired change"],
    ["cumulative", "Cumulative change"],
  ];
  const BENCH_MODES = [
    ["cpu", "One runner CPU"],
    ["absolute", "All runners (mixed)"],
  ];

  // Short labels for legend chips, buttons, and KPI tiles; full labels remain in
  // titles, aria-labels, tooltips, and tables.
  // Distinct labels for the cross-metric Relative overview (%) where multiple groups
  // contribute totals and peaks on one dimensionless axis.
  const RELATIVE_LABELS = {
    measured_wall: "End-to-end wall",
    measured_cpu: "End-to-end CPU",
    worker_peak_mb: "Pipeline worker RSS",
    finalise_peak_rss_mb: "Finalise peak RSS",
    disk_peak_mb: "Scratch disk peak",
  };

  const SHORT_LABELS = {
    measured_wall: "End-to-end",
    split_wall_total: "Split + route",
    wall: "Pipeline",
    finalise_wall: "Finalise",
    measured_wall_refs: "+ claims refs",
    refs_wall: "Claims refs",
    total_wall: "Pipeline + finalise",
    finalise_x3_wall: "Finalise (3× rows)",
    finalise_link_0_wall: "No link (0 MB/s)",
    finalise_link_7_wall: "7 MB/s link",
    finalise_link_60_wall: "60 MB/s link",
    overlap_link_7_wall: "Overlap (7 MB/s)",
    measured_cpu: "End-to-end",
    split_cpu_total: "Split + route",
    cpu_total: "Pipeline",
    finalise_cpu: "Finalise",
    measured_cpu_refs: "+ claims refs",
    refs_cpu: "Claims refs",
    gz_split_cpu_total: "Split (gz dump)",
    process_cpu: "Process chunks",
    partition_cpu: "Partition",
    close_cpu: "Group merges",
    pipeline_claims_cpu: "Claims stages",
    compact_cpu: "Compact",
    sort_cpu: "Sort",
    eta: "Total ETA",
    split_eta: "Split",
    pipeline_eta: "Pipeline",
    finalise_eta: "Finalise",
    eta_refs: "Total + refs",
    gz_split_eta: "Split (gz dump)",
    release_wall_link_7_modelled: "7 MB/s link",
    release_wall_link_30_modelled: "30 MB/s link",
    release_wall_link_60_modelled: "60 MB/s link",
    release_wall_link_120_modelled: "120 MB/s link",
    release_wall_modelled: "Uploads only",
    finalise_peak_rss_mb: "Finalise",
    split_peak_rss_mb: "Split",
    peak_sum_rss_mb: "Pipeline",
    refs_peak_rss_mb: "Claims refs",
    worker_peak_mb: "Pipeline (1 worker)",
    refs_worker_peak_mb: "Claims refs (1 worker)",
    finalise_peak_rss_mb_x3: "Finalise (3×, all procs)",
    release_finalise_rss_mb: "Finalise (all procs)",
    release_bucket_worker_rss_mb: "Bucket sort (1 worker)",
    disk_peak_mb: "Scratch disk peak (MB)",
    device_written_mb: "Device bytes written (MB)",
    finalise_files: "Finalise group files (n)",
    bench_duration_total_s: "Total job",
    bench_duration_setup_s: "Setup",
    bench_duration_timed_s: "Timed core + parity",
    bench_duration_supplementary_s: "Supplementary checks",
  };

  // Which whole-pipeline total accompanies each stage figure (shift-left guardrail)
  const COMPANION_TOTAL = {
    split_wall_total: "measured_wall",
    wall: "measured_wall",
    finalise_wall: "measured_wall",
    refs_wall: "measured_wall_refs",
    total_wall: "measured_wall",
    split_cpu_total: "measured_cpu",
    cpu_total: "measured_cpu",
    finalise_cpu: "measured_cpu",
    refs_cpu: "measured_cpu_refs",
    process_cpu: "measured_cpu",
    partition_cpu: "measured_cpu",
    close_cpu: "measured_cpu",
    pipeline_claims_cpu: "measured_cpu",
    compact_cpu: "measured_cpu",
    sort_cpu: "measured_cpu",
    split_eta: "eta",
    pipeline_eta: "eta",
    finalise_eta: "eta",
  };

  const SUMMARY = [
    "measured_wall", "measured_cpu",
    "split_cpu_total", "cpu_total", "finalise_cpu",
    "peak_sum_rss_mb", "worker_peak_mb", "finalise_peak_rss_mb",
    "disk_peak_mb",
    "eta", "split_eta", "pipeline_eta", "finalise_eta",
  ];

  // Top-level metric groups, derived from the underlying measurement contracts.
  // Every `all` option contains only metrics sharing the same unit, kind, and
  // timing boundary.
  const DASHBOARD = [
    {
      id: "wall",
      label: "Measured wall",
      title: "Measured wall time",
      badge: "Measured",
      badgeClass: "bh-badge-measured",
      desc: "Direct wall-clock time on the quick-tier sample (33,220 entities). Nothing modelled.",
      scopes: [
        {
          id: "core",
          label: "Core 1× run",
          note: "Core 1× sample run: end-to-end is the sum of split + route, pipeline, and finalise (first run).",
          allOptions: [
            { id: "all", label: "All (total + stages)", keys: ["measured_wall", "split_wall_total", "wall", "finalise_wall"] },
          ],
          keys: ["measured_wall", "split_wall_total", "wall", "finalise_wall", "measured_wall_refs", "refs_wall", "total_wall"],
        },
        {
          id: "x3",
          label: "Scaling (3× rows)",
          note: "Finalise run on three times the sample's rows. Kept separate from the 1× core run because the input size differs.",
          allOptions: [],
          keys: ["finalise_x3_wall"],
        },
        {
          id: "link",
          label: "Emulated link (Hub)",
          note: "Finalise's three runs through the stand-in Hub over emulated bandwidths (0, 7, and 60 MB/s). Overlap (7 MB/s) runs the split and both pipelines and stays outside the finalise overlay.",
          allOptions: [
            { id: "all", label: "All (finalise 0/7/60 MB/s)", keys: ["finalise_link_0_wall", "finalise_link_7_wall", "finalise_link_60_wall"] },
          ],
          keys: ["finalise_link_0_wall", "finalise_link_7_wall", "finalise_link_60_wall", "overlap_link_7_wall"],
        },
      ],
    },
    {
      id: "cpu",
      label: "Measured CPU",
      title: "Measured CPU time",
      badge: "Measured",
      badgeClass: "bh-badge-measured",
      desc: "Direct CPU-seconds summed across processes on the quick-tier sample. Read stage rises beside End-to-end to avoid misreading shift-left moves.",
      scopes: [
        {
          id: "core",
          label: "Core stages (1×)",
          note: "End-to-end CPU equals split + route, pipeline, and finalise. Split (gz dump) reads a different input format and stays outside the bz2 overlay.",
          allOptions: [
            { id: "all", label: "All (total + stages)", keys: ["measured_cpu", "split_cpu_total", "cpu_total", "finalise_cpu"] },
          ],
          keys: ["measured_cpu", "split_cpu_total", "cpu_total", "finalise_cpu", "measured_cpu_refs", "refs_cpu", "gz_split_cpu_total"],
        },
        {
          id: "substages",
          label: "Sub-stages (1×)",
          note: "Pipeline and finalise sub-stages on separate overlays. Note #140 shifted partitioning from each chunk to group merges (partition down, group merges up).",
          allOptions: [
            { id: "all_pipeline", label: "All (pipeline)", keys: ["process_cpu", "partition_cpu", "close_cpu", "pipeline_claims_cpu"] },
            { id: "all_finalise", label: "All (finalise)", keys: ["finalise_cpu", "compact_cpu", "sort_cpu"] },
          ],
          keys: ["process_cpu", "partition_cpu", "close_cpu", "pipeline_claims_cpu", "compact_cpu", "sort_cpu"],
        },
        {
          id: "phases_per_byte",
          label: "Finalise phases (3× − 1×)",
          note: "Per-byte CPU time from bench/phases.py (finalise on 3× rows minus 1×). Distinct boundary from 1× phases.",
          dynamicPrefix: "phase:per_byte:",
          allOptions: [
            { id: "all", label: "All (per-byte)", dynamicPrefix: "phase:per_byte:" },
          ],
          keys: [],
        },
        {
          id: "phases_1x",
          label: "Split & pipeline phases (1×)",
          note: "Per-function own CPU time on the 1× sample (bench/phases.py). Pipeline functions moved into the split or were retired across b12–b15 via shift-left.",
          dynamicPrefixes: ["phase:split:", "phase:pipeline:"],
          allOptions: [
            { id: "all_split", label: "All (split)", dynamicPrefix: "phase:split:" },
            { id: "all_pipeline", label: "All (pipeline, historical)", dynamicPrefix: "phase:pipeline:" },
          ],
          keys: [],
        },
      ],
    },
    {
      id: "eta",
      label: "Release ETA (modelled)",
      title: "Estimated release duration (ETA)",
      badge: "Modelled",
      badgeClass: "bh-badge-modelled",
      desc: "Sample rates extrapolated to release 20260928 (121.8M entities). Modelled projections — never mixed with measured sample durations.",
      scopes: [
        {
          id: "serial",
          label: "Serial stages (compute)",
          note: "Extrapolated serial compute ETA (no download or Hub uploads). Total ETA equals split + pipeline + finalise. Drill into one series to toggle dashed earlier-model recomputations.",
          allOptions: [
            { id: "all", label: "All (total + stages)", keys: ["eta", "split_eta", "pipeline_eta", "finalise_eta"] },
          ],
          keys: ["eta", "split_eta", "pipeline_eta", "finalise_eta", "eta_refs", "gz_split_eta"],
        },
        {
          id: "overlap",
          label: "Overlapped + transfers",
          note: "Modelled wall time with download, overlapped split/pipelines, and Hub transfers (bench 17.2.0+). Uploads-only (17.1.0+) excludes finalise transfers and stays outside the 4-link overlay.",
          allOptions: [
            { id: "all", label: "All (link 7–120 MB/s)", keys: ["release_wall_link_7_modelled", "release_wall_link_30_modelled", "release_wall_link_60_modelled", "release_wall_link_120_modelled"] },
          ],
          keys: ["release_wall_link_7_modelled", "release_wall_link_30_modelled", "release_wall_link_60_modelled", "release_wall_link_120_modelled", "release_wall_modelled"],
        },
      ],
    },
    {
      id: "memory",
      label: "Peak memory",
      title: "Peak memory (RSS)",
      badge: "Measured / Modelled",
      badgeClass: "bh-badge-measured",
      desc: "Peak resident set size (MB). Measured sample peaks and modelled release-scale peaks are strictly separated by scope.",
      scopes: [
        {
          id: "stages",
          label: "Measured: stages (1×)",
          badge: "Measured",
          badgeClass: "bh-badge-measured",
          note: "Per-stage process-tree peak RSS on the 1× sample. These are separate stage peaks, not summed simultaneously.",
          allOptions: [
            { id: "all", label: "All (stage peaks)", keys: ["finalise_peak_rss_mb", "split_peak_rss_mb", "peak_sum_rss_mb", "refs_peak_rss_mb"] },
          ],
          keys: ["finalise_peak_rss_mb", "split_peak_rss_mb", "peak_sum_rss_mb", "refs_peak_rss_mb"],
        },
        {
          id: "workers",
          label: "Measured: 1 worker & 3×",
          badge: "Measured",
          badgeClass: "bh-badge-measured",
          note: "Single-worker peaks share one overlay. Finalise on 3× rows (all processes) stays separate from single-worker memory.",
          allOptions: [
            { id: "all", label: "All (single workers)", keys: ["worker_peak_mb", "refs_worker_peak_mb"] },
          ],
          keys: ["worker_peak_mb", "refs_worker_peak_mb", "finalise_peak_rss_mb_x3"],
        },
        {
          id: "release",
          label: "Modelled: release scale",
          badge: "Modelled",
          badgeClass: "bh-badge-modelled",
          note: "Projected release-scale peak RSS from bench 9.0.0+: total finalise tree vs a single bucket-sort worker. Modelled, not measured on a full release.",
          allOptions: [
            { id: "all", label: "All (release modelled)", keys: ["release_finalise_rss_mb", "release_bucket_worker_rss_mb"] },
          ],
          keys: ["release_finalise_rss_mb", "release_bucket_worker_rss_mb"],
        },
      ],
    },
    {
      id: "disk",
      label: "Disk & files",
      title: "Disk usage & file counts",
      badge: "Measured",
      badgeClass: "bh-badge-measured",
      desc: "Unlike units and semantics (transient disk peak MB, cumulative device bytes written MB, and output group file count) — kept strictly separate with no combined All overlay.",
      scopes: [
        {
          id: "disk",
          label: "Disk & files",
          note: "Each metric carries its own semantics and unit, so they are viewed individually rather than overlaid.",
          allOptions: [],
          keys: ["disk_peak_mb", "device_written_mb", "finalise_files"],
        },
      ],
    },
    {
      id: "relative",
      label: "Relative overview (%)",
      title: "Normalised relative overview (%)",
      badge: "Normalised %",
      badgeClass: "bh-badge-norm",
      desc: "Explicitly normalised cumulative paired change (%) from master's ledger merges since the chosen baseline commit (never backfill). Each preset is all measured or all modelled; the two never share an axis.",
      scopes: [
        {
          id: "pipeline",
          label: "Measured: whole pipeline",
          badge: "Measured, normalised %",
          badgeClass: "bh-badge-measured",
          note: "Measured on the sample, nothing modelled: the release ETA has a preset of its own. Hover or focus a legend chip to see its 95% quadrature band; click it to hide or show the series.",
          keys: ["measured_wall", "measured_cpu", "worker_peak_mb", "finalise_peak_rss_mb", "disk_peak_mb"],
        },
        {
          id: "shift_cpu",
          label: "Measured: CPU stages",
          badge: "Measured, normalised %",
          badgeClass: "bh-badge-measured",
          note: "Measured CPU total (bold) alongside its three additive stages. #134 and #148 moved work into the split (split up, pipeline down, total down).",
          keys: ["measured_cpu", "split_cpu_total", "cpu_total", "finalise_cpu"],
        },
        {
          id: "shift_eta",
          label: "Modelled: release ETA",
          badge: "Modelled, normalised %",
          badgeClass: "bh-badge-modelled",
          note: "Modelled serial release ETA total (bold) alongside its three stages, all dashed: projections from the sample, not measured release times.",
          keys: ["eta", "split_eta", "pipeline_eta", "finalise_eta"],
        },
      ],
    },
    {
      id: "bench",
      label: "Bench duration",
      title: "Benchmark harness duration",
      badge: "Harness runtime",
      badgeClass: "bh-badge-harness",
      desc: "How long master's full-tier CI benchmark job took (bench 17.15.0+): setup, timed measurements, and supplementary checks. Not a pipeline metric; no paired or cumulative view.",
      scopes: [
        {
          id: "bench",
          label: "Job wall time",
          note: "Mean wall time per round job on master. PRs run the shorter PR tier (~6 min target) and are not recorded here.",
          allOptions: [
            { id: "all", label: "All (total + parts)", keys: ["bench_duration_total_s", "bench_duration_setup_s", "bench_duration_timed_s", "bench_duration_supplementary_s"] },
          ],
          keys: ["bench_duration_total_s", "bench_duration_setup_s", "bench_duration_timed_s", "bench_duration_supplementary_s"],
        },
      ],
    },
  ];

  // Colour slots for series overlays (total gets s1; components get s2..s6)
  const COMPONENT_SLOTS = ["--bh-s2", "--bh-s3", "--bh-s4", "--bh-s5", "--bh-s6"];
  const SHAPES = { 1: "circle", 2: "square", 3: "diamond", 4: "triangle", 5: "cross" };
  const TIME_STEPS = [15, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 10800, 21600, 43200, 86400];

  let SLOTS = {};
  let OLDEST = 0;
  let data = null;
  let figMap = new Map();
  let heroRoot = null;
  let listRoot = null;

  const state = {
    group: "wall",
    scope: "core",
    series: "all",
    mode: "cpu",
    pipelineMode: "cpu",
    cpu: null,
    from: 11,
    since: null,
    sinceSha: null,
    backfill: false,
    showEarlier: true,
    relHidden: [],
  };

  // Interactive transient focus state (not persisted)
  const focus = { pinned: null, hover: null, commit: null };

  // DOM helpers
  const el = (tag, attrs = {}, parent = null, ns = null) => {
    const e = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "text") e.textContent = v;
      else e.setAttribute(k, v === true ? "" : v);
    }
    if (parent) parent.appendChild(e);
    return e;
  };
  const svg = (tag, attrs, parent) => el(tag, attrs, parent, SVG);

  // Value formatting
  const duration = (s) => {
    const a = Math.abs(s);
    if (a < 60) return `${s.toFixed(a < 10 ? 2 : 1)}s`;
    const t = Math.round(a);
    const h = Math.floor(t / 3600);
    const m = Math.floor((t % 3600) / 60);
    const sec = t % 60;
    const out = h ? `${h}h${String(m).padStart(2, "0")}m` : `${m}m${String(sec).padStart(2, "0")}s`;
    return s < 0 ? `−${out}` : out;
  };
  const size = (mb) => (Math.abs(mb) >= 1000 ? `${(mb / 1000).toFixed(Math.abs(mb) >= 10000 ? 1 : 2)} GB` : `${Math.round(mb)} MB`);
  const count = (v) => Math.round(v).toLocaleString("en");
  const fmt = (unit, v) =>
    unit === "%" ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}%`
      : unit === "MB" ? size(v)
        : unit === "n" ? count(v)
          : duration(v);
  const fmtE = (unit, e) =>
    unit === "%" ? `${e.toFixed(1)}%`
      : unit === "MB" ? size(e)
        : unit === "n" ? count(e)
          : e < 60 ? `${e.toFixed(e < 1 ? 2 : 1)}s` : duration(e);
  const tickFmt = (unit, v) => {
    if (unit === "%") return `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v)}%`;
    if (unit === "MB") return v >= 1000 ? `${+(v / 1000).toFixed(2)} GB` : `${Math.round(v)} MB`;
    if (unit === "n") return count(v);
    if (v === 0) return "0s";
    if (Math.abs(v) >= 3600 && Math.abs(v) % 3600 === 0) return `${v / 3600}h`;
    if (Math.abs(v) >= 3600 && Math.abs(v) % 60 === 0) return `${v < 0 ? "−" : ""}${Math.floor(Math.abs(v) / 3600)}h${String((Math.abs(v) % 3600) / 60).padStart(2, "0")}m`;
    if (Math.abs(v) >= 60 && Math.abs(v) % 60 === 0) return `${v / 60}m`;
    if (Math.abs(v) >= 60) return duration(v);
    return `${v}s`;
  };
  const niceTicks = (unit, lo, hi, n = 4) => {
    if (!(hi > lo)) hi = lo + (Math.abs(lo) * 0.1 || 1);
    const raw = (hi - lo) / n;
    let step;
    if (unit === "s" && raw >= 20) step = TIME_STEPS.find((t) => t >= raw) || TIME_STEPS[TIME_STEPS.length - 1];
    else {
      const mag = 10 ** Math.floor(Math.log10(raw));
      step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => s >= raw);
    }
    const out = [];
    for (let v = Math.floor(lo / step + 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
    if (out.length < 2) out.push(+(out[0] + step).toPrecision(12));
    return out;
  };

  const commitLabel = (c) => (c.pr ? `#${c.pr}` : c.sha.slice(0, 7));
  const major = (v) => +String(v).split(".")[0];
  const runUrl = (r) => (/^\d+$/.test(String(r)) ? `${REPO}/actions/runs/${r}` : String(r));
  const runsOf = (c) => [...new Set(data.records.filter((r) => r.run && (r.after === c || r.before === c)).map((r) => runUrl(r.run)))];
  const shortLabel = (f) => SHORT_LABELS[f.key] || f.label.replace(/^CPU,\s*(the split|the pipeline|finalise, per byte):\s*/, "");
  const displayLabel = (f, isRelative = false) => (isRelative && RELATIVE_LABELS[f.key]) || shortLabel(f);
  const isModelled = (f) => f && f.kind === "modelled";
  const isTotal = (f) => f && f.role === "total";
  const styleOfMajor = (mj) => {
    const slot = SLOTS[mj];
    return slot ? { color: `var(--bh-s${slot})`, shape: SHAPES[slot] } : { color: "var(--bh-old)", shape: "circle" };
  };
  const lineName = (l) => {
    if (l.computed) return `bench ${l.model} model (recomputed by b${l.measured_by})`;
    return SLOTS[l.model] ? `bench ${l.model}` : `bench 1–${OLDEST}`;
  };

  const loOf = (p) => (p.lo !== undefined ? p.lo : p.m - p.e);
  const hiOf = (p) => (p.hi !== undefined ? p.hi : p.m + p.e);
  const hasRange = (p) => (p.lo !== undefined ? p.hi !== p.lo : p.e > 0);
  const ciExcludesZero = (p) => loOf(p) > 0 || hiOf(p) < 0;
  const valueText = (unit, p) =>
    p.lo !== undefined
      ? `${fmt(unit, p.m)}${p.hi !== p.lo ? ` (95%: ${fmt(unit, p.lo)} to ${fmt(unit, p.hi)})` : ""}`
      : `${fmt(unit, p.m)}${p.e ? ` ± ${fmtE(unit, p.e)}` : ""}`;
  const ofText = (p, long) =>
    p.start ? "baseline"
      : p.steps !== undefined ? `${p.steps} merge${p.steps > 1 ? "s" : ""} since ${commitLabel(data.commits[p.since])}`
        : p.ref ? "reference (#132)"
          : p.vs !== undefined ? `${p.n} round${p.n > 1 ? "s" : ""} ${long ? "against" : "vs"} ${commitLabel(data.commits[p.vs])}`
            : `${p.n} run${p.n > 1 ? "s" : ""}`;

  // Exact ledger chain & unpaired spliced cross-check (preserved verbatim)
  const ledger = () => data.records.filter((r) => r.source === "ledger").sort((a, b) => a.after - b.after);
  function chain(fig, since) {
    const by = new Map(fig.changes.filter((c) => c.source === "ledger").map((c) => [`${c.c}:${c.vs}`, c]));
    const pts = [];
    let L = 0;
    let V = 0;
    let steps = 0;
    let broken = null;
    for (const r of ledger()) {
      if (r.after <= since) continue;
      const c = by.get(`${r.after}:${r.before}`);
      if (!c) { broken = r.after; break; }
      if (!pts.length) pts.push({ c: since, m: 0, e: 0, lo: 0, hi: 0, steps: 0, since, start: true });
      L += Math.log1p(c.m / 100);
      V += (c.e / (100 + c.m)) ** 2;
      steps += 1;
      const h = Math.sqrt(V);
      pts.push({
        c: r.after,
        m: 100 * Math.expm1(L),
        e: 0,
        lo: 100 * Math.expm1(L - h),
        hi: 100 * Math.expm1(L + h),
        steps,
        since,
      });
    }
    return { pts, broken };
  }

  function spliced(fig, since, cpu) {
    const ci = String(data.cpus.indexOf(cpu));
    const lines = fig.lines.filter((l) => !l.computed).sort((a, b) => a.measured_by - b.measured_by)
      .map((l) => new Map(l.points.filter((p) => p.k && p.k[ci]).map((p) => [p.c, p.k[ci][0]])));
    let i = lines.map((l) => l.has(since)).lastIndexOf(true);
    if (i < 0) return null;
    let at = since;
    let ratio = 1;
    for (let j = i + 1; j < lines.length; j++) {
      const join = [...lines[j].keys()].filter((c) => c >= at && lines[i].has(c)).sort((a, b) => a - b)[0];
      if (join === undefined) continue;
      ratio *= lines[i].get(join) / lines[i].get(at);
      at = join;
      i = j;
    }
    const last = Math.max(...lines[i].keys());
    return last > since ? { m: 100 * (ratio * lines[i].get(last) / lines[i].get(at) - 1), c: last } : null;
  }

  function runCounts() {
    const fig = figMap.get("eta") || data.figures[0];
    const out = {};
    for (const l of fig.lines) {
      if (l.computed) continue;
      for (const p of l.points) for (const [i, v] of Object.entries(p.k || {})) {
        out[data.cpus[i]] = (out[data.cpus[i]] || 0) + v[2];
      }
    }
    return out;
  }

  function sinceOptions() {
    const out = new Set();
    for (const r of ledger()) {
      if (major(r.bench) < 8) continue;
      out.add(r.before);
      out.add(r.after);
    }
    out.delete(data.commits.length - 1);
    return [...out].sort((a, b) => b - a);
  }

  function resolveKeys(spec) {
    if (spec.keys && spec.keys.length) return spec.keys.filter((k) => figMap.has(k));
    const prefixes = spec.dynamicPrefixes || (spec.dynamicPrefix ? [spec.dynamicPrefix] : []);
    if (!prefixes.length) return [];
    return data.figures.filter((f) => prefixes.some((p) => f.key.startsWith(p))).map((f) => f.key);
  }

  function scopeKeys(scope) {
    const out = [];
    const seen = new Set();
    const push = (k) => { if (figMap.has(k) && !seen.has(k)) { seen.add(k); out.push(k); } };
    (scope.keys || []).forEach(push);
    const prefixes = scope.dynamicPrefixes || (scope.dynamicPrefix ? [scope.dynamicPrefix] : []);
    for (const f of data.figures) if (prefixes.some((p) => f.key.startsWith(p))) push(f.key);
    return out;
  }

  function allOptsForScope(scope) {
    if (!scope.allOptions) return [];
    return scope.allOptions
      .map((o) => ({ ...o, keys: resolveKeys(o) }))
      .filter((o) => o.keys.length > 0);
  }

  function getActive() {
    let g = DASHBOARD.find((x) => x.id === state.group) || DASHBOARD[0];
    state.group = g.id;
    let sc = g.scopes.find((x) => x.id === state.scope) || g.scopes[0];
    state.scope = sc.id;
    const keys = scopeKeys(sc);
    const allOpts = allOptsForScope(sc);
    if (g.id === "relative") {
      return { group: g, scope: sc, allOpts: [], keys, activeAll: { id: sc.id, label: sc.label, keys }, singleFig: null };
    }
    const matchingAll = allOpts.find((o) => o.id === state.series);
    if (matchingAll) {
      return { group: g, scope: sc, allOpts, keys, activeAll: matchingAll, singleFig: null };
    }
    if (keys.includes(state.series)) {
      return { group: g, scope: sc, allOpts, keys, activeAll: null, singleFig: figMap.get(state.series) };
    }
    if (allOpts.length) {
      state.series = allOpts[0].id;
      return { group: g, scope: sc, allOpts, keys, activeAll: allOpts[0], singleFig: null };
    }
    state.series = keys[0];
    return { group: g, scope: sc, allOpts, keys, activeAll: null, singleFig: figMap.get(keys[0]) };
  }

  function findLocationForKey(key) {
    for (const g of DASHBOARD) {
      if (g.id === "relative") continue;
      for (const sc of g.scopes) {
        if (scopeKeys(sc).includes(key)) return { group: g.id, scope: sc.id, series: key };
      }
    }
    return null;
  }

  function save() {
    try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) { /* none */ }
  }

  function restore() {
    let loaded = null;
    try { loaded = JSON.parse(localStorage.getItem(STORE) || "null"); } catch (e) { /* none */ }
    if (!loaded) {
      // Migrate legacy bench-history-2 settings cleanly
      try {
        const legacy = JSON.parse(localStorage.getItem(LEGACY_STORE) || "null");
        if (legacy) {
          if (MODES.some(([m]) => m === legacy.view)) {
            state.mode = legacy.view;
            state.pipelineMode = legacy.view;
          }
          if (typeof legacy.cpu === "string") state.cpu = legacy.cpu;
          if (Number.isInteger(legacy.from)) state.from = legacy.from;
          if (typeof legacy.sinceSha === "string") state.sinceSha = legacy.sinceSha;
          state.backfill = legacy.backfill === true;
        }
      } catch (e) { /* none */ }
    } else {
      Object.assign(state, loaded);
    }
    if (!DASHBOARD.some((g) => g.id === state.group)) state.group = "wall";
    if (!MODES.some(([m]) => m === state.mode)) state.mode = "cpu";
    if (!MODES.some(([m]) => m === state.pipelineMode)) state.pipelineMode = "cpu";
    if (!Array.isArray(state.relHidden)) state.relHidden = [];
    state.backfill = state.backfill === true;
    state.showEarlier = state.showEarlier !== false;
  }

  // Build series segments for one figure under an effective mode.
  // Never bridges across harness major versions.
  function figSeries(fig, effMode, { includeEarlier = false } = {}) {
    if (effMode === "paired") {
      const out = [];
      const by = {};
      for (const ch of fig.changes) {
        const isBf = ch.source === "backfill";
        if (isBf && !state.backfill) continue;
        // Backfill records are all b11 vs #132; always include them when ticked.
        if (!isBf && ch.bench < state.from) continue;
        const k = isBf ? "backfill" : ch.bench;
        (by[k] ||= []).push(ch);
      }
      if (by.backfill) {
        for (const ref of new Set(by.backfill.map((p) => p.vs))) {
          by.backfill.push({ c: ref, m: 0, e: 0, n: 0, ref: true, bench: by.backfill[0].bench, source: "backfill" });
        }
        by.backfill.sort((a, b) => a.c - b.c);
      }
      for (const [k, pts] of Object.entries(by)) {
        const mj = k === "backfill" ? 0 : +k;
        out.push({
          key: `p${k}`,
          figKey: fig.key,
          major: k === "backfill" ? pts[0].bench : mj,
          name: k === "backfill"
            ? `backfill (vs ${[...new Set(pts.filter((p) => p.vs !== undefined).map((p) => commitLabel(data.commits[p.vs])))].join(", ")}, not a step)`
            : SLOTS[mj] ? `bench ${mj}` : `bench 1–${OLDEST}`,
          style: k === "backfill" ? styleOfMajor(pts[0].bench) : styleOfMajor(mj),
          joined: k === "backfill",
          dashed: k === "backfill",
          backfill: k === "backfill",
          pts,
        });
      }
      return out.sort((a, b) => (a.backfill ? 1 : b.backfill ? -1 : a.major - b.major));
    }
    if (effMode === "cumulative" || effMode === "relative") {
      const ch = chain(fig, state.since);
      if (!ch.pts.length) return [];
      return [{
        key: "cumulative",
        figKey: fig.key,
        major: 0,
        name: `since ${commitLabel(data.commits[state.since])}`,
        style: { color: "var(--bh-s1)", shape: "circle" },
        joined: true,
        dashed: false,
        backfill: false,
        pts: ch.pts,
        broken: ch.broken,
      }];
    }
    const ci = effMode === "cpu" ? data.cpus.indexOf(state.cpu) : -1;
    const out = [];
    for (const l of fig.lines) {
      if (l.measured_by < state.from) continue;
      if (l.computed && !includeEarlier) continue;
      let pts = l.points;
      if (ci >= 0) pts = pts.filter((p) => p.k && p.k[ci]).map((p) => ({ c: p.c, m: p.k[ci][0], e: p.k[ci][1], n: p.k[ci][2] }));
      if (!pts.length) continue;
      out.push({
        key: `${l.model}-${l.measured_by}-${l.computed ? 1 : 0}`,
        figKey: fig.key,
        major: l.measured_by,
        name: lineName(l),
        style: styleOfMajor(l.model),
        dashed: l.computed,
        joined: true,
        backfill: false,
        pts,
        line: l,
      });
    }
    return out;
  }

  // Assign deterministic colours for a multi-series overlay:
  // total gets s1; components/others cycle through s2..s6 (or s1..s6 if no total).
  function colorForOverlay(fig, idx, hasTotal, isRelative = false) {
    if (!isRelative && isTotal(fig)) return "var(--bh-s1)";
    const palette = !isRelative && hasTotal ? COMPONENT_SLOTS : ["--bh-s1", ...COMPONENT_SLOTS];
    return `var(${palette[idx % palette.length]})`;
  }

  function marker(shape, x, y, color, parent, r = 3.5, cls = "bh-marker") {
    let m;
    if (shape === "square") m = svg("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 1 }, parent);
    else if (shape === "diamond") m = svg("path", { d: `M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z` }, parent);
    else if (shape === "triangle") m = svg("path", { d: `M${x} ${y - r - 1}L${x + r + 1} ${y + r}L${x - r - 1} ${y + r}Z` }, parent);
    else if (shape === "cross") m = svg("path", { d: `M${x - 1.4} ${y - r}h2.8v${r - 1.4}h${r - 1.4}v2.8h${1.4 - r}v${r - 1.4}h-2.8v${1.4 - r}h${1.4 - r}v-2.8h${r - 1.4}Z` }, parent);
    else m = svg("circle", { cx: x, cy: y, r }, parent);
    m.setAttribute("class", cls);
    m.style.fill = color;
    return m;
  }

  // Roving-tabindex segmented radiogroup (mibz2 #4116 pattern)
  function makeSeg(parent, label, options, value, onSelect, { bare = false, idPrefix = null } = {}) {
    const container = bare ? parent : el("div", { class: "bh-control" }, parent);
    if (!bare) el("span", { class: "bh-control-label", text: label }, container);
    const g = el("div", { class: "bh-seg", role: "radiogroup", "aria-label": label }, container);
    const prefix = idPrefix || label.toLowerCase().replace(/[^\w]+/g, "-");
    options.forEach(([v, text], i) => {
      const id = `${prefix}-${i}`;
      const b = el("button", {
        type: "button",
        role: "radio",
        "aria-checked": String(v === value),
        tabindex: v === value ? 0 : -1,
        text,
        "data-hero-id": id,
      }, g);
      b.addEventListener("click", () => onSelect(v, id));
      b.addEventListener("keydown", (ev) => {
        const n = options.length;
        const next = {
          ArrowLeft: (i + n - 1) % n,
          ArrowUp: (i + n - 1) % n,
          ArrowRight: (i + 1) % n,
          ArrowDown: (i + 1) % n,
          Home: 0,
          End: n - 1,
        }[ev.key];
        if (next === undefined) return;
        ev.preventDefault();
        onSelect(options[next][0], `${prefix}-${next}`);
      });
    });
    return container;
  }

  function changeAndFocus(fn, refocusId) {
    fn();
    save();
    renderAll();
    if (refocusId && heroRoot) {
      heroRoot.querySelector(`[data-hero-id="${CSS.escape(refocusId)}"]`)?.focus({ preventScroll: true });
    }
  }

  function harnessOptions() {
    const latest = Math.max(...Object.keys(SLOTS).map(Number));
    const raw = [
      [1, "all (1.0.0+)"],
      [7, "7.0.0+ (split)"],
      [8, "8.0.0+"],
      [11, "11.0.0+ (backfill)"],
      [12, "12.0.0+ (split→pipe)"],
      [latest - 1, `${latest - 1}.0.0+`],
      [latest, `${latest}.0.0 only`],
    ];
    return raw.filter(([v], i) => raw.findIndex(([w]) => w === v) === i);
  }

  function latestValueForCpu(fig, cpu) {
    const ci = String(data.cpus.indexOf(cpu));
    const own = fig.lines.filter((l) => !l.computed).sort((a, b) => a.measured_by - b.measured_by);
    for (let i = own.length - 1; i >= 0; i--) {
      const pts = own[i].points.filter((p) => p.k && p.k[ci]);
      if (pts.length) return { p: { c: pts[pts.length - 1].c, m: pts[pts.length - 1].k[ci][0], e: pts[pts.length - 1].k[ci][1], n: pts[pts.length - 1].k[ci][2] }, major: own[i].measured_by };
    }
    return null;
  }

  function valueAtCommit(fig, c, effMode) {
    if (effMode === "paired") {
      const ch = fig.changes.find((p) => p.source === "ledger" && p.c === c);
      return ch || null;
    }
    if (effMode === "cumulative" || effMode === "relative") {
      const ch = chain(fig, state.since);
      return ch.pts.find((p) => p.c === c) || null;
    }
    const ci = effMode === "cpu" ? String(data.cpus.indexOf(state.cpu)) : null;
    const own = fig.lines.filter((l) => !l.computed && l.measured_by >= state.from).sort((a, b) => b.measured_by - a.measured_by);
    for (const l of own) {
      const p = l.points.find((q) => q.c === c);
      if (!p) continue;
      if (ci !== null) {
        if (p.k && p.k[ci]) return { c, m: p.k[ci][0], e: p.k[ci][1], n: p.k[ci][2], major: l.measured_by };
      } else {
        return { c, m: p.m, e: p.e, n: p.n, major: l.measured_by };
      }
    }
    return null;
  }

  // Render the KPI summary strip above the chart for quick at-a-glance reading
  function renderKpis(parent, items, effMode, unit) {
    if (!items.length) return;
    const strip = el("div", { class: "bh-kpi-strip" }, parent);
    for (const it of items) {
      const card = el("div", { class: `bh-kpi${it.isTotal ? " is-total" : ""}${it.modelled ? " is-modelled" : ""}` }, strip);
      const top = el("div", { class: "bh-kpi-label" }, card);
      if (it.color) el("span", { class: `bh-sw${it.dashed ? " is-dashed" : ""}`, style: it.dashed ? `border-color:${it.color}` : `background:${it.color}` }, top);
      el("span", { text: it.label }, top);
      if (it.isTotal) el("span", { class: "bh-role-tag", text: "Total" }, top);
      if (it.modelled && !it.allModelled) el("span", { class: "bh-role-tag is-modelled", text: "Modelled" }, top);
      const val = el("div", { class: "bh-kpi-val", text: it.valueText }, card);
      if (it.title) val.title = it.title;
      el("div", { class: "bh-kpi-sub", text: it.sub }, card);
    }
  }

  // Render contextual callouts (modelled, mixed runners, backfill, shift-left, harness duration)
  function renderCallouts(parent, active, figs, effMode, totalBroken = null) {
    const notes = [];
    if (effMode === "absolute") {
      notes.push({
        cls: "bh-callout bh-callout-warn",
        html: "<strong>Mixed runner CPUs:</strong> GitHub runners vary by up to ~1.8× on the same commit (e.g. EPYC 9V45 runs the release ETA in ~0.64× of EPYC 7763). A commit that drew faster or slower runners moves on its own — switch to <strong>One runner CPU</strong> or <strong>Paired change</strong> for like-with-like comparisons.",
      });
    }
    if (effMode === "paired") {
      notes.push({
        cls: "bh-callout",
        text: state.backfill
          ? "Backfill shown (dashed): each older milestone (#84–#127) was measured by bench 11.0.0 directly against #132 (0% reference) — positive means slower than #132. Not sequential merge steps, and never chained into Cumulative change."
          : "Confidence encoding: filled markers exclude zero (95% CI wholly above or below 0%); hollow markers cross zero (within noise). Backfill (#84–#127 vs #132) is hidden by default.",
      });
    }
    if (active.group.id === "relative" && state.since !== null) {
      notes.push({
        cls: "bh-callout bh-callout-norm",
        text: `Normalised cumulative change from ${commitLabel(data.commits[state.since])}: ledger merge ratios multiplied on the log scale (never backfill), 95% intervals added in quadrature assuming independent steps.${figs.every(isModelled) ? " Every series here is a modelled projection (dashed)." : ""}`,
      });
    }
    if (active.singleFig && COMPANION_TOTAL[active.singleFig.key]) {
      const comp = figMap.get(COMPANION_TOTAL[active.singleFig.key]);
      if (comp) {
        const latest = valueAtCommit(comp, data.commits.length - 1, effMode);
        const shiftText = `Shift-left guard: moving work between stages (#134, #140, #148) can raise one stage while total pipeline time falls. Companion total — ${comp.label}: ${latest ? valueText(effMode === "paired" || effMode === "cumulative" ? "%" : comp.unit, latest) + ` at ${commitLabel(data.commits[latest.c])}` : "see total series"}.`;
        notes.push({ cls: "bh-callout", text: shiftText });
      }
    }
    if (totalBroken !== null) {
      notes.push({
        cls: "bh-callout bh-callout-warn",
        text: `Cumulative chain stops before ${commitLabel(data.commits[totalBroken])}: that ledger record did not measure at least one selected series.`,
      });
    }
    for (const n of notes) {
      const box = el("div", { class: n.cls, role: "note" }, parent);
      if (n.html) box.innerHTML = n.html;
      else box.textContent = n.text;
    }
  }

  // Main shared-axis SVG chart renderer.
  // Supports both:
  // - Single-series mode: colour + marker shape encode harness major version, dashed lines for recomputed earlier models.
  // - Multi-series ("All" / "Relative") mode: colour encodes metric series, totals bolded, modelled dashed in Relative,
  //   harness discontinuities remain unbroken gaps (separate <polyline> per major!).
  function renderPlot(host, { figs, active, effMode, isMulti, unit, isRelative }) {
    const plotWrap = el("div", { class: "bh-hero-chart" }, host);
    const legendBar = el("div", { class: "bh-legend-bar" }, host);
    const legend = el("div", { class: "bh-hero-legend-inline" }, legendBar);
    const controlsRight = el("div", { class: "bh-legend-actions" }, legendBar);
    const resetBtn = el("button", {
      type: "button",
      class: "bh-reset-focus",
      "data-hero-id": "reset-focus",
      text: "Reset focus",
      hidden: "",
    }, controlsRight);
    const hiddenSet = new Set(isRelative ? state.relHidden.filter((k) => figs.some((f) => f.key === k)) : []);
    const showAllBtn = isRelative
      ? el("button", {
        type: "button",
        class: "bh-reset-focus",
        "data-hero-id": "rel-show-all",
        text: "Show all",
        hidden: hiddenSet.size ? null : "",
      }, controlsRight)
      : null;

    const readout = el("p", {
      class: "bh-hero-commit bh-readout",
      "aria-live": "polite",
    }, host);
    const tip = el("div", { class: "bh-tip", hidden: "" }, plotWrap);

    // Build series descriptors
    const hasTotal = figs.some((f) => isTotal(f));
    const entries = []; // { id, fig, label, fullLabel, color, dashed, isTotal, isModelled, segments: [...] }
    const includeEarlier = !isMulti && state.showEarlier;
    figs.forEach((f, idx) => {
      const segs = figSeries(f, effMode, { includeEarlier });
      if (!segs.length) return;
      if (isMulti) {
        if (hiddenSet.has(f.key)) return;
        const color = colorForOverlay(f, idx, hasTotal, isRelative);
        entries.push({
          id: f.key,
          fig: f,
          label: displayLabel(f, isRelative),
          fullLabel: f.label,
          color,
          dashed: isRelative && isModelled(f),
          isTotal: isTotal(f),
          isModelled: isModelled(f),
          segments: segs,
          broken: segs[0]?.broken ?? null,
        });
      } else {
        // Single-series: each harness major (or recomputed model or backfill) is its own legend entry
        for (const s of segs) {
          entries.push({
            id: s.key,
            fig: f,
            label: s.name,
            fullLabel: `${f.label} — ${s.name}`,
            color: s.style.color,
            shape: s.style.shape,
            dashed: s.dashed,
            isTotal: isTotal(f),
            isModelled: isModelled(f),
            backfill: s.backfill,
            segments: [s],
            broken: s.broken ?? null,
          });
        }
      }
    });

    // Clear stale pinned focus if series disappeared
    if (focus.pinned && !entries.some((e) => e.id === focus.pinned)) focus.pinned = null;
    if (focus.hover && !entries.some((e) => e.id === focus.hover)) focus.hover = null;

    const allSegs = entries.flatMap((e) => e.segments.map((s) => ({ entry: e, seg: s })));
    const cs = [...new Set(allSegs.flatMap(({ seg }) => seg.pts.map((p) => p.c)))].sort((a, b) => a - b);

    // Populate KPI strip (for latest commit on each entry in multi mode, or single series headline)
    const kpiHost = host.querySelector(".bh-kpi-slot");
    if (kpiHost) {
      kpiHost.textContent = "";
      if (isMulti && cs.length) {
        const allModelled = figs.every((f) => isModelled(f));
        const kpis = figs.map((f, idx) => {
          const entry = entries.find((e) => e.id === f.key);
          const color = entry ? entry.color : colorForOverlay(f, idx, hasTotal, isRelative);
          if (!entry) {
            return { label: displayLabel(f, isRelative), color, isTotal: isTotal(f), modelled: isModelled(f), allModelled, valueText: "hidden / none", sub: "not shown" };
          }
          // (never the backfill: its last point is the #132 reference itself, always 0%)
          const lastSeg = entry.segments.filter((g) => !g.backfill).at(-1) || entry.segments.at(-1);
          const lp = lastSeg.pts[lastSeg.pts.length - 1];
          const sub = effMode === "cpu"
            ? `${commitLabel(data.commits[lp.c])} · b${lastSeg.major} · ${lp.n} run${lp.n > 1 ? "s" : ""}`
            : effMode === "absolute"
              ? `${commitLabel(data.commits[lp.c])} · b${lastSeg.major} · mixed`
              : effMode === "paired"
                ? `${commitLabel(data.commits[lp.c])} · ${lp.n} rnd${lp.n > 1 ? "s" : ""}`
                : `${commitLabel(data.commits[lp.c])} · ${lp.steps} merge${lp.steps > 1 ? "s" : ""}`;
          return {
            label: displayLabel(f, isRelative),
            color,
            dashed: entry.dashed,
            isTotal: entry.isTotal,
            modelled: entry.isModelled,
            allModelled,
            valueText: fmt(unit, lp.m),
            title: valueText(unit, lp),
            sub,
          };
        });
        renderKpis(kpiHost, kpis, effMode, unit);
      } else if (!isMulti && figs.length === 1 && cs.length) {
        const f = figs[0];
        const own = entries.filter((e) => !e.dashed && !e.backfill);
        const head = (own.length ? own : entries).reduce((a, e) => {
          const pa = a.segments[0].pts.at(-1).c;
          const pe = e.segments[0].pts.at(-1).c;
          return pe >= pa ? e : a;
        });
        const lp = head.segments[0].pts.at(-1);
        const kpis = [{
          label: shortLabel(f),
          color: head.color,
          isTotal: isTotal(f),
          modelled: isModelled(f),
          allModelled: isModelled(f),
          valueText: fmt(unit, lp.m),
          title: valueText(unit, lp),
          sub: `${commitLabel(data.commits[lp.c])} · ${head.label} · ${ofText(lp, false)}`,
        }];
        if (hasRange(lp)) {
          kpis.push({
            label: "95% interval",
            valueText: lp.lo !== undefined ? `${fmt(unit, lp.lo)} to ${fmt(unit, lp.hi)}` : `± ${fmtE(unit, lp.e)}`,
            sub: effMode === "cumulative" ? `${lp.steps} chained merges` : `${lp.n} run${lp.n > 1 ? "s" : ""}/round${lp.n > 1 ? "s" : ""}`,
          });
        }
        if (COMPANION_TOTAL[f.key]) {
          const comp = figMap.get(COMPANION_TOTAL[f.key]);
          if (comp) {
            const cv = valueAtCommit(comp, lp.c, effMode);
            if (cv) {
              kpis.push({
                label: `Total: ${shortLabel(comp)}`,
                color: "var(--bh-old)",
                isTotal: true,
                modelled: isModelled(comp),
                allModelled: isModelled(f),
                valueText: fmt(unit, cv.m),
                sub: `shift-left context @ ${commitLabel(data.commits[cv.c])}`,
              });
            }
          }
        }
        renderKpis(kpiHost, kpis, effMode, unit);
      }
    }

    // Empty state (e.g. retired historical phase under bench 18 only, or all series hidden)
    if (!cs.length) {
      el("p", {
        class: "bh-empty",
        text: isRelative && hiddenSet.size
          ? "Every series is hidden. Click \"Show all\" to restore them."
          : effMode === "cpu"
            ? `No measurements on ${state.cpu} runners for this selection in bench ${state.from}.0.0+. Try another runner CPU or an earlier harness version.`
            : effMode === "cumulative" || effMode === "relative"
              ? `No ledger measurements after ${commitLabel(data.commits[state.since])} for this selection.`
              : "No measurements in the harness versions shown.",
      }, plotWrap);
      if (isRelative) buildRelativeLegend(legend, figs, hiddenSet, showAllBtn, () => {});
      readout.textContent = "No points to display for the current filters.";
      renderTable(host.querySelector(".bh-table-slot"), [], cs, unit, effMode);
      return;
    }

    const xi = new Map(cs.map((c, i) => [c, i]));
    const W = Math.max(280, Math.round(plotWrap.clientWidth) || 760);
    const narrow = W < 560;
    const H = narrow ? 255 : 310;

    // Y-scale: means set the scale; extreme CIs (e.g. 1-run bench 1.x or wide cumulative bands)
    // reach at most half the mean span further and are cleanly clipped to the plot rect.
    let mlo = Infinity;
    let mhi = -Infinity;
    for (const { seg } of allSegs) {
      for (const p of seg.pts) {
        mlo = Math.min(mlo, p.m);
        mhi = Math.max(mhi, p.m);
      }
    }
    const span = Math.max(mhi - mlo, Math.abs(mhi) * 0.06, 1e-9);
    let lo = Infinity;
    let hi = -Infinity;
    for (const { seg } of allSegs) {
      for (const p of seg.pts) {
        lo = Math.min(lo, Math.max(loOf(p), mlo - span * 0.5));
        hi = Math.max(hi, Math.min(hiOf(p), mhi + span * 0.5));
      }
    }
    if (unit !== "%") {
      lo = 0;
      hi = Math.max(hi, mhi * 1.05, 1e-6);
    } else {
      lo = Math.min(0, lo);
      hi = Math.max(0, hi);
    }
    const ticks = niceTicks(unit, lo, hi, narrow ? 4 : 5);
    lo = Math.min(lo, ticks[0]);
    hi = Math.max(hi, ticks[ticks.length - 1]);

    const unitCaption = unit === "%"
      ? (effMode === "paired" ? "% paired change (lower is faster)" : `${isRelative ? (figs.every(isModelled) ? "Modelled: " : "Measured: ") : ""}% cumulative change since ${commitLabel(data.commits[state.since])} (lower is better)`)
      : unit === "MB" ? "Peak / size (MB or GB)"
        : unit === "n" ? "Count (files)"
          : active.group.id === "eta" ? "Modelled duration (lower is faster)"
            : active.group.id === "bench" ? "Harness job wall time"
              : "Measured duration (lower is faster)";

    const s = svg("svg", {
      viewBox: `0 0 ${W} ${H}`,
      width: W,
      height: H,
      role: "group",
      "aria-label": `${active.group.title} — ${active.scope.label}, ${entries.length} series over ${cs.length} commits`,
    }, plotWrap);

    // Measure SVG text dynamically before fixing margins so zero labels ever overflow viewBox
    const meas = svg("text", { class: "bh-tick", x: 0, y: -50 }, s);
    const textW = (t, cls = "bh-tick") => {
      meas.setAttribute("class", cls);
      meas.textContent = t;
      return meas.getComputedTextLength();
    };
    const maxTickW = Math.max(28, ...ticks.map((v) => textW(tickFmt(unit, v))));
    const M = { l: Math.ceil(maxTickW) + 12, r: 16, t: 32, b: 36 };
    const inner = W - M.l - M.r;
    const ih = H - M.t - M.b;
    const padX = cs.length > 1 ? Math.min(10, inner * 0.025) : 0;
    const x = (c) => (cs.length === 1 ? M.l + inner / 2 : M.l + padX + (xi.get(c) * (inner - 2 * padX)) / (cs.length - 1));
    const y = (v) => M.t + ((hi - v) * ih) / (hi - lo || 1);

    const clipId = `bh-clip-${Math.random().toString(36).slice(2, 8)}`;
    svg("rect", { x: M.l, y: M.t, width: Math.max(0, inner), height: Math.max(0, ih) }, svg("clipPath", { id: clipId }, svg("defs", {}, s)));

    // Gridlines and y-ticks
    const gridG = svg("g", { class: "bh-grid" }, s);
    for (const t of ticks) {
      svg("line", {
        x1: M.l, x2: W - M.r, y1: y(t), y2: y(t),
        class: t === 0 ? "bh-base" : "bh-gridline",
      }, gridG);
      svg("text", { x: M.l - 6, y: y(t) + 4, "text-anchor": "end", class: "bh-tick", text: tickFmt(unit, t) }, gridG);
    }

    // Unit caption clamped safely inside [4, W - 4]
    const uText = narrow ? (unit === "%" ? `${isRelative ? (figs.every(isModelled) ? "Modelled: " : "Measured: ") : ""}% change` : unit === "MB" ? "MB / GB" : unit === "n" ? "count" : "duration") : unitCaption;
    const uW = textW(uText, "bh-unit");
    const uX = M.l + uW <= W - 4 ? M.l : Math.max(4, W - uW - 4);
    svg("text", { x: uX, y: 12, class: "bh-unit", text: uText }, gridG);

    // Harness-version discontinuity hairlines (absolute/cpu modes)
    if (effMode === "cpu" || effMode === "absolute") {
      const majorsShown = [...new Set(allSegs.filter(({ seg }) => !seg.dashed).map(({ seg }) => seg.major))].sort((a, b) => a - b);
      const minMajor = majorsShown[0];
      let lastLabelRight = -Infinity;
      for (const mj of majorsShown) {
        if (mj === minMajor) continue;
        // Find discontinuity x: exact start commit if plotted, else midpoint before first plotted commit of this major
        const startC = data.starts?.[String(mj)];
        let bx = null;
        if (startC !== undefined && xi.has(startC)) {
          bx = x(startC);
        } else {
          const firstC = Math.min(...allSegs.filter(({ seg }) => !seg.dashed && seg.major === mj).flatMap(({ seg }) => seg.pts.map((p) => p.c)));
          const fi = xi.get(firstC);
          if (fi > 0) bx = (x(cs[fi - 1]) + x(firstC)) / 2;
        }
        if (bx === null) continue;
        svg("line", { x1: bx, x2: bx, y1: M.t - 6, y2: H - M.b, class: "bh-break" }, gridG);
        const lbl = `b${mj}`;
        const lw = textW(lbl, "bh-tick bh-break-label");
        const lx = Math.min(bx + 2, W - 4 - lw);
        if (lx < lastLabelRight + 4) continue;
        lastLabelRight = lx + lw;
        svg("text", { x: lx, y: M.t - 8, class: "bh-tick bh-break-label", text: lbl }, gridG);
      }
    }

    // X-axis tick labels: latest commit always first, then milestones, then first commit, then evenly spaced
    const placedX = [];
    const tryPlaceX = (c, isMilestone = false) => {
      const cm = data.commits[c];
      const lbl = commitLabel(cm);
      const tw = textW(lbl);
      const tx = x(c);
      if (isMilestone) {
        svg("line", { x1: tx, x2: tx, y1: H - M.b, y2: H - M.b + 4, class: "bh-base" }, gridG);
      }
      let anchor = "middle";
      if (tx - tw / 2 < 2) anchor = "start";
      else if (tx + tw / 2 > W - 2) anchor = "end";
      const left = anchor === "start" ? tx : anchor === "end" ? tx - tw : tx - tw / 2;
      const right = left + tw;
      if (placedX.some(([a, b]) => left < b + 10 && right > a - 10)) return false;
      placedX.push([left, right]);
      svg("text", { x: tx, y: H - M.b + 17, "text-anchor": anchor, class: "bh-tick", text: lbl }, gridG);
      return true;
    };
    tryPlaceX(cs[cs.length - 1], !!data.commits[cs[cs.length - 1]].milestone);
    for (const c of cs.slice().reverse()) {
      if (data.commits[c].milestone) tryPlaceX(c, true);
    }
    tryPlaceX(cs[0], false);
    const stepTarget = narrow ? 5 : 8;
    const stride = Math.max(1, Math.floor(cs.length / stepTarget));
    for (let i = cs.length - 1; i >= 0; i -= stride) tryPlaceX(cs[i], false);

    // Draw clipped series layers: bands, lines, whiskers, markers
    const plotG = svg("g", { "clip-path": `url(#${clipId})` }, s);
    const bandG = svg("g", { class: "bh-layer-bands" }, plotG);
    const lineG = svg("g", { class: "bh-layer-lines" }, plotG);
    const ptG = svg("g", { class: "bh-layer-pts" }, plotG);

    const gap = cs.length > 1 ? (inner - 2 * padX) / (cs.length - 1) : 99;
    const showAllMarkers = gap >= 7 || cs.length <= 25 || effMode === "paired";
    const seriesEls = new Map(); // entry.id -> { bands, lines, pts }

    const offsetOf = (entryIdx) => {
      if (!isMulti || effMode !== "paired" || entries.length < 2 || gap < 6) return 0;
      const spread = Math.min(gap * 0.5, (entries.length - 1) * 3.5);
      return -spread / 2 + (spread * entryIdx) / (entries.length - 1);
    };

    entries.forEach((entry, ei) => {
      const dx = offsetOf(ei);
      const bEls = [];
      const lEls = [];
      const pEls = [];
      const clsBase = `bh-series ${entry.isTotal ? "bh-series-total" : "bh-series-component"}${entry.dashed ? " bh-series-dashed" : ""}${entry.backfill ? " bh-series-backfill" : ""}`;

      for (const seg of entry.segments) {
        // 95% confidence band (hidden when dimmed; emphasized when active or single-series)
        if (seg.joined && seg.pts.length >= 2 && seg.pts.some(hasRange)) {
          const top = seg.pts.map((p) => `${(x(p.c) + dx).toFixed(1)},${y(hiOf(p)).toFixed(1)}`);
          const bot = seg.pts.slice().reverse().map((p) => `${(x(p.c) + dx).toFixed(1)},${y(loOf(p)).toFixed(1)}`);
          const band = svg("polygon", {
            points: top.concat(bot).join(" "),
            class: `bh-band${entry.isTotal ? " is-total" : ""}`,
            "data-series": entry.id,
          }, bandG);
          band.style.fill = entry.color;
          bEls.push(band);
        }
        // Line segment — strictly within ONE harness major version!
        if (seg.joined && seg.pts.length >= 2) {
          const pl = svg("polyline", {
            points: seg.pts.map((p) => `${(x(p.c) + dx).toFixed(1)},${y(p.m).toFixed(1)}`).join(" "),
            class: `${clsBase} bh-line${entry.dashed ? " bh-dashed" : ""}`,
            "data-series": entry.id,
            "data-bench": seg.major,
          }, lineG);
          pl.style.stroke = entry.color;
          lEls.push(pl);
        }
        // Whiskers and markers (with exact data-identity attributes on EVERY plotted point)
        for (const p of seg.pts) {
          const px = x(p.c) + dx;
          const py = y(p.m);
          const cm = data.commits[p.c];
          const sig = effMode === "paired" && !p.ref ? ciExcludesZero(p) : null;
          const g = svg("g", {
            class: `bh-pt${entry.isTotal ? " is-total" : ""}${sig === true ? " bh-marker-sig" : sig === false ? " bh-marker-ns" : ""}`,
            "data-series": entry.fig.key,
            "data-legend": entry.id,
            "data-commit": p.c,
            "data-pr": cm.pr ?? "",
            "data-bench": seg.major,
            "data-source": p.source || (seg.backfill ? "backfill" : "ledger"),
            "data-value": p.m,
            "data-lo": loOf(p),
            "data-hi": hiOf(p),
            ...(sig !== null ? { "data-sig": sig ? "1" : "0" } : {}),
          }, ptG);
          if ((!seg.joined || seg.pts.length === 1) && hasRange(p)) {
            const w = svg("line", {
              x1: px, x2: px, y1: y(loOf(p)), y2: y(hiOf(p)),
              class: "bh-whisker",
            }, g);
            w.style.stroke = entry.color;
          }
          const isEnd = p === seg.pts[seg.pts.length - 1];
          const showDot = showAllMarkers || !seg.joined || seg.pts.length === 1 || isEnd;
          if (showDot) {
            const r = entry.isTotal ? 3.8 : 3.0;
            const shape = isMulti ? (entry.isTotal ? "circle" : "circle") : (entry.shape || "circle");
            const m = marker(shape, px, py, sig === false ? "var(--bh-surface)" : entry.color, g, r, sig === false ? "bh-marker bh-hollow" : "bh-marker");
            if (sig === false) m.style.stroke = entry.color;
          }
          pEls.push(g);
        }
      }
      seriesEls.set(entry.id, { bands: bEls, lines: lEls, pts: pEls });
    });

    // Crosshair & hit layer
    const cross = svg("line", { y1: M.t, y2: H - M.b, class: "bh-cross", visibility: "hidden" }, s);
    const hit = svg("rect", {
      x: M.l - 8,
      y: M.t - 6,
      width: Math.max(10, inner + 16),
      height: Math.max(10, ih + 10),
      class: "bh-hit",
      tabindex: 0,
      "data-hero-id": "plot",
      "aria-label": "Interactive chart: Left/Right steps commits, Up/Down cycles series, Home/End jumps to ends, Enter pins focus, Escape resets focus.",
    }, s);

    const legendBtns = new Map();
    const applyHighlight = () => {
      const act = focus.pinned || focus.hover;
      const hasAct = !!act && seriesEls.has(act);
      for (const [id, els] of seriesEls) {
        const on = hasAct && id === act;
        const dim = hasAct && id !== act;
        for (const b of els.bands) {
          b.classList.toggle("is-on", on);
          b.classList.toggle("is-dim", dim || (isRelative && !hasAct) || (isMulti && !isRelative && !hasAct && !entries.find((e) => e.id === id)?.isTotal));
        }
        for (const l of els.lines) {
          l.classList.toggle("is-on", on);
          l.classList.toggle("is-dim", dim);
        }
        for (const p of els.pts) {
          p.classList.toggle("is-on", on);
          p.classList.toggle("is-dim", dim);
        }
      }
      for (const [id, btn] of legendBtns) {
        btn.classList.toggle("is-focus", hasAct && id === act);
        // (Relative chips show and hide their series: pressed there means shown, not pinned)
        if (!isRelative) btn.setAttribute("aria-pressed", String(focus.pinned === id));
      }
      resetBtn.hidden = !focus.pinned;
    };

    const clearFocus = () => {
      focus.pinned = null;
      focus.hover = null;
      tip.hidden = true;
      cross.setAttribute("visibility", "hidden");
      applyHighlight();
      updateReadout(focus.commit !== null && xi.has(focus.commit) ? focus.commit : cs[cs.length - 1]);
    };
    resetBtn.addEventListener("click", clearFocus);

    // Build legend buttons
    if (isRelative) {
      buildRelativeLegend(legend, figs, hiddenSet, showAllBtn, (id, btn) => {
        legendBtns.set(id, btn);
        btn.addEventListener("pointerenter", () => { if (!hiddenSet.has(id)) { focus.hover = id; applyHighlight(); } });
        btn.addEventListener("focus", () => { if (!hiddenSet.has(id)) { focus.hover = id; applyHighlight(); } });
        btn.addEventListener("pointerleave", () => { if (focus.hover === id) { focus.hover = null; applyHighlight(); } });
        btn.addEventListener("blur", () => { if (focus.hover === id) { focus.hover = null; applyHighlight(); } });
      });
    } else {
      for (const entry of entries) {
        const b = el("button", {
          type: "button",
          class: `bh-ws-item${entry.isTotal ? " is-total" : ""}`,
          "aria-pressed": String(focus.pinned === entry.id),
          "data-key": entry.id,
          title: entry.fullLabel,
        }, legend);
        const kSvg = svg("svg", { width: 22, height: 10, "aria-hidden": "true" }, b);
        if (!entry.segments[0] || entry.segments[0].joined) {
          const ln = svg("line", { x1: 1, x2: 21, y1: 5, y2: 5, class: `bh-line${entry.dashed ? " bh-dashed" : ""}` }, kSvg);
          ln.style.stroke = entry.color;
          ln.style.strokeWidth = entry.isTotal ? 2.6 : 1.9;
        }
        marker(isMulti ? "circle" : (entry.shape || "circle"), 11, 5, entry.color, kSvg, entry.isTotal ? 3.2 : 2.6);
        el("span", { text: entry.label }, b);
        if (isMulti && entry.isTotal) el("span", { class: "bh-role-tag", text: "Total" }, b);
        if (isMulti && entry.isModelled && !figs.every((f) => isModelled(f))) el("span", { class: "bh-role-tag is-modelled", text: "Modelled" }, b);
        b.addEventListener("click", () => {
          focus.pinned = focus.pinned === entry.id ? null : entry.id;
          focus.hover = focus.pinned;
          applyHighlight();
        });
        b.addEventListener("pointerenter", () => { focus.hover = entry.id; applyHighlight(); });
        b.addEventListener("focus", () => { focus.hover = entry.id; applyHighlight(); });
        b.addEventListener("pointerleave", () => { if (focus.hover === entry.id) { focus.hover = null; applyHighlight(); } });
        b.addEventListener("blur", () => { if (focus.hover === entry.id) { focus.hover = null; applyHighlight(); } });
        legendBtns.set(entry.id, b);
      }
      if (effMode === "paired") {
        const keySig = el("span", { class: "bh-ws-key" }, legend);
        const ks = svg("svg", { width: 12, height: 10, "aria-hidden": "true" }, keySig);
        marker("circle", 6, 5, "var(--bh-ink-2)", ks, 3);
        el("span", { text: "95% CI excludes 0" }, keySig);
        const keyNs = el("span", { class: "bh-ws-key" }, legend);
        const kn = svg("svg", { width: 12, height: 10, "aria-hidden": "true" }, keyNs);
        const hc = marker("circle", 6, 5, "var(--bh-surface)", kn, 3, "bh-marker bh-hollow");
        hc.style.stroke = "var(--bh-ink-2)";
        el("span", { text: "crosses 0" }, keyNs);
      }
    }

    const updateReadout = (c) => {
      const cm = data.commits[c];
      readout.textContent = "";
      el("strong", { text: commitLabel(cm) }, readout);
      readout.append(` · ${cm.date.slice(0, 10)}${cm.milestone ? " · milestone" : ""}${SHIFT_LEFT_PRS.has(cm.pr) ? " · shift-left" : ""} · ${cm.subject.length > 76 ? `${cm.subject.slice(0, 74)}…` : cm.subject}`);
      const actId = focus.pinned || focus.hover;
      if (actId) {
        const e = entries.find((q) => q.id === actId);
        if (e) {
          for (const seg of e.segments) {
            const p = seg.pts.find((q) => q.c === c);
            if (p) {
              readout.append(` · ${e.label}: `);
              el("strong", { text: valueText(unit, p) }, readout);
              break;
            }
          }
        }
      }
      readout.append(" · ");
      el("a", { href: `${REPO}/commit/${cm.sha}`, text: cm.sha.slice(0, 7) }, readout);
      if (cm.pr) {
        readout.append(" · ");
        el("a", { href: `${REPO}/pull/${cm.pr}`, text: `#${cm.pr}` }, readout);
      }
      const runs = runsOf(c);
      if (runs.length) {
        readout.append(` · run${runs.length > 1 ? "s" : ""} `);
        runs.forEach((u, i) => {
          if (i) readout.append(" ");
          el("a", { href: u, text: u.split("/").pop() }, readout);
        });
      }
    };

    const showTip = (c, py) => {
      focus.commit = c;
      const cm = data.commits[c];
      cross.setAttribute("x1", x(c));
      cross.setAttribute("x2", x(c));
      cross.setAttribute("visibility", "visible");
      updateReadout(c);

      tip.textContent = "";
      el("div", {
        class: "bh-tip-title",
        text: `${commitLabel(cm)} · ${cm.sha.slice(0, 7)} · ${cm.date.slice(0, 10)}${cm.milestone ? " · milestone" : ""}`,
      }, tip);
      el("div", { class: "bh-tip-subject", text: cm.subject.length > 90 ? `${cm.subject.slice(0, 88)}…` : cm.subject }, tip);
      if (SHIFT_LEFT_PRS.has(cm.pr)) {
        el("div", { class: "bh-tip-shift", text: "Shift-left commit: work moved between stages — read stage changes beside the total." }, tip);
      }
      const actId = focus.pinned || focus.hover;
      for (const e of entries) {
        for (const seg of e.segments) {
          const p = seg.pts.find((q) => q.c === c);
          if (!p) continue;
          const row = el("div", { class: `bh-tip-row${actId === e.id ? " is-on" : ""}` }, tip);
          const k = svg("svg", { width: 14, height: 8, "aria-hidden": "true" }, row);
          const ln = svg("line", { x1: 1, x2: 13, y1: 4, y2: 4, class: `bh-line${e.dashed ? " bh-dashed" : ""}` }, k);
          ln.style.stroke = e.color;
          el("strong", { text: valueText(unit, p) }, row);
          el("span", { text: ` ${e.label}${e.isModelled && isRelative ? " (modelled)" : ""}, ${isMulti && (effMode === "cpu" || effMode === "absolute") ? `b${seg.major}, ` : ""}${ofText(p, false)}` }, row);
          if (effMode === "absolute" && seg.line) {
            const full = seg.line.points.find((q) => q.c === c);
            if (full && full.k) {
              const parts = Object.entries(full.k).map(([i, v]) => `${data.cpus[i]} ${fmt(unit, v[0])} (${v[2]})`);
              el("div", { class: "bh-tip-cpu", text: parts.join(" · ") }, tip);
            }
          }
        }
      }
      tip.hidden = false;
      const bw = plotWrap.clientWidth || W;
      const k = bw / W;
      const px = x(c) * k;
      const tw = tip.offsetWidth;
      if (narrow) {
        tip.style.left = "0px";
        tip.style.top = `${H * k + 6}px`;
      } else {
        let left = px + 14;
        if (left + tw > bw) left = px - tw - 14;
        tip.style.left = `${Math.max(0, Math.min(bw - tw, left))}px`;
        const top = M.t * k;
        const bot = (H - M.b) * k - tip.offsetHeight;
        tip.style.top = `${py < M.t + ih / 2 ? Math.max(top, bot) : top}px`;
      }
    };

    const nearestCommit = (px) => cs.reduce((a, c) => (Math.abs(x(c) - px) < Math.abs(x(a) - px) ? c : a), cs[0]);
    const handlePointer = (ev) => {
      const r = s.getBoundingClientRect();
      const px = ((ev.clientX - r.left) * W) / r.width;
      const py = ((ev.clientY - r.top) * H) / r.height;
      showTip(nearestCommit(px), py);
    };
    hit.addEventListener("pointermove", handlePointer);
    hit.addEventListener("pointerdown", handlePointer);
    hit.addEventListener("pointerleave", (ev) => {
      if (ev.pointerType !== "touch") {
        tip.hidden = true;
        cross.setAttribute("visibility", "hidden");
      }
    });
    let ki = cs.length - 1;
    hit.addEventListener("focus", () => {
      if (focus.commit !== null && xi.has(focus.commit)) ki = xi.get(focus.commit);
      showTip(cs[ki], M.t + ih / 2);
    });
    hit.addEventListener("blur", () => {
      // (On a phone the tip is in the page's flow: hiding it as a tap starts would move the
      // button being tapped, and the tap would miss)
      if (narrow) return;
      tip.hidden = true;
      cross.setAttribute("visibility", "hidden");
    });
    hit.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowLeft") ki = Math.max(0, ki - 1);
      else if (ev.key === "ArrowRight") ki = Math.min(cs.length - 1, ki + 1);
      else if (ev.key === "Home") ki = 0;
      else if (ev.key === "End") ki = cs.length - 1;
      else if (ev.key === "ArrowUp" || ev.key === "ArrowDown") {
        if (!entries.length) return;
        const cur = focus.pinned || focus.hover;
        const i = entries.findIndex((e) => e.id === cur);
        const ni = i < 0 ? 0 : (i + (ev.key === "ArrowDown" ? 1 : entries.length - 1)) % entries.length;
        if (focus.pinned) focus.pinned = entries[ni].id;
        else focus.hover = entries[ni].id;
        applyHighlight();
      } else if (ev.key === "Enter" || ev.key === " ") {
        if (focus.pinned) focus.pinned = null;
        else if (focus.hover) focus.pinned = focus.hover;
        else if (entries.length) focus.pinned = entries[0].id;
        applyHighlight();
      } else if (ev.key === "Escape") {
        clearFocus();
        return;
      } else return;
      ev.preventDefault();
      showTip(cs[ki], M.t + ih / 2);
    });

    meas.remove();
    applyHighlight();
    updateReadout(cs[cs.length - 1]);
    renderTable(host.querySelector(".bh-table-slot"), entries, cs, unit, effMode);
  }

  function buildRelativeLegend(legend, figs, hiddenSet, showAllBtn, registerBtn) {
    const hasTotal = figs.some((f) => isTotal(f));
    if (showAllBtn) {
      showAllBtn.hidden = hiddenSet.size === 0;
      showAllBtn.addEventListener("click", () => changeAndFocus(() => { state.relHidden = []; }, `chip-${figs[0].key}`));
    }
    figs.forEach((f, idx) => {
      const off = hiddenSet.has(f.key);
      const color = colorForOverlay(f, idx, hasTotal, true);
      const b = el("button", {
        type: "button",
        class: `bh-ws-item${isTotal(f) ? " is-total" : ""}${off ? " is-off" : ""}`,
        "aria-pressed": String(!off),
        "data-key": f.key,
        "data-hero-id": `chip-${f.key}`,
        title: off ? `Show ${f.label}` : `Hide ${f.label}`,
      }, legend);
      const kSvg = svg("svg", { width: 22, height: 10, "aria-hidden": "true" }, b);
      const ln = svg("line", { x1: 1, x2: 21, y1: 5, y2: 5, class: `bh-line${isModelled(f) ? " bh-dashed" : ""}` }, kSvg);
      ln.style.stroke = color;
      ln.style.strokeWidth = isTotal(f) ? 2.6 : 1.9;
      marker("circle", 11, 5, color, kSvg, isTotal(f) ? 3.2 : 2.6);
      el("span", { text: displayLabel(f, true) }, b);
      if (isTotal(f)) el("span", { class: "bh-role-tag", text: "Total" }, b);
      if (isModelled(f)) el("span", { class: "bh-role-tag is-modelled", text: "Modelled" }, b);
      b.addEventListener("click", () => {
        const next = new Set(state.relHidden);
        if (off) next.delete(f.key);
        else next.add(f.key);
        changeAndFocus(() => { state.relHidden = [...next]; }, `chip-${f.key}`);
      });
      registerBtn(f.key, b);
    });
  }

  // Collapsible data table for the active chart
  function renderTable(slot, entries, cs, unit, effMode) {
    if (!slot) return;
    const wasOpen = slot.querySelector("details")?.open || false;
    slot.textContent = "";
    if (!cs.length || !entries.length) return;
    const det = el("details", { class: "bh-data-table", open: wasOpen ? true : null }, slot);
    el("summary", { text: `Data table (${cs.length} commit${cs.length === 1 ? "" : "s"}, ${entries.length} series)` }, det);
    const fill = () => {
      let wrap = det.querySelector(".bh-table-wrap");
      if (wrap) wrap.remove();
      wrap = el("div", { class: "bh-table-wrap" }, det);
      const table = el("table", {}, wrap);
      const hr = el("tr", {}, el("thead", {}, table));
      for (const h of ["commit", "date", "series", "value", "of", "runs"]) el("th", { text: h }, hr);
      const tbody = el("tbody", {}, table);
      for (const c of cs.slice().reverse()) {
        const cm = data.commits[c];
        for (const e of entries) {
          for (const seg of e.segments) {
            const p = seg.pts.find((q) => q.c === c);
            if (!p) continue;
            const tr = el("tr", {}, tbody);
            const where = el("td", {}, tr);
            el("a", { href: `${REPO}/commit/${cm.sha}`, text: cm.sha.slice(0, 7) }, where);
            if (cm.pr) {
              where.append(" (");
              el("a", { href: `${REPO}/pull/${cm.pr}`, text: `#${cm.pr}` }, where);
              where.append(")");
            }
            el("td", { text: cm.date.slice(0, 10) }, tr);
            el("td", { text: e.fullLabel && entries.length > 1 && e.fig ? `${shortLabel(e.fig)} (${seg.major ? `b${seg.major}` : "chain"})` : e.label }, tr);
            el("td", { text: valueText(unit, p), class: "bh-num" }, tr);
            el("td", { text: ofText(p, true), class: "bh-num" }, tr);
            const ran = el("td", {}, tr);
            runsOf(c).forEach((u, i) => {
              if (i) ran.append(" ");
              el("a", { href: u, text: u.split("/").pop() }, ran);
            });
          }
        }
      }
    };
    det.addEventListener("toggle", () => { if (det.open && !det.querySelector(".bh-table-wrap")) fill(); });
    if (wasOpen) fill();
  }

  function renderHero() {
    if (!heroRoot || !heroRoot.isConnected) return;
    heroRoot.textContent = "";
    drawnWidth = window.innerWidth;
    const active = getActive();
    const isBench = active.group.id === "bench";
    const isRel = active.group.id === "relative";
    const effMode = isRel ? "relative" : (isBench ? (BENCH_MODES.some(([m]) => m === state.mode) ? state.mode : "cpu") : state.mode);
    const badgeText = active.scope.badge || active.group.badge;
    const badgeClass = active.scope.badgeClass || active.group.badgeClass;

    // Two-level header: Level 1 = Metric group, Level 2 = compatible Scope / Series / Mode controls
    const head = el("div", { class: "bh-hero-head" }, heroRoot);
    const topRow = el("div", { class: "bh-hero-top" }, head);
    const titleBox = el("div", { class: "bh-title-row" }, topRow);
    el("h2", { class: "bh-hero-title", id: "bench-dashboard", text: active.group.title }, titleBox);
    el("span", { class: `bh-badge ${badgeClass}`, text: badgeText }, titleBox);

    makeSeg(
      topRow,
      "Metric group",
      DASHBOARD.map((g) => [g.id, g.label]),
      state.group,
      (v, id) => changeAndFocus(() => {
        if (state.group !== "bench" && state.group !== "relative" && v === "bench") state.pipelineMode = state.mode;
        if ((state.group === "bench" || state.group === "relative") && v !== "bench" && v !== "relative") state.mode = state.pipelineMode;
        state.group = v;
        const gNew = DASHBOARD.find((x) => x.id === v);
        state.scope = gNew.scopes[0].id;
        const allNew = allOptsForScope(gNew.scopes[0]);
        state.series = allNew.length ? allNew[0].id : scopeKeys(gNew.scopes[0])[0];
        focus.pinned = null;
        focus.hover = null;
      }, id),
      { bare: true, idPrefix: "group" },
    );

    const submenu = el("div", { class: "bh-submenu" }, head);

    // Scope / Preset selector (only when the group has multiple scopes)
    if (active.group.scopes.length > 1) {
      makeSeg(
        submenu,
        isRel ? "Preset" : "Scope",
        active.group.scopes.map((sc) => [sc.id, sc.label]),
        state.scope,
        (v, id) => changeAndFocus(() => {
          state.scope = v;
          const scNew = active.group.scopes.find((x) => x.id === v);
          const allNew = allOptsForScope(scNew);
          state.series = allNew.length ? allNew[0].id : scopeKeys(scNew)[0];
          focus.pinned = null;
          focus.hover = null;
        }, id),
        { idPrefix: "scope" },
      );
    }

    // Series / Metric selector (not needed for Relative presets)
    if (!isRel) {
      const seriesOpts = [
        ...active.allOpts.map((o) => [o.id, o.label]),
        ...active.keys.map((k) => [k, shortLabel(figMap.get(k))]),
      ];
      if (seriesOpts.length > 1) {
        makeSeg(
          submenu,
          active.allOpts.length ? "Series" : "Metric",
          seriesOpts,
          active.activeAll ? active.activeAll.id : active.singleFig.key,
          (v, id) => changeAndFocus(() => {
            state.series = v;
            focus.pinned = null;
            focus.hover = null;
          }, id),
          { idPrefix: "series" },
        );
      }
    }

    // Mode & filter row (only compatible controls shown)
    const modeRow = el("div", { class: "bh-submenu bh-mode-row" }, head);
    if (!isRel) {
      const allowedModes = isBench ? BENCH_MODES : MODES;
      makeSeg(
        modeRow,
        "View",
        allowedModes,
        effMode,
        (v, id) => changeAndFocus(() => {
          state.mode = v;
          if (!isBench) state.pipelineMode = v;
          focus.pinned = null;
          focus.hover = null;
        }, id),
        { idPrefix: "mode" },
      );
    }
    if (effMode === "cpu") {
      const counts = runCounts();
      const cpuL = el("label", { class: "bh-field" }, modeRow);
      el("span", { class: "bh-control-label", text: "Runner" }, cpuL);
      const cpuS = el("select", { "aria-label": "Runner CPU", "data-hero-id": "cpu-select" }, cpuL);
      for (const c of data.cpus) {
        el("option", { value: c, text: `${c} (${counts[c] || 0})`, selected: c === state.cpu }, cpuS);
      }
      cpuS.addEventListener("change", () => changeAndFocus(() => { state.cpu = cpuS.value; }, "cpu-select"));
    }
    if (effMode === "cpu" || effMode === "absolute" || effMode === "paired") {
      const fromL = el("label", { class: "bh-field" }, modeRow);
      el("span", { class: "bh-control-label", text: "Harness" }, fromL);
      const fromS = el("select", { "aria-label": "Harness versions", "data-hero-id": "from-select" }, fromL);
      for (const [v, lbl] of harnessOptions()) {
        el("option", { value: v, text: lbl, selected: v === state.from }, fromS);
      }
      fromS.addEventListener("change", () => changeAndFocus(() => { state.from = +fromS.value; }, "from-select"));
    }
    if (effMode === "cumulative" || effMode === "relative") {
      const sinceL = el("label", { class: "bh-field" }, modeRow);
      el("span", { class: "bh-control-label", text: "Since" }, sinceL);
      const sinceS = el("select", { "aria-label": "Cumulative baseline commit", "data-hero-id": "since-select" }, sinceL);
      for (const c of sinceOptions()) {
        const cm = data.commits[c];
        el("option", { value: c, text: `${commitLabel(cm)} · ${cm.date.slice(0, 10)}`, selected: c === state.since }, sinceS);
      }
      sinceS.addEventListener("change", () => changeAndFocus(() => {
        state.since = +sinceS.value;
        state.sinceSha = data.commits[state.since].sha;
      }, "since-select"));
    }
    const figs = active.activeAll ? active.activeAll.keys.map((k) => figMap.get(k)).filter(Boolean) : [active.singleFig].filter(Boolean);
    const hasBackfill = figs.some((f) => f.changes.some((ch) => ch.source === "backfill"));
    if (effMode === "paired" && hasBackfill) {
      const bfL = el("label", { class: "bh-field bh-check" }, modeRow);
      const bf = el("input", { type: "checkbox", checked: state.backfill, "data-hero-id": "backfill-toggle" }, bfL);
      el("span", { text: "Backfill (vs #132)" }, bfL);
      bf.addEventListener("change", () => changeAndFocus(() => {
        state.backfill = bf.checked;
        if (bf.checked && state.from > 11) state.from = 11;
      }, "backfill-toggle"));
    }
    const hasComputed = !active.activeAll && active.singleFig && active.singleFig.lines.some((l) => l.computed);
    if (hasComputed && (effMode === "cpu" || effMode === "absolute")) {
      const eL = el("label", { class: "bh-field bh-check" }, modeRow);
      const ec = el("input", { type: "checkbox", checked: state.showEarlier, "data-hero-id": "earlier-toggle" }, eL);
      el("span", { text: "Earlier models (dashed)" }, eL);
      ec.addEventListener("change", () => changeAndFocus(() => { state.showEarlier = ec.checked; }, "earlier-toggle"));
    }

    // Group/scope subtitle
    el("p", { class: "bh-note bh-scope-note", text: active.scope.note || active.group.desc }, heroRoot);

    // Callouts + chart container (KPI strip, plot, legend, readout, collapsible table)
    const brokenAny = (effMode === "cumulative" || effMode === "relative")
      ? (figs.map((f) => chain(f, state.since).broken).find((b) => b !== null) ?? null)
      : null;
    renderCallouts(heroRoot, active, figs, effMode, brokenAny);

    const isMulti = !!active.activeAll;
    const unit = (effMode === "paired" || effMode === "cumulative" || isRel) ? "%" : (figs[0]?.unit || "s");
    const chartBox = el("div", { class: "bh-chart-container" }, heroRoot);
    el("div", { class: "bh-kpi-slot" }, chartBox);
    const tableSlot = el("div", { class: "bh-table-slot" }, chartBox);

    renderPlot(chartBox, { figs, active, effMode, isMulti, unit, isRelative: isRel });
    chartBox.appendChild(tableSlot);
  }

  function jumpToMetric(key) {
    const loc = findLocationForKey(key);
    if (!loc) return;
    if (state.group !== "bench" && state.group !== "relative") state.pipelineMode = state.mode;
    state.group = loc.group;
    state.scope = loc.scope;
    state.series = loc.series;
    if (loc.group !== "bench") state.mode = state.pipelineMode;
    focus.pinned = null;
    focus.hover = null;
    save();
    renderAll();
    heroRoot?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function summaryTable(wrap, title, keys) {
    const tableWrap = el("div", { class: "bh-table-wrap" }, wrap);
    const table = el("table", { class: "bh-summary-table", "aria-label": title }, tableWrap);
    const hr = el("tr", {}, el("thead", {}, table));
    for (const h of ["metric", "kind", "change", "95% interval", "merges", "to", `${state.cpu} alone`]) el("th", { text: h }, hr);
    const tbody = el("tbody", {}, table);
    for (const key of keys) {
      const fig = figMap.get(key);
      if (!fig) continue;
      const { pts, broken } = chain(fig, state.since);
      const tr = el("tr", { class: "bh-summary-row", tabindex: 0, role: "button", "aria-label": `Open ${fig.label} in dashboard` }, tbody);
      tr.addEventListener("click", () => jumpToMetric(key));
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); jumpToMetric(key); }
      });
      el("td", { text: fig.label }, tr);
      const kindTd = el("td", {}, tr);
      el("span", { class: `bh-badge ${isModelled(fig) ? "bh-badge-modelled" : "bh-badge-measured"}`, text: isModelled(fig) ? "Modelled" : "Measured" }, kindTd);
      if (!pts.length) {
        el("td", { text: "not measured across this span", colspan: 5, class: "bh-muted-cell" }, tr);
        continue;
      }
      const p = pts[pts.length - 1];
      const sig = ciExcludesZero(p);
      const chTd = el("td", { class: "bh-num" }, tr);
      if (sig) el("strong", { text: fmt("%", p.m) }, chTd);
      else chTd.textContent = fmt("%", p.m);
      const ciTd = el("td", { class: "bh-num", text: `${fmt("%", p.lo)} to ${fmt("%", p.hi)}` }, tr);
      if (sig) ciTd.classList.add("bh-ci-sig");
      el("td", { class: "bh-num", text: String(p.steps) }, tr);
      el("td", { class: "bh-num", text: `${commitLabel(data.commits[p.c])}${broken !== null ? ` (stopped @${commitLabel(data.commits[broken])})` : ""}` }, tr);
      const one = spliced(fig, state.since, state.cpu);
      el("td", { class: "bh-num", text: one ? `${fmt("%", one.m)}${one.c !== p.c ? ` (@${commitLabel(data.commits[one.c])})` : ""}` : "–" }, tr);
    }
  }

  function renderSummaryAndCatalog() {
    if (!listRoot || !listRoot.isConnected) return;
    listRoot.textContent = "";

    const head = data.commits[data.commits.length - 1];
    const ledgerCount = data.records.filter((r) => r.source === "ledger").length;
    const backfillCount = data.records.filter((r) => r.source === "backfill").length;
    const meta = el("p", {
      class: "bh-meta",
      text: `${data.commits.length} commits of master (to ${commitLabel(head)}, ${head.date.slice(0, 10)}); ${data.records.length} paired runs (${ledgerCount} ledger, ${backfillCount} backfill). Generated ${data.generated.replace("T", " ").replace("+00:00", " UTC")}.`,
    }, listRoot);
    meta.id = "bench-meta";

    // Compact cumulative summary table
    const wrap = el("section", { class: "bh-summary" }, listRoot);
    el("h2", { class: "bh-group", id: "bench-since", text: `Cumulative merge effects since ${commitLabel(data.commits[state.since])}` }, wrap);
    el("p", {
      class: "bh-note",
      text: `Chained from master's paired ledger merges only (never backfill), with 95% intervals added in quadrature on the log scale. The rightmost column is an unpaired cross-check using ${state.cpu}'s means spliced at harness starts. Click any row to open it in the dashboard above.`,
    }, wrap);
    // Measured and modelled figures in tables of their own, never row beside row
    for (const [title, keys] of [
      ["Measured on the sample", SUMMARY.filter((k) => !isModelled(figMap.get(k)))],
      ["Modelled for a release (ETA)", SUMMARY.filter((k) => isModelled(figMap.get(k)))],
    ]) {
      el("h3", { text: title }, wrap);
      summaryTable(wrap, title, keys);
    }

    // Collapsible quick-jump catalog of ALL metrics (closed by default so page stays focused)
    const cat = el("details", { class: "bh-catalog" }, listRoot);
    el("summary", { text: `Browse all ${data.figures.length} metrics (quick jump)` }, cat);
    const catBody = el("div", { class: "bh-catalog-body" }, cat);
    for (const g of DASHBOARD) {
      if (g.id === "relative") continue;
      const gKeys = [...new Set(g.scopes.flatMap((sc) => scopeKeys(sc)))];
      if (!gKeys.length) continue;
      const sec = el("div", { class: "bh-cat-group" }, catBody);
      el("h3", { text: `${g.title} (${gKeys.length})` }, sec);
      const tw = el("div", { class: "bh-table-wrap" }, sec);
      const tb = el("table", {}, tw);
      const r0 = el("tr", {}, el("thead", {}, tb));
      for (const h of ["metric", "kind", "latest (" + state.cpu + ")", "versions"]) el("th", { text: h }, r0);
      const body = el("tbody", {}, tb);
      for (const k of gKeys) {
        const f = figMap.get(k);
        if (!f) continue;
        const own = f.lines.filter((l) => !l.computed);
        const majors = own.map((l) => l.model);
        const lv = latestValueForCpu(f, state.cpu);
        const tr = el("tr", { class: "bh-summary-row", tabindex: 0, role: "button", "aria-label": `Open ${f.label}` }, body);
        tr.addEventListener("click", () => jumpToMetric(k));
        tr.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); jumpToMetric(k); }
        });
        el("td", { text: f.label }, tr);
        const kt = el("td", {}, tr);
        el("span", { class: `bh-badge ${f.kind === "modelled" ? "bh-badge-modelled" : f.kind === "harness" ? "bh-badge-harness" : "bh-badge-measured"}`, text: f.kind === "modelled" ? "Modelled" : f.kind === "harness" ? "Harness" : "Measured" }, kt);
        el("td", { class: "bh-num", text: lv ? `${fmt(f.unit, lv.p.m)} @${commitLabel(data.commits[lv.p.c])}` : "–" }, tr);
        el("td", { class: "bh-num", text: majors.length ? `b${Math.min(...majors)}–b${Math.max(...majors)}` : "–" }, tr);
      }
    }
  }

  function renderAll() {
    renderHero();
    renderSummaryAndCatalog();
  }

  let resizeT = null;
  let drawnWidth = 0;
  const onResize = () => {
    clearTimeout(resizeT);
    resizeT = setTimeout(() => {
      // Only a new width changes the chart: a phone's URL bar resizes the height as it scrolls
      if (heroRoot && heroRoot.isConnected && data && window.innerWidth !== drawnWidth) renderHero();
    }, 150);
  };

  async function init() {
    heroRoot = document.getElementById("bench-hero");
    listRoot = document.getElementById("bench-history");
    const host = heroRoot || listRoot;
    if (!host || host.dataset.ready) return;
    if (heroRoot) { heroRoot.dataset.ready = "1"; heroRoot.classList.add("bh-root", "bh-hero"); heroRoot.textContent = "Loading benchmark history…"; }
    if (listRoot) { listRoot.dataset.ready = "1"; listRoot.classList.add("bh-root"); }
    const src = (heroRoot && heroRoot.dataset.src) || (listRoot && listRoot.dataset.src);
    if (!src) return;
    try {
      const res = await fetch(src, { cache: "no-cache" });
      if (!res.ok) throw new Error(`${res.status}`);
      data = await res.json();
    } catch (e) {
      const msg = `The benchmark history (${src}) could not be loaded: build it with scripts/bench_history.py.`;
      if (heroRoot) heroRoot.textContent = msg;
      else if (listRoot) listRoot.textContent = msg;
      return;
    }
    figMap = new Map(data.figures.map((f) => [f.key, f]));
    const majors = [...new Set(data.commits.flatMap((c) => c.benches))].sort((a, b) => b - a);
    SLOTS = Object.fromEntries(majors.slice(0, 5).map((m, i) => [m, i + 1]));
    OLDEST = majors.length > 5 ? majors[5] : 0;
    restore();
    if (!data.cpus.includes(state.cpu)) {
      const counts = runCounts();
      state.cpu = data.cpus.slice().sort((a, b) => (counts[b] || 0) - (counts[a] || 0))[0];
    }
    const sinces = sinceOptions();
    state.since = data.commits.findIndex((c) => c.sha === state.sinceSha);
    if (!sinces.includes(state.since)) {
      const pr = data.commits.findIndex((c) => c.pr === SINCE_PR);
      state.since = sinces.includes(pr) ? pr : sinces[Math.min(sinces.length - 1, 9)];
    }
    renderAll();
  }

  window.addEventListener("resize", onResize);
  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
