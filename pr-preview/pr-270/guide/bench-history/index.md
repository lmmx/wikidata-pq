# Benchmark history

The CI quick-tier benchmark over master's commits, grouped by measurement contract with shared, physically compatible axes. Measured sample figures, modelled release ETAs, normalised relative changes, and the harness's own runtime stay strictly separate.

Loading the benchmark history…

## How to read the dashboard

- **Two-level selector.** Choose a top-level metric group (**Measured wall**, **Measured CPU**, **Release ETA (modelled)**, **Peak memory**, **Disk & files**, **Relative overview (%)**, or **Bench duration**), then select a compatible timing boundary (**Scope**) and either **All** or an individual series. Every **All** view combines only metrics that share one unit, kind, and timing boundary (finalise's sub-stages are drawn with finalise itself, their sum over the same run); totals are visually emphasised over additive components. Unlike metrics (scratch disk peak MB, device bytes written MB, and file count) have no combined **All** overlay.
- **Measured vs modelled.** Sample timings and peak RSS are measured directly on the quick-tier workload (33,220 entities, nothing modelled). Release ETAs, overlapped release walls, and release-scale RSS are **Modelled** extrapolations to release 20260928 (121.8M entities; see `bench/README.md`). The two never share an axis, in **Relative overview (%)** either: its **Measured** presets hold sample figures only, and the release ETA has a **Modelled** preset of its own, drawn dashed. The summary below the chart keeps them in separate tables too.
- **Lines by harness major version.** A figure keeps the same meaning only within a major version of the benchmark harness (`bench/CHANGELOG.md`). Points are never bridged across major versions; each new major version starts with a vertical dashed rule (`b12`, `b13`, …, `b18`). On single-series views where a newer harness back-computed an earlier model on the same runs (`eta_10`, `pipeline_eta_9`, `finalise_eta_8`, …), toggle **Earlier models (dashed)** to show those recomputations alongside the current model.
- **Bands and confidence.** Shaded bands and whiskers show the 95% interval of the mean over a commit's runs (or a record's paired rounds). In **Paired change**, filled markers indicate a 95% interval that excludes zero, while hollow markers cross zero.
- **Runner speed cohorts.** GitHub's runners differ by up to ~1.8× on the same commit (`EPYC 7763`, `EPYC 9V74`, `EPYC 9V45`, and Intel Xeons; `EPYC 9V45` runs the release ETA in about 0.64× of `EPYC 7763`'s time). The dashboard defaults to **One runner CPU** (`EPYC 7763`, the CPU with the most runs across master's history). **All runners (mixed)** averages every CPU together (the hover lists per-CPU means). **Paired change** compares each merge directly against its predecessor on the same runner, eliminating runner-mix drift.
- **Paired vs cumulative change.** **Cumulative change** (and **Relative overview (%)**) chains master's own paired **ledger** merges from the selected baseline commit (`#133` by default) by multiplying ratios and adding 95% log-scale half-widths in quadrature, treating steps as independent. Commits skipped by the bench (docs-only pushes) count as no change. Backfill runs are **never** chained into cumulative curves.
- **Shift-left guard.** Moving work from one stage to another raises the receiving stage while the whole-pipeline total falls (`#134` and `#148` moved work from the pipeline into the split; `#140` moved partitioning from chunks into group merges). Drilling into any stage displays a companion whole-pipeline total in the KPI strip and callout so a stage rise is never read as a whole-pipeline regression.
- **Backfill (`#84`–`#132`).** Milestone commits from `#84` to `#132` were measured by bench 11.0.0 directly against `#132` (`reference: "after"`). They join bench 11's line in absolute/CPU views. In **Paired change**, each backfill point compares an older commit against `#132` (not against its predecessor; positive means slower than `#132`), so backfill is hidden unless **Backfill (vs #132)** is ticked and is never chained into cumulative totals.
- **Bench duration (harness runtime).** Master's full-tier job duration (setup, timed measurements, and supplementary checks; bench 17.15.0+) sits at the end of the selector. It is not a pipeline figure, has no paired/cumulative view, and excludes PRs (which run the shorter ~6 min PR tier).

## Harness major-version discontinuities

Each row marks a break in meaning for the figures listed (`bench/CHANGELOG.md`):

| version | pull request | what changed meaning                                                                                                                           |
| ------- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| 18.0.0  | #253         | dump slice snaks ordered as the dumps write them (`datavalue`, then `datatype`); every split figure and `split_eta_10`                         |
| 17.0.0  | #159         | overlapped split + both sets' runs added (`overlap.py`), group size fixed by source bytes                                                      |
| 16.0.0  | #160         | parity extended to `claims_labels`' published part files; `claims_labels` stage timed separately                                               |
| 15.0.0  | #151         | each part's `entities` file passed separately like claims; split parity checks it; `pipeline_claims_cpu` restricted to claims                  |
| 14.0.0  | #148         | pipeline reads term and sitelink tables built by the split; split parity checks those built tables                                             |
| 13.0.0  | #141         | split parity checks built claims files by content (rows, order, schema, row groups) rather than bytes                                          |
| 12.0.0  | #133         | pipeline input is the split's own output (5 quick / 42 full chunks, not 4 / 66); every pipeline and finalise figure (ETA model stays 11.0.0's) |
| 11.0.0  | #130         | pipeline worker starts modelled as fixed cost; dump slice escaped like real dumps; measured end-to-end totals added                            |
| 10.0.0  | #128         | pipeline and finalise ETAs scale claims by their own rows and bytes rather than by entities                                                    |
| 9.0.0   | #119         | finalise ETA treats worker start-up as fixed cost; release-scale finalise peak RSS modelled                                                    |
| 8.0.0   | #111         | finalise on 3× rows mirrors release claims-key file layout; finalise peak RSS added                                                            |

Earlier breaks (1.0.0–7.0.0, covering initial benchmark setup, split timing, and exact checks) are documented in `bench/CHANGELOG.md`.

## Remaining caveats and boundaries

1. **No local, workstation, or swarm results in deployed curves.** Only CI quick-tier records from the `bench-results` branch and committed `docs/benchmarks/backfill/` milestones appear here. Local timings (`docs/guide/performance.md`), workstation runs (`just bench-i9`, `just bench-bz2-cap`, `evidence` branch), and research swarm runs (`research/swarm5-*`) are never merged into deployed CI series.
1. **Minor-version modelled refinements inside a major segment.** Within `b15` (15.1.0, 15.2.0) and `b17` (17.1.0, 17.2.0), modelled release figures changed definition while measured sample figures remained identical. Check `bench/CHANGELOG.md` before interpreting small steps in modelled ETA or overlapped release wall curves across those PRs.
1. **Sparse runner overlap at harness starts.** When a new major version's first commit did not run on every CPU model, that CPU's discontinuity rule sits just before its first plotted commit (for example, `#254` under `b18` ran on `EPYC 9V74`, `EPYC 9V45`, and `Xeon 8573C`, so on `EPYC 7763` the `b18` segment begins at `#253`).
1. **Arithmetic round averaging in `scripts/bench_history.py`.** `paired()` averages a round's forward and reverse halves arithmetically rather than geometrically, kept unchanged to preserve exact point-for-point identity with the existing dashboard. For noisy, high-variance metrics such as `device_written_mb`, this can slightly bias paired means upward (`bench/CHANGELOG.md` 17.1.0).
1. **Independence assumption and axis clipping.** Cumulative quadrature intervals assume independent merge steps, so a single noisy merge widens every downstream interval (visible in **Paired change**). Y-axes clip extreme intervals to keep means legible; tooltips and collapsible tables always report exact unclipped values.
1. **Quick tier vs full release.** Quick-tier results are a regression signal on a 33,220-entity sample (`bench/README.md`, "Does quick predict full?"). Absolute durations depend on runner CPU and do not predict wall time on a 20-core release host.

The data is generated by `scripts/bench_history.py` from the `bench-results` branch (master's records) and `docs/benchmarks/backfill/` during every push to master and after each Benchmark run on master.
