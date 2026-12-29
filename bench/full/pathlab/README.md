# Offline release experiments

[Decisions and receipts](../../../docs/journal/2026-12-29-release-path.md).
This sits beside the CI benchmark. It changes no release default. Use the
driver on Linux, from repository root with the locked project environment.
The driver accepts only a cached custom file. It starts bench/full's local
path with the offline hook, loopback discard endpoint, telemetry disabled
and no Hub credentials. Do not point actual release commands at these work
directories. The experimental ledgers are private to a case.

## Input

The recorded cache uses the following preparation, outside any measurement.
The first command reads **only** the public Wikimedia dump server. A cached
copy with the same SHA suffices if that dated source has gone.

```sh
uv sync --frozen
source .venv/bin/activate
lab=bench/full/pathlab
root=$(mktemp -d)
python bench/full/splice.py "$root/mix.bz2" --release 20261221 --windows 16 --window-mb 6 --meta "$root/source.json"
echo "5f00fb444fe63a2d3393dfc7e76fe9997148d149a4b094a467f2ec121b1d7c3e  $root/mix.bz2" | sha256sum -c -
python bench/full/run.py fetch --cache "$root/cache" --release 20261221 --custom mix --file "$root/mix.bz2"
```

The local custom cache importer expects lbzip2 for its decode check.
A bzip2 executable linked as lbzip2 works for this -dc invocation. The timed
split uses the native decoder. Allow several GB for multiple runs. Each
retains its scratch, private trees, logs and branch files for inspection.

## Reproduction

```sh
python "$lab/test_sink.py"
python "$lab/test_restart.py"
python "$lab/model.py" > "$root/grid.csv"
python "$lab/sensitivity.py" > "$root/stress.csv"
python "$lab/bounds.py" | gzip -n > "$root/bounds.jsonl.gz"
python "$lab/campaign.py" "$root/cache" "$root/series"
python "$lab/analyze.py" "$root/series/raw" > "$root/runs.csv" 2> "$root/intervals.json"
python "$lab/reuse.py" "$root/series/p1-both-7"
```

The same analysis works on the archived raw directory without any dump.
For a single independent case, choose an unused output directory. Run
ordinary Python with assertions enabled. A rate of 0 disables both waits.

```sh
python "$lab/case.py" "$root/cache" "$root/one" lean 7
python "$lab/receipt.py" "$root/one" lean 7 "$root/one.json.gz"
```

| Arm | Group handling | Main / scholar claims | Cross-run gate |
|---|---|---|---|
| base | normal, fake remote | first / first | 32 GB |
| keep | normal plus existing keep switch | first / first | 32 GB |
| local | private groups | first / first | 32 GB |
| order | normal | last / first | 64 GB |
| last | private | last / last | 64 GB |
| both | private | last / first | 64 GB |
| spill | private except scholar claims | last / first | 64 GB |
| lean | private main only, reclaimed after finalise returns | first / first | runs serialized |

The tests intentionally hold partitioning, compaction, schema checks, stable
string sort, verification, references and output layout fixed. The clock is
cached bz2 to both finalise markers and completion of the recipe's restart
tail. The scaled fixture lacks the card example IDs. Final card rendering
and promotion are excluded. Initial card scaffolding counts towards sent
bytes. A single monotonic reservation clock per direction aggregates calls
across processes. Each direction is independent. Upload is decimal MB/s,
download 75 MB/s. Link event timestamps are monotonic nanoseconds. Subtract
start from end for reserved service. Arrival to acknowledgement also
includes queueing and oversleep. Do not sum concurrent calls' wall times.
Stage times are from the full benchmark, with end-to-end CPU including
stand-in and verification overhead. The underlying full harness emits
unpaced labels and linear projections in its default summary, which are
inapplicable to paced runs. Use receipt.py and analyze.py here.

The receipt stores case, package versions, configuration, stages, spans,
aggregate resources, placements checked, upload and download calls and
reservations. Separate SHA-256 digests cover all Parquet paths and bytes
and all final branch files including scaffolding. The private store uses
same-filesystem links. Loss of the machine loses the checkpoints. A
missing or changed source at rewrite fails closed. Restore trusted files
or rebuild from the cached dump in a fresh tree. No switch between modes
mid-run, no attempt to model remote crash consistency, account quotas,
Xet state or multi-machine recovery.
