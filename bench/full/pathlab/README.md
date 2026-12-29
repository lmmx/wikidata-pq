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
| wide | private | first / first | 64 GB |
| order | normal | last / first | 64 GB |
| last | private | last / last | 64 GB |
| both | private | last / first | 64 GB |
| retire | private through verified handoff | last / first | 64 GB |
| retire-first | private through verified handoff | first / first | 32 GB |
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

## Replay the release traffic mix separately

```sh
d=docs/journal/2026-12-29-release-path
python "$lab/test_profile.py"
python "$lab/replay.py" "$root/replay" --cache "$root/cache" --reference "$d/raw/p1-base-7.json.gz"
python "$lab/replay.py" "$root/replay" > "$root/replay.csv"
```

A replay uses the ordinary cached input and stores profile.json beside
each result. The archived replay can also be summarized by passing its
directory without --cache and --reference. The source, group uploads,
published uploads and group returns each use release sizes divided by 64.
The source follows the existing 14.5 MB/s assumption. Its local writer
exposes a growing .part to the split and renames after the cached SHA
matches. Each repo's measured calls receive its release service budget
proportional to actual sample bytes. The pending-byte gauge receives the
release table size, exercising the existing gates. Manifest and integrity
checks see only real file sizes. Initial card scaffolding stays at sample
size. A profile with rate 0 still paces the source.

Read the result as measured wall under synthetic contention. CPU work,
startup, file counts, polls, verification, key skew and the six observed
group closes do not scale with that clock. In particular, the first
transmission comes much later than with 60 evenly spaced groups. Never
multiply this wall by 64 to predict a release.

## Independent multipart check

Force the sort planner in both arms to use a 256 MiB in-memory limit,
128 MiB nominal buckets and 12 MiB part target. These figures override
the captured defaults in the offline planner only. Compare the complete
branch digests within this pair, then stream the original and multipart
Parquet keys in path order to check Arrow schemas and values across layouts.

```sh
mkdir "$root/buckets"
for arm in base both
do
  python "$lab/case.py" "$root/cache" "$root/buckets/$arm" "$arm" 0 --buckets
  python "$lab/receipt.py" "$root/buckets/$arm" "$arm" 0 "$root/buckets/$arm.json.gz"
done
python "$lab/bucket_check.py" "$root/series/p1-base-7" "$root/buckets"
```

## Real process recovery

```sh
python "$lab/restart_case.py" "$root/cache" "$root/restart" "$d/raw/p1-base-7.json.gz"
```

An independent unpaced test uses a new work directory on the same
filesystem as the cache. It terminates a main process immediately after
the pushed ledger write and a finalise process immediately after downloaded,
then resumes normally and runs the finalisation command again. This test
uses serial preparation to isolate the two failures. It does not inject
failures into benchmark timings.

## Verify the archived data

```sh
python "$lab/test_archive.py"
python "$lab/analyze.py" "$d/replay/raw"
HF_HUB_OFFLINE=1 python -m unittest discover -s "$lab" -v
```

The first command uses only the standard library and the checkout. It
checks the regenerated scenario grids, paired intervals, call accounting,
digest identities and reservation intervals for each archived case.

## Paired checkpoint

The archived fine series stops after its 16 paired runs. Reproduce these
results without requesting any unpaired diagnostics or running a release.

```sh
d=docs/journal/2026-12-29-release-path
lab=bench/full/pathlab
python "$lab/analyze.py" "$d/fine/raw" --pairs-only
python "$lab/test_archive.py"
```

To continue the full fine protocol later, use a fresh output directory
with copies of fine/raw and fine/clock.json. Pass the archived
fine/calibration.json.gz as the reference to replay.py. The driver
checks the existing paired receipts and skips those runs. Do not
reuse an incomplete work tree.

## Change only the fixture's group cadence

To test the coarse first upload, start a separate calibration and replay.
Keep the original split and all production paths in the primary comparison.
Here the offline split wrapper changes its batch to 2,557 entities. The
group threshold is one byte so a set closes after every nonempty part.
Each receipt checks the split count, logged setting and group ledgers.

```sh
python "$lab/case.py" "$root/cache" "$root/fine/ref" base 0 --fine
python "$lab/receipt.py" "$root/fine/ref" base 0 "$root/fine/calibration.json.gz"
python "$lab/replay.py" "$root/fine" --cache "$root/cache" --reference "$root/fine/calibration.json.gz"
python "$lab/analyze.py" "$root/fine/raw" > "$root/fine/runs.csv" 2> "$root/fine/intervals.json"
```

This uses a new reference to apportion the same release service across
more group calls. Compare the final output against stock separately.
The calibration itself has no imposed waits. With this reference the
driver alternates three pairs per rate at 7 and 30 MB/s, one per rate
at 60 and 120, then four single-arm interventions at 7. The analyzer
reports paired intervals at 7 and 30 (suffix _30). Keep each series in
its own directory so the clocks and expected group counts cannot mix.

## Check smaller reusable fragments

```sh
python "$lab/fragments.py" "$root/series/p1-both-7" "$root/buckets/both"
```

Requires cc for the existing October offline Xet boundary code. Compare
SHA-256 and length of every chunk against a perfect index across all
repos. The first tree must still have both its private and final files.
Measure the intermediate-to-final overlap and then final-to-multipart
overlap for exactly the same entities. Separately count repetitions in
each target. The two counts can overlap. No client or server is involved.
The code loads one sample Parquet file at a time.

## Local pipe control

```sh
python "$lab/test_pipe.py"
python "$lab/case.py" "$root/cache" "$root/pipe-one" base 7 --pipe
python "$lab/receipt.py" "$root/pipe-one" base 7 "$root/pipe-one.json.gz"
```

Choose base or both. This separate sink accepts no release weighting.
The source always follows the cached file at 14.5 MB/s. In each
direction, a lock serializes whole calls. The receiver writes actual
bytes from an OS pipe to files, verifies the aggregate SHA against the
sender before replacement and logs counts, digest and completion. The
end timestamp is the earliest permitted finish at this rate, ack the
actual finish. Keep local I/O overhead in the measured wall. A link rate
of zero disables both pipe limits and still paces the source.

Run the paired pipe campaign separately. Rerunning it validates completed
receipts before continuing. A failed incomplete directory must be moved
aside first. The summary columns ending in _over measure seconds under
the lock after subtracting nominal service, separately by call kind.
They include scheduling, hashing, copy and filesystem time that exceeded
the rate budget. The paired output has a suffix for each rate, 0 uncapped.

```sh
python "$lab/pipe_campaign.py" "$root/pipe" --cache "$root/cache"
python "$lab/pipe_campaign.py" "$root/pipe" > "$root/pipe/runs.csv" 2> "$root/pipe/intervals.json"
```

## Retire redundant checkpoints

The retire arms use the regular private store through the sort's
sourced stage. Immediately after the compacted-copy check, when the
sort removes compact/src, remove only that table's recorded private
group files. The preflight verifies the compaction and sort stages,
refuses unknown paths and symlinks, and tolerates a subset after an
interruption. Same-filesystem links are required for the disk model.
The receipt checks each reclamation against the table's sort span,
the byte and file inventories, and the empty private tree. The
stand-in now records checkpoint mode and refuses a mode change on
reentry. This marker belongs to the experiment, outside production
release state. Always start a new run for a new configuration.

```sh
python "$lab/retention.py"
python "$lab/restart_case.py" "$root/cache" "$root/retire-restart" "$d/raw/p1-base-7.json.gz" --retire
```

This third exit interrupts the first verified table's cleanup after
one file. Require all remaining private files to be retired during
recovery and every published path and byte to match.

## Uplink use

After both replay series, point the service analysis at their common
parent. The subdirectories must be named replay and fine.

```sh
python "$lab/service.py" "$d" > "$root/service.csv"
python "$lab/service.py" "$d" --svg > "$root/service.svg"
```

Each row's lead, group service, publication service, intervening gaps and
tail add up to observed wall. The clock is anchored at the first data
request. Group and commit reservations exclude the card calls. A service
gap can include compute, non-data activity and scheduling overhead.
The chart requires all six pairs at 7 MB/s.

```sh
python "$lab/handoff.py" "$root/handoff" --cache "$root/cache"
python "$lab/handoff.py" "$root/handoff" > "$root/handoff/runs.csv" 2> "$root/handoff/intervals.json"
```

This compares the retained and retired private checkpoints, with three
pairs (h1–h3) at actual sample sizes, one original-order diagnostic,
and three individual fine replays (f1). Both private arms move the same
publication bytes. The end-of-run work tree count is sampled after the
timed stages and includes the local stand-in.

The optional `python "$lab/evidence.py"` verifies all six byte vectors
against the original benchmark object if the local clone already has
bench-results at f971eace. It disables git lazy fetching. The checked-in
reconstruction includes SHA-256 of the two distinct source records.
The standard archive tests need only the files in this checkout.
