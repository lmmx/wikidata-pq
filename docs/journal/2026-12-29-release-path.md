# 2026-12-29 · Which bytes need to travel?

Starting at d5caf136 (#267 and #268). Offline experiments only, no change to the
release default, no new remote API, no promotion. [Records](2026-12-29-release-path/).

## Paired checkpoint · 16:05 UTC

**The roughly 35% reduction repeated under imposed 7 MB/s release
traffic.** With 60 closes the paired reductions were 34.8%, 36.4%
and 36.5%. Geometric reduction 35.9% (95% interval 33.4–38.3%).
Compare the earlier six-close 36.4%. This is elapsed time on a real
offline pipeline under a synthetic traffic budget. No live release
or fast-link improvement established. The unscaled 7 MB/s sample
does not establish a wall improvement either.

[All 16 paired runs](2026-12-29-release-path/fine/runs.csv) ·
[Intervals](2026-12-29-release-path/fine/intervals.json) ·
[Calls and checks](2026-12-29-release-path/fine/raw/) ·
[26 passing tests](2026-12-29-release-path/tests.txt).
At 60 MB/s the single pair was 311.37 to 311.55 s, at 120 it was
282.17 to 293.89 s. The three 30 MB/s pairs were neutral. All sixteen
match both stock digests, both completion markers and the publication
inventory. No changed placement. The checks for verified data,
corruption, restart, guarded deletion and idempotent cleanup remain.

**Paused at the paired boundary.** Measured code a4bd9f8. No jobs
remain running or scheduled. The first unpaired keep diagnostic was
stopped and excluded. The other three fine diagnostics, physical pipe
campaign, additional kill-marker matrix and real table-retirement runs
have no result here. Their protocols below are plans. The retained
candidate passed real process recovery and the lean screen verified
cleanup. Per-table retirement has unit checks and a disk model only.
No production change or deployment. Resume from a fresh work directory
with the cached mix and [instructions](../../bench/full/pathlab/README.md).

## Current State

**Keep the published format. Avoid transmitting the intermediate groups.**
The leading offline candidate (both) stores verified groups privately, orders
main claims last and scholarly claims first, and allows 64 GB outstanding
between writers. Private storage alone (local) gets most of the benefit,
with the original order and 32 GB gate. No production or CI default changes.

| Clock at 7 MB/s | Base | Both | Interpretation |
|---|---:|---:|---|
| [Local sample](2026-12-29-release-path/runs.csv), six pairs | 162.5 s | 155.8 s | 95% interval includes parity |
| [Release traffic, 6 groups](2026-12-29-release-path/replay/runs.csv), three pairs | 665.8 s | 423.4 s | 36% shorter under synthetic load |
| [Release traffic, 60 groups](2026-12-29-release-path/fine/raw/), three pairs | 698.8 s | 447.9 s | 36% shorter, 47% higher peak tree RSS |
| [Release model](2026-12-29-release-path/grid.csv), six CI inputs | 10h08 | 7h06 | estimated 3h02 saved, no live measurement |

These clocks answer different questions. The small run is dominated by
compute. The two replays block on one shared uplink, with different group
counts and different compute timing. The release model assumes
a steady download, evenly spaced groups and a single writer. None includes
live request overhead, real deduplication or promotion. The published files
and normal validation paths stay unchanged in every primary run.

**Decision.** Advance only to opt-in qualification on a host with adequate
scratch and a plan for local storage failure. Budget for the upper disk
scenario plus overhead. The existing release process remains appropriate
where remote recovery matters. A real deployment still needs a durable mode
marker, disk admission checks, a recovery procedure if the private tree is
lost, and release-shaped CI evidence. No automatic switch mid-release.
[Reproduce](../../bench/full/pathlab/README.md) or run the [archive checks](../../bench/full/pathlab/test_archive.py)
against the checked-in evidence without a dump.

![Where the simulated uplink spent time across all six 7 MB/s pairs](2026-12-29-release-path/service.svg)

## Before timing

The six after jobs in [#268](2026-12-28-group-merger-on-ci.md) put the download
(103.49 GB / 14.5 decimal MB/s) ahead of the split and both pipelines. The two
sets close groups concurrently. After numbering, main gets the link first.
Main finalise can start as soon as main finishes. Scholar finalise waits on
its own groups and main's writer. Committers overlap subsequent writes,
but the claims and both label dependencies constrain the final two builds.
See Justfile overlap-release, push/turn.py, main.finalise, cross_run.py and
bench/overlap.py. Promotion reuses the branch's content and is outside this clock.

Try independently, then in combination

1. Keep verified groups for compaction (existing option). Saves the return trip
   but still competes for the uplink. Control for the cost of local retention.
2. Substitute private disk checkpoints for build-branch group objects. Keep
   the exact merged files, verify against the staged manifest, recover by
   path and hash, send only final files. Budget disk and distinguish machine loss.
3. Change the order that finished output reaches the shared link. Test the
   existing claims-last switch, then try to fill the gap before claims finish.
4. Quantify exact content reuse separately. Never credit a hit without matching
   content. See also the October journals on Xet, incremental, preupload,
   progressive finalise and link bytes.

Require identical final path/content digest, both done markers and the normal
production checks. Use a cached real bz2 sample, both sets following split,
through all three finalise runs and restart tail. Charge shared 7/30/60/120
MB/s upload, 75 MB/s return and compare unpaced. Keep the model separate.
Screen first, then repeat paired runs in alternating order. Aim for at least
15 minutes modelled at 7 MB/s and check fast-link reversals, CPU and space.
No inference of live service throughput or CI qualification.

## Replaying the release

[model.py](../../bench/full/pathlab/model.py) consumes #268's six after rows
and [link.json](2026-12-29-release-path/link.json), the common finalise_link_bytes
of all six after jobs in bench-results at f971eace, runs/quick/4b0ce7d173058587b3a41c2dd34551ae13ee011c.json.
That is a separate master campaign. Use its identical byte inputs only.
The [24 reconstructed baseline walls](2026-12-29-release-path/reconstruction.json)
agree with the archived model to within 0.58 seconds (rounded inputs).
The [input check](../../bench/full/pathlab/evidence.py) reads the local
[benchmark object](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/runs/quick/4b0ce7d173058587b3a41c2dd34551ae13ee011c.json)
and requires parity and the identical byte vector in every job.
Run model.py with Python to reproduce [grid.csv](2026-12-29-release-path/grid.csv).

Model seconds, means across jobs. Positions 0 and 5 mean claims first and last.
The gate is the other set's outstanding GB. The writer's own bound stays 64 GB.

| Group store | Main / scholar | Gate | 7 | 30 | 60 | 120 MB/s |
|---|---|---:|---:|---:|---:|---:|
| Remote | 0 / 0 | 32 | 36477 | 17582 | 16151 | 15887 |
| Remote | 0 / 0 | 64 | 35322 | 17114 | 16148 | 15887 |
| Remote plus local | 0 / 0 | 32 | 35854 | 16384 | 14769 | 14288 |
| Disk only | 0 / 0 | 32 | 28037 | 16384 | 14769 | 14288 |
| Disk only | 0 / 0 | 64 | 27504 | 15671 | 14706 | 14288 |
| Disk only | 5 / 0 | 32 | 28722 | 17037 | 15405 | 14654 |
| Disk only | 5 / 5 | 64 | 25718 | 15999 | 15122 | 14683 |
| Disk only | 5 / 0 | 64 | 25568 | 15671 | 14706 | 14288 |

The 216 schedules share the CI assumptions. Group uploads total 121.5 GB,
published 124.7 GB, scaled separately by set from 44.7 and 49.5 GB of sources.
Return at 75 MB/s. Split and pipeline CPU unchanged, no disk penalty yet.
At 7 MB/s the baseline main writer starts at 12272 s with the link busy to
17481 s. Removing the group trip starts it at 7137 s but leaves the link idle
during claims. Put smaller main tables first and the scholar claims first
to start sending sooner without delaying the dependent builds. At 32 GB the
main claims commit instead stalls the scholar writer. Reject changing order
alone. Gate expansion costs disk, and the FIFO model approximates two
committers, their in-order completion, refs and synchronous waits.

## Controlled sink

[Case driver](../../bench/full/pathlab/case.py) uses bench/full's local-only
overlap run with a shared per-direction reservation clock across all processes
and threads. Every call including card scaffolding waits for its logical bytes
before returning. The stand-in links files before acknowledgement, with no
readiness signal until return. This times the actual wait and downstream
dependencies, with emulated bandwidth, no network stack, retries, dedup,
fixed request overhead or promotion. A zero rate disables both waits.
Ignore bench/full's standard per-GB predictions for these experiments.
The receipt checks the event intervals, bytes, digest, no group leaks and both
finalise markers. The monitor now falls back to PPids where Linux omits
/proc/.../children (otherwise only the wrappers count).

A private checkpoint tree takes the group's existing folder and verification
operations. No group file enters the publication tree. The restore checks
paths, size and SHA against verified ledgers including on restart at rewrite.
Keep the checkpoints through completion. These are hard links on the same
disk and do not protect against losing the machine. The experiment does
not provide a migration between transport modes. Use a fresh work tree per
arm, as case.py does.

[Input](2026-12-29-release-path/source.json) was cached with bench/full/splice.py
on the public Wikimedia dump, 16 × 6 MB, 76,690 entities (43,244 main).
Custom cache decode verified with bzip2 -dc. A pilot with final card generation
failed as expected for a sample missing Q5 and Q42. Use the normal scaled
no-cards path in every arm, retaining all seven data tables per set.

## First screen and independent review

[Pilots](2026-12-29-release-path/pilots/) at 7 MB/s, actual wall in seconds.
Base 110.59, disk with asymmetric order 113.11. Same published SHA and
same digest over the entire branch content. Logical outbound 205,595,457
to 101,519,571 bytes and return 104,075,886 to zero. No wall win in this
pair. The pilot base ran with the uncommitted sink before ad920f0 and
before the monitor fallback, so discard its RSS. The candidate ran at
ad920f0 with a redundant restore hash. Exclude these pilots from inference.

An independent evidence review reproduced the model using #267's byte
vectors, identified the gate/order interaction, and recommended stress
testing disk and Xet. An independent code review of ad920f0 found that a
file missing *before* verification could be omitted from both the observed
and recorded inventories. Now require equality to the merge record too.
Check restored SHA once at the entrance to rewrite, including on restart
from downloaded. Reject damage without advancing the ledger. Missing
private bytes require restoration from backup or a fresh run from the
cached dump. [Fault test](2026-12-29-release-path/restart.txt).

The review also caught a same-inode retry leaving a .part, missing private
hash costs in the normal stand-in summary and an arm identification gap.
Receipts include the private log totals, actual order from spans, gate and
store checks. The config snapshot is before the per-set order override.
No CPU overhead is subtracted. Only fresh runs after the pilots write case.json.

## Spend the idle uplink on a smaller checkpoint

The scholar claims groups alone are 49.89 GB. At 7 MB/s, 30 pushes at
even intervals from the split finish a few minutes after the split ends.
Keep the other groups locally (71.64 GB), allow the main writer to begin
as soon as the split ends and download those scholar claims at their
turn. The extra download fits under main's commits at 7, at a cost of
665 seconds at 30 and up. This is the spill arm. Reserve the whole
scholar claims download when budgeting the peak during finalise. This
saves checkpoint space before then, not necessarily peak disk.

[Stress runs](2026-12-29-release-path/stress.csv) from
[sensitivity.py](../../bench/full/pathlab/sensitivity.py) compare against the
matching baseline, including any credit for reuse. The October profile uses
[the Xet journal](2026-10-26-xet-dedup.md)'s clustered percentages by table
(0 where unknown), a sensitivity only. No group hits assumed. 50% uniform
publication hits is a stronger hypothetical. The disk stress charges an
extra serialized cold read of every local group for validation. 0 denotes
no extra elapsed cost. At 75 MB/s it erases essentially all the fast-link
win, while leaving over 10,000 s at 7. No disk bandwidth assumed guaranteed.

The gate is a cliff near the estimated 39.99 GB main claims. Do not tune to
40 GB. Even 64 GB could bind on a bigger release. Reuse changes the wire
clock only, never the outstanding physical bytes. The model charges the
entire outstanding group queue before any final sends, a simplification.

## Qualification plan

Freeze the two primary arms before qualification. Six fresh paired end-to-end
rounds at 7 MB/s, alternating AB and BA. Report the paired geometric wall
ratio and t interval on paired log ratios (5 df), including every round.
One pair each unpaced and at 30, 60 and 120 is diagnostic. Screen spill
separately at 7. All use actual sample byte counts. Reproduce the order
with [campaign.py](../../bench/full/pathlab/campaign.py). Reject on any mismatch
of dump SHA, counts, Parquet path/hash digest or whole build-branch digest.
No scaling of the observed durations to release size.

## Can the sorted artifacts reuse the group's bytes?

[reuse.py](../../bench/full/pathlab/reuse.py) over the first disk arm's preserved
private and public trees. [Counts](2026-12-29-release-path/reuse.json) from
2,367 group files against 1,388 final Parquets. Even granting a perfect
global index and arbitrary rearrangement, **zero final file bytes and zero
complete compressed column-chunk bytes matched**. The second test uses the
dictionary offset (otherwise the first data page) and total compressed size
from the footer, SHA over the actual extent, ignoring surrounding metadata.
Reject reusing the existing group uploads by file copy or compressed column
assembly on this evidence. Does not test smaller page fragments or reuse
across consecutive releases. No credit for a second run on identical input.

Follow-up independent review accepted 0cdb34b for offline qualification,
confirmed the two pilot digests and found that spill also rehashes downloaded
scholar claims. The cold-read stress now includes that pass. At 75 MB/s
extra reads, spill loses about 11 minutes at 60 and 120. Treat it as a
slow-uplink storage trade-off only. Receipts now appear by atomic rename.
After a failed case, move the failed output directory aside before restarting
the campaign with the same arguments. Never mix modes on a work tree.

## How much more is available?

[Event traces and bounds](2026-12-29-release-path/bounds.jsonl.gz) from
[bounds.py](../../bench/full/pathlab/bounds.py). Take the maximum of three
necessary durations within this model.

* All group and final wire bytes divided by upload rate, even starting at t=0.
* Ready time (split and pipeline complete) plus final wire bytes divided by
  upload rate. The current writer needs all sources before starting.
* Ready time plus the single writer's finalise work and both label builds.

At 7 MB/s and zero reuse, keeping every upload imposes 35,170 s of service.
Even perfect overlap could save only 1,307 s (3.6%) against the archived
36,477 s. Without groups the floor is 24,945 s. The best schedule has
623 s left above it. At 30, 60 and 120 the writer floor averages 14,245 s,
leaving 1,426, 460 and 43 seconds. These are conditional bounds. Earlier
verified output, fewer bytes, another writer or a different estimate of
local work changes them.

Disk is the main cost. Apply the October cross-run working-set rules at each
writer start, adding the dump and private groups still retained. Charge
the peak of the active sort at its start even if a pending commit will
finish during it. Bracket the compaction sources as linked wherever possible
or all copied. These are scenario estimates, excluding audits and incidental
scratch, not disk guarantees. At 7 MB/s, maxima over six jobs in decimal GB

| baseline | disk, original order/gate | asymmetric disk | spill |
|---:|---:|---:|---:|
| 290 | 344–412 | 383–479 | 383–429 |

The spill saving can vanish when claims link. A machine with 300 GB free
cannot count on these candidates fitting. Keep the default there. The fake
remote is on the same filesystem, so sample scratch alone cannot price this.

## Trading overlap for a smaller machine

Screen a separate lean arm after qualification. Checkpoint only main.
Send all 63.23 GB of scholarly groups on the shared link. Restore serial
finalise runs (including the existing early main run). After that first
run returns successfully and joins its committers, reclaim the main
private checkpoints with a per-table sort-done guard. This is after
verification and before scholar finalise. Re-entry tolerates already
removed files. Nothing is removed from the fake remote branch.

Model with the same 30 evenly spaced scholarly closes and no cross-run
overlap. Mean wall 31,508 / 17,822 / 15,758 / 15,171 seconds. Disk scenarios
at 7 come down to 272–282 GB. The hoped-for reduction at 7 is 83 minutes.
Reject as a universal default, especially at 30 where disabling overlap
costs about four minutes overall. A full serialized read of the main
checkpoints, or bursts rather than uniform closes, could cost more.
The fault test now exercises refusal before done and idempotent reclamation.

The lean review accepted the candidate for offline tests, with two
follow-ups. Reclamation now preflights every table and path before the first
unlink, refuses directory aliases and has tests for late-table refusal and
symlinked parents. Receipts require the checkpoint tree and per-repo
reclamation counts with timestamps before scholar's first compaction.
[Reproduction](../../bench/full/pathlab/README.md) covers all arms.

## Measured screen, 7 MB/s

[Raw calls and stages](2026-12-29-release-path/screen/) in execution order
below. One pass per arm. The first row repeats the candidate pilot.
Implementation work continued during the screen (see code.describe in
each receipt, including dirty trees). No speed ranking from these samples.
Every input, row count and final digest agrees. RSS is the sampled process
tree sum and can double-count shared pages.

| Arm | Wall s | CPU s | Up MB | Down MB | Peak RSS MB |
|---|---:|---:|---:|---:|---:|
| both | 113.11 | 251.3 | 101.52 | 0 | 5696 |
| base | 147.94 | 303.4 | 205.60 | 104.08 | 5729 |
| local | 133.16 | 292.5 | 101.52 | 0 | 5678 |
| keep | 127.01 | 267.0 | 205.60 | 0 | 5670 |
| order | 147.55 | 304.3 | 205.60 | 104.08 | 5710 |
| last | 153.83 | 317.5 | 101.52 | 0 | 6415 |

Reject the symmetric last order on present evidence. The model pays for
scholar claims just before the dependent build, and the sample shows no
reason to prefer it. Keep-only leaves the uplink service floor intact.

## Paired 7 MB/s result, unscaled local bytes

[Raw receipts](2026-12-29-release-path/raw/) for all 12 runs on clean
d8b6718 (p1–p6) and the preceding spill case on 9a02750. Four-core
quota, Linux, 16 GiB memory limit, three finalise workers with 9 GB
budget, 16 MB group close target. Split 76,690 entities in eight chunks,
two main and four scholar groups. No change in the final branch digest.
All six pairs included. Means and paired candidate/base geometric ratio,
two-sided 95% t interval over six log ratios.

| Measured | Base | Both | Ratio [95%] |
|---|---:|---:|---:|
| Wall s | 162.52 | 155.75 | 0.962 [0.892, 1.038] |
| CPU s | 325.7 | 336.9 | 1.039 [0.950, 1.135] |
| Peak tree RSS MB | 5698 | 5711 | 1.002 [0.995, 1.010] |
| Peak work tree MB | 279.7 | 330.5 | 1.182 [1.163, 1.200] |

The measured disk increase clears noise. Wall and CPU do not. Scheduled
uplink service falls from 29.37 s to 14.50 s, return from 1.39 s to zero.
Actual finalise starts at 36.8 vs 33.9 s on average and runs for 113.4
vs 110.6 s. The sample spends most of its time doing local work. The
baseline group transmission needs only 14.87 s against 26.8 s of split.
The release model needs 17,362 s against 7,137 s of download and split.
The two workloads have different bottlenecks. The spill case took 136.47 s,
295.3 CPU s and moved 155,329,926 bytes up, 53,810,355 down.

## Faster-link diagnostics

[All runs](2026-12-29-release-path/runs.csv) and [intervals for the six
pairs](2026-12-29-release-path/intervals.json). Single diagnostic pairs,
same checks as above. All 21 qualification cases agree on both digests.

| Up MB/s | Base wall s | Both wall s | Base CPU s | Both CPU s |
|---|---:|---:|---:|---:|
| Unpaced | 162.59 | 154.94 | 332.3 | 329.3 |
| 30 | 243.71 | 274.55 | 476.9 | 575.9 |
| 60 | 163.43 | 185.52 | 366.8 | 405.2 |
| 120 | 153.49 | 161.00 | 327.3 | 350.8 |

All three faster paced samples are slower for the candidate. CPU cost
also rose. At 30 the split alone (same code) took 32.6 vs 55.6 seconds.
One pair and variable host load cannot separate systematic costs from
noise. Nominal service saved at 30 is only 4.86 seconds including return.
No fast-link wall improvement established.

[Lean](2026-12-29-release-path/screen/s-lean-7.json.gz) passed. Its 1,950
private files (37,664,952 bytes) were retired by 63.47 s, before scholar
compaction at 73.55 s. Wall 148.92 s, CPU 316.6 s, peak work tree 277.2 MB,
167.93 MB sent, 66.41 MB received. Same two digests. Single screen only.

## Release-load replay protocol

Re-run base and both through the actual offline pipeline with synthetic
link service. Three pairs at 7 MB/s (AB, BA, AB), one at 30 (BA).
Freeze the release clock at 64 model seconds per local second, approximating
7,100 seconds of finalise work over the paired sample's roughly 110.
Use [p1-base-7](2026-12-29-release-path/raw/p1-base-7.json.gz) to distribute
the model's per-repo service by actual bytes, matching both private and
remote totals. Gate on release-sized pending bytes. Measure the actual
gates and the time to first group and first commit. Use a locally paced
growing source with SHA-checked completion. See [reproduction](../../bench/full/pathlab/README.md).

The independent clock review verified the 7 MB/s budgets, in seconds
(111.52 source, 271.28 groups, 278.25 publication, 25.32 return). It
identified two major limits. Six sample groups are coarser than sixty
release groups, delaying the first send. Local compute and polling have
their own timing and skew. Do not extrapolate this wall to a release.
The review also caught a hybrid-arm accounting gap and recommended
verifying the emitted gauge sizes and profile identity, now checked.

## Measured wall under simulated release traffic

[Replay receipts](2026-12-29-release-path/replay/raw/) from b4132a0.
The same 76,690 entities, all checks, both digests and seven tables a
set. No live transfers. The same publication service (278.25 s), with
271.28 s of groups and 25.32 s of return removed. At 7 MB/s

| Pair | Base s | Both s | Base gate wait s | Base last group ack s |
|---|---:|---:|---:|---:|
| 1 | 635.77 | 421.53 | 87.12 | 322.26 |
| 2 (BA) | 681.80 | 421.39 | 0.01 | 424.52 |
| 3 | 679.79 | 427.35 | 0.01 | 424.61 |

Mean wall 665.79 to 423.42 s. Paired ratio 0.636 [0.581, 0.697],
t on log ratios, only three pairs. CPU means 329.9 to 320.4 s,
peak tree RSS 6.20 to 8.03 GB, peak work 288.7 to 332.8 MB.
In the first baseline the scholar writer waits for the 32 GB gate to
clear. In the other two, main commits get ahead of scholar's last group
on the link. Scholar has to wait for that group's acknowledgement instead.
Main can start finalise by 119 s in the first candidate against 261 s on
the baseline. Most of the gain comes from removing group contention.
The first baseline group here starts near 50 s, versus under 2 s on an evenly
spaced 60-group replay at this clock. This alone makes the measured
percentage unsuitable as a release forecast.

## Which intervention moved the replay?

Additional single-case diagnostics at 7 on the identical profile. Hold
group storage private while changing just the gate (local to wide), then
just main order (wide to both). Compare order plus gate without private
storage (order), the mixed store (spill), and the smaller scratch design
(lean). Preserve the original three pairs as the only inferential replay.

[Observed schedule](2026-12-29-release-path/replay/runs.csv) and
[paired intervals](2026-12-29-release-path/replay/intervals.json).
At 7, local alone took 438.14 s. Widening the gate removed 78.15 s of
waiting and took 443.63 s overall. A wait can hide under sends. Order
plus gate with remote groups took 611.02 s. Spill took 457.05 s and
lean 591.99 s. These are single diagnostics. The model's marginal savings
in the order private groups, wider gate, main claims last are 8,440, 533
and 1,936 seconds. Only the first shows a large gain by itself in both
the replay and model. No independent gate benefit established.

An independent audit reproduced the ratios and byte conservation on the
21 qualification and first 12 replay records. The base uplink at 7 averages
49.68 s before the first group, 549.53 s of group and final service,
52.49 s of gaps and 14.09 s of tail. The combined arm averages 128.72 s before first
final send, 278.25 s of service, 0.77 s of gaps and 15.69 s of tail.
This absorbs initial card calls into the pre-send period.
The single 30 replay was 304.41 to 255.69 s, opposite the sample pair.
The 7 replay peak RSS ratio is 1.30 [0.93, 1.83], work tree 1.153
[1.151, 1.155]. CPU ratio 0.968 [0.659, 1.421]. No resource neutrality claim.
Both claims keys fit in memory here, so check the bucket path separately.

## Multipart parity protocol

Separate unpaced run per arm with identical smaller thresholds in the offline
sort planner to force claims bucketing and packing. Require both claims sorts
through buckets, multiple parts per set, identical Parquet and branch digests
between arms, then compare Arrow batches including schema metadata in order
against the ordinary p1 base across differing file boundaries. No changes to
the actual candidate layout or performance estimates.

## Restart protocol

Exercise the private candidate on the cached sample in an independent
scratch tree. Interrupt main processing immediately after pushed and
main finalise immediately after downloaded, each via process exit 91.
Check the actual ledger transition before continuing. Require the same
published Parquet inventory and digest as the uninterrupted base and both
done markers after re-entry. This targets the two transitions where
private groups replace the build branch. It does not simulate power loss.

[Multipart results](2026-12-29-release-path/buckets/check.json) passed.
The two bucketed arms have the same complete branch digest and the same
Parquet digest beginning with c8da5ac8. Main claims sorted through seven buckets with
130,094 rows spilled and packed four parts. Scholar claims used 18 buckets,
613,956 rows spilled, six parts. The streamed comparison with p1 base
covered 1,388 keys, 14 tables and 4,409,577 rows. All equal in order,
schema metadata included. The layout differs by design only in this
test. See [base](2026-12-29-release-path/buckets/base.json.gz),
[both](2026-12-29-release-path/buckets/both.json.gz) and
[execution paths](2026-12-29-release-path/buckets/paths.txt).

## Untouched master cross-check

[Stock run](2026-12-29-release-path/stock.json) from an independent clean
worktree at d5caf136, using its original bench/full harness with the
same cached custom file, group size, workers and no-cards configuration.
No pathlab hooks. The split and publication inventories, Parquet path
and content digest (84bed6c7…) and a separate SHA-256 over every final
branch path and file hash (eb4d46d0…) agree with p1 base and both.
This checks against a shared harness regression. Ignore the stock tree
RSS here because the kernel has no children file.

## Finer group release protocol

The six coarse groups delay the first send, an important possible source
of bias at 7. Repeat the release traffic experiment with the *same* cached
entities and 2,557 entities per split chunk (30 splits), closing each
non-empty set part separately. This changes an offline fixture parameter.
The production split stays at 10,000. Require a new unpaced reference
because extra group files change the actual byte weights. Recalibrate
service from its measured calls to the same release totals. Use the same
64 clock, source, gate, scheduler, verification and publication settings.
Check both set ledgers and compare publication against stock before
trusting any results. Keep this series separate from the six-group pairs.

Strengthen the real process restart check to require the complete build
branch digest too, using the same independent file walk as in timing runs.

Freeze three alternating base/both pairs at 7 and three at 30.
One pair each at 60 and 120 and single keep, local, wide and order
diagnostics at 7. Use t intervals on paired log ratios at 7 and 30
only. Retain the original clocks and all runs including reversals.
This is a sensitivity to group cadence and skew. It cannot make the
local compute, service latency, or filesystem resemble full scale.

The independent protocol review verified split sizing, alternating order
and paired estimates using distinct test ratios for each rate. It also
identified the need for an explicit calibration guard. Reject a paced or
already profiled fine reference, missing set parts, incorrect entity
counts or any publication difference from the clean stock receipt.

## Process recovery result

[Real-data checkpoint recovery](2026-12-29-release-path/recovery.json)
passed. The first main group (0–3) resumed from pushed. Main labels
resumed from downloaded. The full three-run command then succeeded
twice, with both done markers, no changed placements and both stock
digests. The killed processes returned 91 at the two intended ledger
rows. The measurements above never include these artificial exits.

## Synthetic restart test race

[Stock keep and push checks](2026-12-29-release-path/stock-suites.txt)
passed. The stock synthetic restart test stalled on its first partition
kill. Stopping the stranded worker allowed all 15 cases to resume with
identical digests, but a [separate retry](2026-12-29-release-path/stock-wait.txt)
of the first case timed out at 95 seconds. The worker for chunk 1 exits
by design. The other worker can finish 0 and 2 and begin 3 before the
parent observes that exit. The test makes chunk 3 wait for group 0–2
to close while the real pool drains workers before raising. The group
cannot close until recovery. Remove just the fixture wait in the
deliberate first-group worker kill. Retain it on the rerun and in
every other scenario. Production pool and all digest and state
requirements unchanged. This affects no timed case.

## Can smaller fragments be reused?

[Chunk inventory](2026-12-29-release-path/fragments.json) on the actual
p1-both groups and publication, then the forced multipart publication.
[fragments.py](../../bench/full/pathlab/fragments.py) cuts each file
using the existing [Xet v1.6.0 port](2026-10-26-xet-dedup.md). Compare
length and SHA-256 of every resulting chunk, granting perfect knowledge
across all repos and ignoring range restrictions. No Xet client calls.

* Zero of 101,461,882 final bytes matched the 3,875 group chunks, even
  at these smaller boundaries. Uploading the groups gave no head start
  on the final transfer for this sample.
* Within each collection, ideal repeated bytes after first occurrence
  were 2,006,454 group and 3,672,576 final. These are separate ceilings,
  without any previous release, and the real client may achieve less.
* With the same ordered values and a different part layout, 30,046,647
  of 102,250,001 multipart bytes matched the original publication.
  For claims, 7.92 of 30.91 MB main and 5.36 of 54.57 MB scholar.
  The remaining tables account for 16.77 MB of the matches. Even an
  unchanged input does not preserve most claims chunks across this
  layout change. Do not vary part boundaries to chase a small gain
  without measuring the next release too.

These are exact file-fragment comparisons on one sample. They give no
estimate of cross-week hits. The model's reuse scenarios remain separate.

## Finer group calibration

[Unpaced pilot](2026-12-29-release-path/fine/pilot.json.gz) and
[service weights](2026-12-29-release-path/fine/clock.json). All 30
parts nonempty per set. Main 43,244 rows, scholar 33,446. Both final
digests agree with stock. There were 330 nonempty group upload calls
and 16,082 group files totalling 117,134,734 bytes (the original
six groups had 2,367 files and 104,075,886 bytes). Publication stayed
at 101,461,882 Parquet bytes plus 57,689 scaffolding. This is direct
evidence that extra fragmentation has a cost. The group service budget
for a replay is held constant despite the additional fixture bytes.
The pilot used 419fdb9 with an uncommitted change to the separate
synthetic restart test. Recheck the weights from a fresh, frozen
checkout before using them. No pilot timing enters the paired results.

## Actual payload control

Add a separate physical I/O control. Every file that would have left the
machine goes through a bounded, local kernel pipe to an independent file
including the initial card. Returns go through a pipe too. Sender and
receiver SHA-256 must agree, receipts count the received bytes and files,
and every external placement must be a copy. No socket. Local checkpoint
operations stay on disk. A lock per direction covers the actual transfer,
including file writes and rename. Pace cumulative bytes from call start,
with no idle credit between calls. Extra disk and checksum costs count.
A short, overlong or damaged stream cannot replace the destination.

Pace the cached source at its own size divided by 14.5 MB/s, returns at
75 MB/s and outbound at the stated rate. This arm never uses the release
service profile or a scaled pending gauge. The actual 32/64 GB gate will
not bind at this sample size. It tests whether removing groups changes
wall when sending the actual bytes, including on a slower 1 MB/s (8 Mbit/s)
link. No inference of Hub latency, caching or service throughput.

[Full restart rerun](2026-12-29-release-path/stock-restart.txt) at
a26903f with the synthetic wait corrected. Reference and all 15
interruption points passed unattended. Each yielded the same 100 group
files, 41 published files, two group ranges and empty staging areas.

The independent receiver review confirmed actual byte movement and
recommended measuring the extra cost held under the whole-call lock.
Report busy time from start to acknowledgement and excess over the
imposed minimum separately by call kind. Include an I/O-only control
with no send or return cap. The source remains paced. The test suite
now injects a wrong digest across multiple files and checks that neither
destination changes. The restart fixture additionally checks for the
requested kill hook and occurrence in the child log, catching unrelated
failures that might also return nonzero. Require the first uninterrupted
child to succeed.

Freeze the [pipe plan](../../bench/full/pathlab/pipe_campaign.py)
before running it. Six alternating pairs each at 1 and 7 MB/s, three
each at 30 and uncapped. Paired log ratio intervals by rate, no pooling.
Every received stream must equal a logged call. Across runs compare
bytes, files and call counts by direction, repo and kind. Key completion
order can shift a few files between adjacent commits. The published
paths and bytes must match exactly throughout.

[Clean calibration](2026-12-29-release-path/fine/calibration.json.gz)
at a4bd9f8 reproduced both stock digests, both sets of 30 group ranges
and the pilot service vector exactly. The fine campaign runs in this
same detached checkout. The harness's automatic linear forecast is
inapplicable to this fixture, as in the other trials.

## Reduce disk at the table handoff

The ordinary compactor already installs a complete local copy. The sort
checks every size and SHA-256 against the compaction manifest and records
sourced before removing the compaction input. A restart at sourced
rechecks the files still needed. Try retiring that table's redundant
private checkpoint at this boundary. Rerun from the middle of removal.
No new hash substitute, no deletion of the dump, sort source, staged
data or publication, no claim about a lost drive.

[Disk scenarios](2026-12-29-release-path/retention.csv) from
[retention.py](../../bench/full/pathlab/retention.py). Charge the dump,
groups of all future private tables, active writer and previous backlogs
as before. A same-filesystem hard link from checkpoint to compaction
source is required. Count two copies for compaction even if it can link,
then the existing two (claims three) for the sort, with the verified
source included. Maxima across six jobs in decimal GB, before overhead.
Timing assumes the same service as the corresponding retained arm, with
no credit or debit for file removals.

| Policy at 7 MB/s | Retain to end | Release at sourced | Model wall |
|---|---:|---:|---:|
| Main last, scholar first, 64 GB | 383–479 | 371 | 7h06 |
| Both first, 32 GB | 344–412 | 305 | 7h47 |
| Spill scholar claims, main last, 32 GB | 344 | 285 | 8h10 |

Test the first two. The third would still depend on the remote
intermediate branch, its return and a narrower gate. Keep that row as
a model only. Scratch assumptions are estimates, never space guarantees.

The offline retire and retire-first arms now preflight each table at
the existing sort handoff. The sink pins the private store and retirement
option in its own tree. It rejects changes on resume. Normal receipts
require two link placements per group file (private and compaction
source), exact per-table counts, sort span containment, and no remaining
private Parquets. The recovery test adds a third process exit after
one unlink, checking sourced and the count left on disk. This is an
offline mode marker only. Production still needs its own admission
and recovery path.

Reconcile the uplink from recorded events with [service.py](../../bench/full/pathlab/service.py).
The data service intervals are monotonic within a run. Partition wall
into lead, group sends, final sends, gaps and tail. This avoids adding
overlapping waits across processes. Use all three pairs per cadence for
the visual comparison, including the slowest cases.

Independent review accepted 56912fb for offline tests. The compacted
copy is checked before sourced and any unfinished sort keys are checked
again on reentry. Even when it is linked to a private file, removing
that private name leaves the compacted copy. The receipts now match
every private placement to a restoration by inode, size and modification
timestamp. Recovery checks both inventories and markers after each
successful finalisation, so a second pass cannot mask an incomplete first
pass. Ledger appends and the mode marker make no power-loss guarantee.

## Handoff qualification plan

Single intervention on the combined private arm. Three alternating
pairs at the original 7 MB/s sample cadence, both versus retire.
One retire-first diagnostic. Then one fine 7 replay each for both,
retire and retire-first. Include wall, CPU, sampled peak and a separate
walk of allocated bytes at the end outside the clock. The latter
includes the local sink and counts each linked inode once. Removal of
a private file name alone does not measure space released. Reject if
a private file survives the retire arms or any stock data differs.

## First 60-group dependency trace

The finer first pair at 7 shifts the first group send from 49.55 s
(coarse first base) to 16.0 s, still later than the uniform model.
Master starts its main finalise at 231.1 s and waits until 450.5 s
for the scholar run to finish. The combined private arm gets there at
125.7 s for both. Baseline data service gaps total 96.8 s, compared
to 0.4 s with private groups. Wall was 675.50 versus 440.64 s and
CPU was 432.8 versus 485.9 s. Both digests agree. Hold the conclusion
until the alternating pairs are complete. See [first base](2026-12-29-release-path/fine/raw/r1-base-7.json.gz)
and [first combined](2026-12-29-release-path/fine/raw/r1-both-7.json.gz).

## All three 60-group pairs at 7 MB/s

[Measured dependencies](2026-12-29-release-path/fine/raw/) with
identical link totals to the six-group replay. Coarse and fine are
separate experiments. Three pairs each, same order, all data files
and branch files byte-identical to stock.

| Metric | Base | Both | Paired ratio [95%] |
|---|---:|---:|---:|
| Wall s | 698.78 | 447.85 | 0.641 [0.617, 0.666] |
| CPU s | 454.0 | 481.2 | 1.059 [0.890, 1.260] |
| Peak tree RSS MB | 5,502 | 8,103 | 1.473 [1.460, 1.486] |
| Peak work tree MB | 381.2 | 458.7 | 1.203 [1.201, 1.206] |

Starting sends earlier did not remove the observed 7 MB/s gain.
The base link averaged 17.23 s of lead, 549.53 s of service,
116.28 s in gaps and 15.74 s of tail. The largest gaps were
65.6, 101.3 and 98.1 s from the end of scholar group service to
the next publication. Scholar claims sorting ends just before that
send in each trace. The cross-run gate itself cost under 0.04 s each.
The combined link averaged 147.05 s of lead, 278.25 s service,
6.38 s of gaps and 16.18 s of tail. This is measured evidence for
removing the round trip, with material memory and disk costs.
The three combined runs saw 16–18% machine steal versus 10–12%
in baseline. Do not infer a stable CPU cost from these few pairs.
No scaling of measured wall to a release.

## Check the apparent 30 MB/s gain

The single coarse replay had looked favourable at 30. Three fine pairs
(BA, AB, BA) fail to establish any wall advantage. The preceding actual
sample pair also lost. [All the paired calls](2026-12-29-release-path/fine/raw/).

| At 30 | Base | Both | Paired ratio [95%] |
|---|---:|---:|---:|
| Wall s | 334.72 | 334.07 | 0.999 [0.897, 1.112] |
| CPU s | 450.4 | 462.4 | 1.025 [0.778, 1.350] |
| Peak tree RSS MB | 5,506 | 5,606 | 1.018 [0.939, 1.103] |
| Peak work tree MB | 375.0 | 457.6 | 1.220 [1.197, 1.244] |

Groups need 63.30 s of service, below 111.52 s to supply the source.
Finalise started at 124.7–126.2 s in base and 120.6–122.5 s with both.
Little wall gained before finalise. The base uplink has 172.52 s in gaps
between data calls. Even the private arm has 110.93 s of gaps. Local
processing, file counts and scheduler differences can dominate. Baseline
and candidate gate waits were below 0.03 s per case. Do not use the
model's 30 MB/s estimate to justify deployment on a fast link.
