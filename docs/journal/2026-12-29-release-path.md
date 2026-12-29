# 2026-12-29 · Which bytes need to travel?

Starting at d5caf136 (#267 and #268). Offline experiments only, no change to the
release default, no new remote API, no promotion. [Records](2026-12-29-release-path/).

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
