# Evidence ledger

Paths below are relative to the review base. Python modules without a directory are under src/wikidata, tests under scripts unless otherwise stated. Each heading identifies the original surface. Each row records the claim or preserved distinction, finding and proposed change, then the discriminating evidence. An unchanged source digest gives provenance only. Of 45 page/file rows in the existing checksum blocks, 32 differ and 13 match (evidence/stamps.tsv). Several new modules had no row.

## Release entry points and publication

| ID and original | Decision for the draft | Evidence and boundary |
|---|---|---|
| R1 docs/index.md diagram, guide/release §3–4 | Replace mandatory extra route and serial seven-command account. Split ends in route. Distinguish default cross-run, serial opt-out, overlap and promotion. | Justfile recipes split-dump, route-release, overlap-release, release and pyproject.toml project.scripts. A successful overlap alone never invokes promote-release. |
| R2 guide/setup software, reference/config | Replace required lbzip2, add native build and activated environment. Separate minimums from locks. | reshape/Cargo.toml, reshape/Cargo.lock, reshape/pyproject.toml, dump.py:154–232, Justfile direct commands. pq-glue lock 0.4.0. A journal about 0.5.0 does not upgrade it. |
| R3 guide/release promotion, reference/hub | Retain per-set guard. Correct unconditional old tagging, atomicity and cleanup. | hub.py:23–106. A new repo with only README has no previous data. Release tag already present skips even branch removal. 1,001 operations require two commits. |
| R4 guide/release §§1–3, reference/dump §§Split, Route | Distinguish logical row and stored columns. Routing during split, part numbers local to set. Split flag precedes route, retry can short circuit. | dump.py:556–590,751–773,964–1051,1067–1220,1265–1334. checks/release.py interrupts there and reads real Parquet back. |
| R5 docs/index.md, reference/dump §Scholarly works | Preserve 43 classes, qualify the policy by the serialisation it recognises. A qualifier fails, a deprecated main statement qualifies, reordered object fields can miss. | scholarly.py:13–77, reshape/src/claims_arrow.rs:1240–1262,1509–1515,1901–1955. RawBuild guesses to allocate then checks matches. Text path counterexample in checks/release.py. |
| R6 guide/monitoring, reference/dump §Pull | Older manifests check sizes, current digests detect same-length edits. Avoid blanket guarantees about restart. | dump.py:1434–1480, scripts/test_split_damage.py, independent one-byte change in checks/release.py. |
| R7 guide/release step ordering | Keep separate success, handoff and publication. | cross_run.py:163–229, main.py:307–348, checks/release.py controlled processes and failure gate, no live concurrency claim from this fixture. |

## Split through group close

| ID and original | Decision for the draft | Evidence and boundary |
|---|---|---|
| P1 reference/dump §§Download, Split | Retain ordered ranges and md5. Separate a bad existing file from a failed partial, numeric Retry-After from a general retry, queue bound from RSS. Retire mirror and lbzip2 ETA as present advice. | dump.py:251–458,791–917,964–1051. Thread pool and zstd 3. reshape/src/bz2_py.rs:83–118. |
| P2 guide/tuning, reference/run | Six concurrent by default, 32 per worker, two per set for overlap. A direct pool call defaults to one per process. Replace unconditional start/cleanup guarantees. | config.py:162–218, pool.py:40–250, main.py:112–227, process.py:416–498, parallel.py:117–256. |
| P3 guide/tuning and performance worker example | Withdraw for a default built split. setup_trial omits files and trial patches unused functions. | scripts/bench_workers.py:42–57,122–144 vs main.py:176–193. checks/tables.py reproduces missing required file. |
| P4 reference/push §Group size and reference/config | Replace clamp/projection and four-digit width. Threshold counts source bytes including built table sizes, excludes index bytes. No disk guarantee. | dump.py:1353–1365, main.py:176–193, pool.py:40–55, push/groups.py:25–54. Check both helper count and real prefix callbacks in checks/release.py and tables.py. |
| P5 reference/process §§maps, links, claims, checks | Remove uniform DeepDiff, force_field_types for links, and all-tables-atomic account. Cover compiled placement, stored Avro, versioning, typed Null exception and coordinates. | process.py:102–214,276–365,426–498, claims_numeric.py:73–113, schema_evolution.py:106–195, release_schema.py:166–180,222–285. Applying additions to a changing base fails the order example. Fixed-base log succeeds (checks/tables.py). |
| P6 reference/partitioning and run §steps | Distinguish physical, statistical and indexed paths. Null item datatype survives. Empty label cell does not yield a published label. | main.py:414–488, partitioning/core.py:134–152,209–235, partitioning/fused.py:269–330, partitioning/claims.py:85–151. checks/tables.py reads both layouts and all seven populated group files independently. |
| P7 reference/push §Closing, files changed | Explain per-table paths and why an equality of file hashes alone cannot prove every source row survived. | push/core.py:88–172,258–388,410–525,540–678, handover.py, reshape/src/rowgroups.rs:691–1058. Compare the merge’s key/count check with verify_group’s enumeration of staged paths. upload_folder is called despite push_group docstring. |
| P8 reference/config and guide/tuning | Distinguish binary targets and decimal upload limits. Review all WIKIDATA names including non-config reads. | config.py, claims_build.py:415–438, dump.py:175–211,909–918, push/core.py:611–617, Justfile and reshape/src/bz2_py.rs. |

## Finalise, sorting and proofs

| ID and original | Decision for the draft | Evidence and boundary |
|---|---|---|
| F1 reference/finalise steps 1–7 | Separate scheduling, commit and on_done. Completion guard is ledger-based. Main may return successfully without finalise.done. | main.py:233–348, cross_run.py:52–229, sort_by_id.py:1610–1809. scripts/test_finalise_overlap.py covers failures against a stand-in. |
| F2 reference/compact §§Writing a key, Checks | Links for in-memory inputs, version-aware consecutive runs for larger keys, encoded-byte comparison on glue. Retain fingerprint only for dedup, no claim of certainty from hash sums. | compact.py:141–196,342–438,439–519,536–619,681–706. checks/sorting.py threshold and version cuts. |
| F3 reference/sort §§Keys | Replace physical size, one-eighth rule, per-id boundaries, spill-all and cheap rewrite. Threshold inclusive at 8 GiB, larger over 3/16, cell width 7 including Q (even cell’s own docstring gives an eight-character example). | sort_by_id.py:396–517,716–829,944–1017,1175–1335. Two codecs, eight requested buckets become seven on this sample. |
| F4 reference/sort §§Checks, Stages | Remove obsolete ranked and additive hash account. Separate exact checks and dependencies. FILE_RE filters the remote view. | sort_by_id.py:120,201–208,244–271,298–323,335–381,1039–1120,1336–1367,1412–1545,1759–1809. checks/sorting.py and evidence/sorting.txt. |
| F5 reference/claims-labels, README worked name join | Label availability, role and URI matter. Inner join can drop refs. Retain subject with a left join. Show direct part and fallback group. | claims_refs.py:53–85,283–296, claims_labels.py:192–204,266–355,388–434,591–675. checks/sorting.py uses P31 in two roles, P9 absent, unit 1 vs URI, and compares two routes. |

## Operations and the older source

| ID and original | Decision for the draft | Evidence and boundary |
|---|---|---|
| O1 guide/monitoring §§Progress, Files | Change meaning of dot, rate, marker and GB. A complete run can have a dot. One event can say nothing finished. Last range done isn’t proof all earlier ranges exist. | scripts/release_eta.py:54–124,183–303, state.py:28–60, push/groups.py:112–127, claims_labels.py:591–675. checks/operations.py with fixed clock and two sets. |
| O2 guide/monitoring §When a run stops, reference/push §Files changed | Remove blanket Ctrl-C safety and promises of a retained source. Preserve exact scope of the reconstruction, protect verified history. | dump.py:921–979,1385–1396, pool.py, process.py:490–498, scripts/test_handover.py:77–94 revokes just the unfinished range. scripts/test_finalise_overlap.py injects commit failures and changed files, local double. |
| O3 reference/pull §§One chunk, Prefetch | Correct paths, retry scope, units, count test, minimum free equality. No snapshot pin, possible cache miss or false hit. Missing size guard checks first column. | pull/core.py:53–154, pull/size_verification.py:16–55,75–106, pull/download.py:10–55, pull/prefetch.py:15–168, process.py:384–395. checks/operations.py with fake listing, 401 and same-size files. |
| O4 guide/source-copy, scripts/source_size and old/README, README input size | Retain 7,449 and rounded decimal sizes for listed snapshot, older graph units GiB, recompute 161.6× instead of 146.6× from rounded sizes. | checks/operations.py and evidence/operations.txt, scripts/plot_file_sizes*.py, both CSV generations, 113 chunk aggregates reconciled to parts. Snapshot dates from project text. No current remote inventory inferred. |
| O5 guide/source-copy, reference/run | Unset release selects six tables. Older run calls finalise, writes straight to main. A PULL state can precede the download. | config.py:15–38,82–101, main.py:112–225, hub.py, pull/core.py, Justfile. Historical tag is conditional. |

## Entry points, site navigation and design

| ID and original | Decision for the draft | Evidence and boundary |
|---|---|---|
| A1 reference/index code map, DESIGN.md §§0–6, Orchestration | Replace serial pseudo-code, five tables, always materialised keys, four-digit groups, 8 chunks/worker, disk cap and TODO process_single_file. Distinguish 6 as a state and finalise as a later operation. | state.py:66–88, main.py:80–225,414–488, config.py, tests P1–P8, F1–F5, checks/boundaries.py get_next_chunk counterexample. |
| A2 about.md, guide/index, mkdocs.yml, changelog | Add dashboard link, update machine-readable descriptions and conditions for build and preview. Keep dated statements under their own dates, date new overview to the review base. | mkdocs.yml, docs/docs-packages.txt, Justfile:237–239, .github/workflows/site.yml:29–40,71–104,133–163. Historical package version 0.1.0 and separately versioned harness make “no version numbers” imprecise. |
| A3 reference/scripts, monitoring | Distinguish the source-file prerequisites, exits and mutating tools. Retire the entity check on current routes. | scripts/hub_audit.py:38–46,87–124 vs dump.py:1284–1310. A two-entity native split yields two zero route counts and one row per set in the numbered manifests. scripts/check_page_index.py:221–260 and test_page_index.py. Read reset_run.py and rebuild_entities.py only. |
| A4 console and API help | List installed scripts, CLI dispatch and names, proposed docstring text in API-DRAFTS.md. Command names alone don’t imply help or argument parsing. | checks/contracts.py, evidence/api.tsv, evidence/contracts.txt. No live entry point invoked for dispatch. checks/boundaries.py on native streams and prepare_for_partition. |
| A5 reference/sort, reference/claims-labels | Record part count arithmetic limits and counterexample to the assumption a missing sidecar always changes the total. | sort_by_id.py:455–474,498–512, claims_refs.py:263–296. Artificial ten-byte target and a count-preserving substitution in checks/boundaries.py. No incidence estimate. |
