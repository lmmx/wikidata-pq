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
