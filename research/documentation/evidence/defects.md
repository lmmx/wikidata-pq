# Findings that a change of wording alone cannot fix

These are reproducible at the review base. No fixes are applied here. “Recheck” gives a possible acceptance test for a future change. A successful test in this package can mean it reproduced the fault.

## The six-table path

Unset `WIKIDATA_RELEASE` and `WIKIDATA_SCHOLAR` before import in a fresh Python process. Run [older.py](../checks/older.py). It constructs one statement about Q42 in the actual older schema. With absent, empty or populated references, `canonical_coordinates` assumes the inner list is a record, calling `.field` on a `LargeListArray`. Even an all-null claims column suffices.

```python
import polars as pl
from wikidata.claims_schema import claims_schema
from wikidata.claims_numeric import canonical_coordinates

t = pl.DataFrame({"claims": [None]}, schema=claims_schema).to_arrow()
canonical_coordinates(t)
```

Independently, `statements` produces one row with the expected item id. Passing it to `claims_refs.write_refs` tries to select `snaks` on a list and raises `ArrowNotImplementedError` before the test for a release sidecar directory. See [output](older.txt). The [catalog test](../checks/catalog.py) also reaches these calls via processing. Only the isolated reader fixture skips them, using coordinate-free older inputs. It is evidence about **reading** a shape.

Recheck with a full older claim including qualifier and reference groups, maps, coordinates, dimensionless quantities and a deleted property. Assert statement count and contents, names by role and absence of release sidecars. Keep the release coordinate and sidecar checks. Until then, treat the first six tables as history. The selectable old mode can still write to production destinations.

## Operator feedback

- [release.py](../checks/release.py) stops after `split.done` but before route. Another split can return with the per-set outputs unfinished. The explicit route completes the test. Recheck a fresh process after each last-batch marker, a download failure, damaged files and absence of the dump. Keep the input until recovery is settled.
- [boundaries.py](../checks/boundaries.py) creates a native release with one entity in each set. `scripts/hub_audit.py:routed` reads 0 and 0 from the older route log. Its mismatch print is no exit-status guarantee. Recheck totals and nonzero mismatch status for older and numbered layouts, incomplete route included. No remote call is needed for this test.
- [operations.py](../checks/operations.py) shows that one file can count as progress without a measurable rate. A later completed step can display a dot. Try sidecars instead of per-file refs and a language written straight to parts when testing a revised indicator. A name or number on the display alone isn’t a recovery instruction.
- The same check supplies a wrong, equal-length file in the loose older directory. That can suppress a required mirror download. With only a correct file in the mirror a request can still occur. Recheck both directories, duplicate and missing listing rows, and a partially written file against the processing path.
- [tables.py](../checks/tables.py) uses the standard split outputs. The historical worker trial links the numbered part and leaves companion tables behind. Recheck trial inputs, indexed key files, active close trigger and source-byte denominator before using its results for a new recommendation.

## Limits of records and inputs

- [boundaries.py](../checks/boundaries.py) finds `[2, 2, 1, -1]` as part counts on five rows with a ten-byte target, and three groups on four requested for skewed buckets. These are helper counterexamples with deliberately small limits. Recheck positive counts, sum, part naming, stable ties and the actual number of boundaries. No ordinary production corruption inferred.
- The same script substitutes a foreign one-row sidecar. Matching totals select the wrong P99 instead of P31. Both sidecars together force a successful fallback. Recheck provenance by release and input, including duplicates, omissions and renames, before treating this total as an identity check.
- [catalog.py](../checks/catalog.py) shows that changing a saved sample can preserve the figure digest and that a pinned missing folder can bypass example checking. Recheck same-size substitutions and the full rendered example, table and revision as well as its config. This is why [readers.py](../checks/readers.py) resolves every proposed example itself.
- The original temporary recipe tests in `test_finalise_{early,cross_run}.py` copy just `Justfile`, which imports `.just/submit.just`. With `just` on PATH the command cannot load and reading `calls.log` fails. With no `just` the recipe assertions skip. [recipes.py](../checks/recipes.py) first demonstrates the missing import, then supplies the imported directory inside the temporary copies, keeping the original assertions and command stand-ins. [Ten cases](recipes.txt) passed at default niceness. This separate diagnostic doesn’t change the result for the unmodified tests.

## Readers and learned features

- [demos.py](../checks/demos.py) puts P3106 in one file and P31 in the next for Q81. A subject can survive `--without P31` and lose its kind. A second case counts 24 uses on 23 subjects by summing per-file distincts. Test across cuts before, inside and after an equal-id run. Compare to grouping or joining by id over the whole sorted stream.
- [sae_math.py](../checks/sae_math.py) moves the cut into Q10’s pair of identifier statements. Two eligible subjects become one. Check seams in both property counts and set assembly, and check for duplicate subject codes before relying on per-id joins. This does not estimate the incidence for any published edition.
- That same fixture codes P31 and gives it a Q-valued instance-of statement. The publisher’s numeric-only members projection produces null. [space.mjs](../checks/space.mjs) observes `Qnull` from `members`. Check handling of non-Q subjects in members and self-exclusion (the search compares numeric suffixes). A real Q31 and P31 are distinct.
- [sae_queries.py](../checks/sae_queries.py) reads a posting written by the current publisher with DuckDB 1.5.5. Integer `BYTE_STREAM_SPLIT` is rejected. The draft includes a tested PyArrow registration and a different calculation without postings. Verify reader versions and the actual file encoding before extending a compatibility claim to any hosted file.
- [ranges.mjs](../checks/ranges.mjs) puts the sole coded exact name in group four. This is a bounded search by design. A “no matching item exists” conclusion would require more data. Retry after a synthetic refusal is covered. No CDN latency, validity period or live endpoint was tested.

## A nonempty sample can leave an entire lookup empty

Each of the 50,000 [synthetic items](../checks/slice.py) has a P31 statement, Q5 in main, Q13442814 in scholar. Both sets have English labels. Q5 occurs in main. P31 and Q13442814 occur nowhere as labelled entities. Main’s lookup has one row. Scholar’s has none. With default cleanup the sort records a verification of zero keys, then `sort_by_id.finish_table` (1593–1599) iterates the absent output directory and raises `FileNotFoundError`. An unfinished scholar set and `releases/20261012/state/finalise.done` can coexist. The compute tool’s sample check in `bench/full/run.py:466–471` only sees nonempty manifest files.

[Change the last item](../checks/full_edges.py) from Q50000 to a labelled Q13442814 in main. Retain the row counts, set assignments, language and predicates. Both schedules finish. The scholar output contains a single labels row with ref Q13442814. See [four runs and two sample controls](full-live.txt). The [check](../checks/full_live.py) reads that row and reconciles all file digests, stage totals and output counts. These are local fixtures, not observed conditions in a Wikimedia release.

Recheck with no eligible language across the whole set, one missing language in an otherwise nonempty set and an unexpectedly missing **nonempty** output. For a legitimately empty table the finalise marker, repo inventory, schemas and card expectations all need consideration. Silently skipping a missing directory in every case would weaken the recovery check. Don’t add a false label to work around the issue.

## A reserved label can change type in the benchmark builder

`bench/dumpslice.py:86–120` marks floats by inserting a NUL character, F, a token and another NUL. Its substitution also recognises the same string when it was already present as ordinary text. In `checks/fieldorder.py`, give the saved entity the English label `"\u0000F123\u0000"`. Read the rebuilt line after `dump.entity_row` and `dumpslice.entity_line`. The value is the number `123`. The precondition is mentioned in a source comment. This is a constructed input through the benchmark builder. No instance in a published dataset has been established.

## The standalone partition helper

`partitioning.transforms.prepare_for_partition` applies `drop_nulls()` to the input table before dispatching on claims. In a flat claims file, a null hash or qualifiers is enough to lose a statement. In `scripts/test_partitioning.py` that can leave no output directory. With one more fully populated row, the script can finish and show just that row. If the expected inputs are missing it prints a success message even with **no files tested**. The production chunk path explicitly dispatches claims to `place_unsplit`. There is no evidence of this loss there.

Recheck with [old_partitions.py](../checks/old_partitions.py) on both fixture layouts. A replacement advertised as equivalent to chunk dispatch would preserve all such statements. A test that needs local files should distinguish an empty run from evidence of success.

## Successful intermediate steps in the SAE workflow

- [sae_cli.py](../checks/sae_cli.py) passes the short-schedule check at 1,252 updates and writes the weights on a ten-set input. It then fails sampling the empty held-out pool. A retry of the wrapper with the same run can hit its existing-model guard. Check the process result and evaluation output. Exercise both pools before choosing an input for smoke tests.
- [sae_guard.py](../checks/sae_guard.py) retains a valid footer but replaces every data page of a nonempty items file with zeros, and replaces the weights with an empty file. Reading the entire table fails. The upload script’s local checks succeed. Either upload can fail independently. In this test both invocations are replaced by a local argument recorder, with the second also made to fail. Recheck data readability, field lists, model compatibility and the state seen between the two writes. No live service involved.

## Limits of the Space reader

- [cache.mjs](../checks/cache.mjs) exercises the [promise-order argument](arguments.md#how-an-already-read-list-can-count-as-zero). Recheck the cache after the size target has been crossed with both pending and fulfilled requests. Separately, a shared-feature mask has 32 bits. With `top=33` a hit on the first feature also reports position 32. A zero limit lets through a first result. The page supplies `top=16` and `limit=Infinity`. These last two examples concern other callers.
- [ranges.mjs](../checks/ranges.mjs) uses the exact bytes of a 3,239,868-byte synthetic names table. A full-file 200 response to a later request works, the same response to the initial suffix request fails the footer check. Repeating the lookup makes no new request. A network rejection returns an empty result for classes and members but rejects a name search. Check each path with and without a functioning range server.

## Scope of the compute report

- [sampled.py](../checks/sampled.py) keeps a wrapper, child and grandchild alive and checks all parent ids independently in `/proc/PID/stat`. With child lists missing, the monitor samples only the wrapper. Supplying the known lists gives three visible processes to `bench/full/monitor.py` and `bench/timeline.py`, two to `bench/pipeline.py`. In a real local split here the sampled RSS was 9 MB while the separate waited-child record gives 2,361.4 MiB. A disparity alone can also reflect short peaks. The controlled test keeps the allocation alive throughout the sample. Recheck Linux support, direct vs recursive collection, span CPU and the limits of the same helper for stopping processes. No claim about historical machines follows from this one.
- In the same check, two newline-terminated records replaced by a **single** record using just as many bytes still count as two. This affects the monitor’s observation of a rewritten file. No loss of an actual split line established.
- [reports.py](../checks/reports.py) mixes earlier tail records and step spans into a fresh copy of a serial result. The report reads three extra finalise records and 142 calls in place of 47 while stage CPU stays at 242.8 s. These are the two actual local runs, combined to mimic directory reuse. Check `timeline.jsonl`, `spans.jsonl`, `*finalise_run*_*.json` and the whole output directory before reusing a path.

### The cached size can win over the streamed size

[full_stream.py](../checks/full_stream.py) uses a separate loopback server for the shorter, valid earlier dump. It fetches the cache entry through the actual downloader with MD5 checking, then switches back to the original loopback source for the full-mode stream. The raw data, digest, sidecar and success checks are in the test. [Results](full-stream.txt) show the stale denominator in `per_gb` despite a successful run. A whole fetch needn’t supply a SHA256. Verify stream and cache lengths and digests separately, and the source of the JSON byte count. For a failed equality check, prefer separate caches before drawing a comparison. [full_archive.py](../checks/full_archive.py) checks the matching archived case.

## What happened after an earlier section failed?

[deferred.py](../checks/deferred.py) keeps a job record’s structure and core data. It substitutes a pending pair, removes their measurements and replaces the section runner with a recorder that can raise `CalledProcessError`. Both arms fail first at misfit. Neither calls evolve. The script records misfit as failed, **evolve as ran** and `evolve_parity_ok` as true. The renderer repeats the state. The original command still raises. A second `--resume` has no pending section, makes no attempts and exits successfully. It retains the failure list. Separate controls finish all sections or fail only the last one. Inspect exit status, failures, duration per arm and actual results.

The same check varies paths in an isolated toy checkout. A committed Rust-only edit and an uncommitted change under src leave `ab.cache_key` unchanged. Committing the latter changes it, as does editing the checksum list. No claim that a stored comparison reused a particular wrong measurement.

## One comparison and a missing output

[sweep.py](../checks/sweep.py) checks one pair each on the quick split and synthetic full path. The inputs differ. The reported “higher” for one and “lower” for the other are examples of the zero-width convention. Neither is an estimate of repeated-run scatter. The 0–1 s and 9–10 s jobs also show why `alone_at_end` cannot be interpreted as a job duration.

`report.post_checks` hashes an empty sequence if there are no matching files. In a separate simulated full sweep, supplying successful result records with that digest passes despite differing writer counts. Removing or changing the digest fails. The actual two synthetic runs had published files. Check counts and contents as well as comparing the digests.

## Reading the right run

[comments.py](../checks/comments.py) feeds six stored jobs to `comment.main` with the clock, sleep, find and write replaced. It removes four sections for the initial halves and restores the full records for the updates. One changed parity flag leaves every cell green, and even the status tick, with the parity failure recorded in the table. The status turns red for a missing half. Neither status nor the reported elapsed time measures the checks added later.

Two further cases affect the reliability of the display. With no initial comment, `launch` returns and the first unpaired `round` dereferences a missing body. If a launch write is lost, `settle` can accept a job key in an old head’s phase. Repeatedly losing the new head’s `round` writes results in an error after eight attempts. See [the transcript](comments.txt). These are controlled orderings of local calls. The workflow allows comment failures. No test of network races, API acceptance, comment length limits or any particular PR.

## A failing pair with a passing report

[summary.py](../checks/summary.py) changes `parity_ok` and `parity.after.ok` together on each half in turn, then on both and on neither. In [combine.py at the audit base](https://github.com/lmmx/wikidata-pq/blob/d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72/bench/combine.py#L655-L679), the verdict requires both halves. The report chooses forward if forward passed or reverse failed, and reverse otherwise. The choice shows the successful report in **both** cases of a single failure. The overall parity line correctly fails. The proposed wording points to both jobs and preserves the evidence. It doesn’t change which report the program selects.

## A record can outlast a table

Bench 18 can read and pair all 136 pinned store files. Eighteen fail later, in `stages_table`. `rounds_of` has given `pipeline_claims_build_cpu` the value `None`, so `get(key, fallback)` doesn’t invoke the fallback. The original and draft display both raise `TypeError`. [The check](../checks/summary.py) reads the old renderer, release constants, project metadata and version script for each of the 18 recorded heads into an isolated temporary directory and rebuilds its summary there. [Version breakdown](summary.txt). This tests a use outside the harness’s major-version comparison rule. It doesn’t mean any contemporary comparison failed to render.

## A correct sum can hide an incorrect attribution

[mixed.py](../checks/mixed.py) uses one process for two real calls to `bench_work` with 250 entities in each part. It calls `dump.write_chunk` before processing, optionally adding the field from `bench/evolve.py` in one or both sets. The phases hook records the calls. Match them to their chunk intervals by time and PID, then compare [the measured attribution](mixed.txt).

* With both parts built by the split, or both left as JSON, the sums and set attribution match the observed calls.
* With main placed and scholarly built from JSON, the scholarly processing call took 0.0878 CPU-s in this experiment. All of it was attributed to main. The converse ordering put the second part’s placement cost in main. The controls assert the relation on the observed clocks, not these particular times.
* Each of the three function names in `pipeline.py:529` gets a separate occurrence counter (`:555–578`). When two of the three names alternate, the first chunk can receive both first occurrences. The partition step runs for both and can mask the absence of an assignment for the second chunk. A misattributed build changes which statement-count multiplier the estimate uses (`:633–645`).

The run exercised the functions sequentially in the same process. It did not measure the probability of seeing this order in a worker pool. A recorded pipeline build CPU of zero in the bench 18 runs is no evidence of this fault there.

## What the timers can say

[call_times.py](../checks/call_times.py) gives known clock readings to the wrapper in `bench/phases.py`. A thread-timed outer call can be charged less CPU than a process-timed child. Subtraction then gives a negative contribution. Wall time still covers both calls. Without thread identifiers, containing a call in a named time interval in the same process also doesn’t prove the calls were nested. [The trace](calls.txt) separates these constructed cases from the 3,024 nonnegative aggregates actually stored for bench 18.

[workers.py](../checks/workers.py) uses real spawned processes and PID returns, with controlled readings for the memory bounds. [Results](workers.txt) cover no reading, both sides of the 1 GiB test, retained memory on the exact 500 MiB estimate boundary, and admission of an oversized job alone. No large allocation is needed for the test. [fit.py](../checks/fit.py) checks the different, fixed-count memory model and shows that a flush recorded against another key can change the per-flush statistic for claims alone.

## Where a missing benchmark result occurred

[queue_clocks.py](../checks/queue_clocks.py) writes one complete marker and half of the next. At 30 s the heartbeat uses the former. Complete the line. At 60 s it uses the latter. Now end the log just after the next arm starts and add a cancellation with an exit-143 message. `lost.why` matches the newest arm and the older marker and prints an out-of-memory reason. Whether 14.8 thousand MiB was available or the machine was down to its last page has no effect on that label.

Keep `lost.json` and the wire format for existing readers. The generated-text draft says which labels are provisional. To change the diagnosis, a separate implementation proposal could retain arm names with the markers, distinguish failure to obtain a log or a job record from observed events, and only name a specific cause with independent evidence. Do not infer from this constructed log that any particular historical job ended that way.

The latency test likewise records a successful step. It cannot tell what the reader saw. Six matching rows including a duplicate of a name can qualify. A missing job whose step would have been slow can drop a whole run from the median. The [controls](queue-clocks.txt) include a warning at 480.1 s, even though division and rounding in the warning itself give 8.0 min.

## An accepted type can lack an Avro representation

[Reproduction and controls](../checks/proposals.py) · [output](proposals.txt) · [proposed reader guidance](../drafts/docs/reference/process.md#when-an-addition-still-stops-the-run)

A previously unseen `mainsnak.audit_probe` with value `true` gives a valid Boolean log entry. The same entity with a string, integer, fractional number or null goes through to a readable file. With the Boolean, both auto discovery and strict acceptance can leave version 1 and no pending proposal, yet no new claims file or derived Avro file. With a prior good version, the Avro file on disk still says what version 1 said while the log has advanced to 2. A fresh reader fails again even on a subsequent ordinary chunk.

`schema_evolution.py:38–56,277–307` accepts Boolean in the log specification but has no entry for it in `_AVRO_SCALARS`. The atomic replacement at `release_schema.py:153–159` precedes deriving the Avro file. The reader derives it again at lines 181–190. An operator seeing an empty pending list cannot infer that the new version can be decoded. Keep the log, failing inputs and prior versions together. Changing just the file beside the log cannot correct the derivation.

**Recheck after a code change** Require either a supported round trip through a fresh worker or a failure which leaves the last usable version intact. Include both strict and automatic processing and a failure on the second version.

## Batching compatible proposals can break their dependency order

Start with `audit_probe` newly accepted as Null. In strict mode queue two observations of that field as a record, one containing `{"mainsnak":{"a":"a"}}` and one containing `{"mainsnak":{"z":"z"}}`. These are synthetic values chosen to make the inference step recognise a record. The first proposal types the parent. Relative to that running schema, the second adds a child. `release_schema.py:266–285` subsequently sorts the combined changes with `schema_evolution.py:202–212`. The add now comes before the type. Replay raises `no struct at mainsnak` while the parent is still Null. The exception precedes log replacement, so the two pending proposals remain.

Both input orders fail. With acceptance between discoveries both orders produce the two members. Two independent string additions also work together in both orders. These controls in [the same probe](proposals.txt) explain why one successful strict run or a proof about canonical field order cannot settle the more general question.

**Recheck after a code change** Compare batched and separate discoveries in both orders. Require equal final schemas and both observed values in the output. Include a genuinely incompatible type as a negative control. No such fix is included.
