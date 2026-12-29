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
