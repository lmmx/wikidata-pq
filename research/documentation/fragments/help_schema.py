"""Draft schema and numeric contracts, including the distinction between files and arrays."""
def populate(pr):
    p="scripts/avro_schemas.py"
    pr.doc(p,"","""
        Regenerate the stored Avro schemas in src/wikidata/schemas/.

        WIKIDATA_RELEASE=<date> python scripts/avro_schemas.py <chunk files...>
        WIKIDATA_RELEASE=<date> python scripts/avro_schemas.py --complete

        Use a disposable source checkout. The script doesn't check the environment
        or make a backup. For each of claims, labels, descriptions and aliases it
        reads id and that JSON column from every given chunk and concatenates the
        frames. The claims pass extracts label maps and doesn't prune snaks.
        A part whose split built one of those tables can lack the column. Each
        successful table overwrites its file before the next is attempted.

        Complete the inferred claims schema against the target, or give just
        --complete to complete the existing claims.avsc in place. Inspect the
        diff and test the result before using it in a new process. For a running
        release's version log see wikidata.release_schema.
    """)
    pr.doc(p,"complete","""
        Complete claims.avsc against claims_schema, including promoted fields
        loaded on import in release mode. See schema_evolution.complete_avro
        for the cases where a field is skipped or a null-only type updated.
    """)
    p="src/wikidata/schema_evolution.py"
    pr.doc(p,"merge_changes","""
        Order adds before types, then by path and serialised dtype. Remove
        repeated operations with the same path and type. Conflicting dtypes
        need checking separately. This order assumes every added child
        already has a parent by the time it is applied.
    """)
    pr.doc(p,"complete_avro","""
        Extend the Avro records for `column` against its target dtype.

        Fill missing fields with nullable types and allow a null-only entry
        to take the target type. Skip a missing promoted integer beside a float
        variant. Adding the integer there could change where a decoder puts
        whole numbers it already accepts. See claims_numeric.py for handling
        the difference between inference and the stored coordinate variants.

        Completion can raise on a new field whose dtype _new can't translate,
        including Boolean. A field name in the completed schema doesn't ensure
        every input will fit its type or nullability.
    """)
    pr.change(p,"""  stored claims.avsc with each target field it lacks added, nullable at every level, as
  scripts/avro_schemas.py completes it (#172).""",
              """  stored claims.avsc extended as by scripts/avro_schemas.py (#172), subject to the
  variant and type limits in complete_avro.""","module, Avro")
    p="src/wikidata/release_schema.py"
    pr.doc(p,"version_of","""
        Read VERSION_KEY from Arrow schema metadata, defaulting to zero.
        For an intermediate file use pq.read_schema(path). Metadata can
        be absent on the arrays returned by a read. Final sorted files
        have the set's frozen columns without this intermediate tag.
    """)
    pr.doc(p,"ReleaseSchema._locked","""
        Lock the log across a read, modification and atomic replacement.
        On a change, write the derived Avro file after replacing the log.
        An exception before replacement and one in _write_avro can leave
        different versions on disk.
    """)
    pr.doc(p,"ReleaseSchema.accept","""
        Try to accept all pending proposals as one version.

        Return its number or None if none were pending. Conflicts can halt
        the merge. The merged list puts adds before types, which can try to
        add a child before its null-only parent becomes a record. Deriving
        Avro can also fail after replacement of the log. See _locked.
    """)
    pr.doc(p,"ReleaseSchema.check","""
        Read the intermediate version tag and reject a version above `upto`.
        Check the Arrow schema against that version's ignoring metadata.
        Return the version. Call check_file for a file on disk.
    """)
    pr.doc(p,"promote","""
        Write the latest release's additions and prior promotions to dst_dir.
        With a stored Avro schema, complete and write it there too. One
        frozen set and no pending changes satisfy the guards. Wait for both
        sets to finish before choosing a base for another release. Review
        the files together. No additions means no writes.
    """)
    pr.change(p,"""- **Checks.** A file's schema must be exactly the schema of the version it is tagged
  (`check`), which is the frozen schema less the fields added after it (and its typed
  fields Null), and its version at most the latest (at a merge) or the frozen (in
  finalise). That catches all the old equality check did (a file of any other schema),
  and a file tagged other than its schema.""",
              """- **Checks.** `check` uses the tag on an intermediate file to select the schema to
  compare against. It ignores metadata in that comparison. The upper limit is the
  latest version at a merge and the frozen version at finalise. Final sorted files
  use the frozen columns without that tag. Acceptance and deriving Avro are separate
  steps. See `accept` and `_locked` before interpreting a failed change.""","module, checks")
    p="src/wikidata/claims_numeric.py"
    pr.change(p,"""An integer is moved only if a Float64 holds it exactly (|v| <= 2^53, Arrow's checked
cast); any other halts, as does a whole number with a float already beside it, which no
path writes.""","""When an integer is still in the integer child, the checked cast moves it only within
±2^53, inclusive. Beyond that range it halts even for some exactly representable
numbers. An integer and a float together also halt. With the stored Avro schema the
builder and strict decoder already put latitude and longitude in the float child.
This check can't recover precision lost when a token was first read as a double.""","module, range")
    pr.doc(p,"NotExact","""
        A coordinate with both variants set or a rejected integer cast.
        The checked range is narrower than the set of exactly representable integers.
    """)
    pr.change("scripts/test_claims_numeric.py",
              """- **exactness:** an integer a Float64 does not hold exactly (|v| > 2^53) halts every path
  rather than being rounded; 2^53 itself moves exactly; an integer beside a float halts;""",
              """- **exactness** at 2^53 and rejection of 2^53 + 1 where the integer child holds it.
  The check skips paths where the number has already become a float. Both variants
  set at once also cause a halt.""","module, exactness")
    pr.change("scripts/test_schema_evolution.py",
              "build branch on disk). The slice has new fields injected (INJECT): a mainsnak's string",
              """build branch on disk). The published comparison covers the local copies of the six
tables other than claims_labels. The cross-set lookup and live publication are outside
this test. The slice has new fields injected (INJECT): a mainsnak's string""","module, perimeter")
