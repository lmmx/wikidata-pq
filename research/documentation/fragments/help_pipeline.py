"""Proposed docstrings, comments and metadata. See checks/propose.py."""
def populate(pr):
    def doc(module,name,value):
        pr.doc('src/wikidata/'+module+'.py',name,value)
    def edit(module,old,new,where):
        pr.change('src/wikidata/'+module+'.py',old,new,where)
    pr.change('pyproject.toml','description = "Add your description here"',
        'description = "Build dated Wikidata JSON dumps into Parquet tables on the Hugging Face Hub."','summary')
    doc('dump','',"""
        Build the two sets of a release from one dated Wikidata JSON dump.

        `download-dump` fetches `wikidata-{release}-all.json.bz2` under DUMP_DIR.
        WIKIDATA_DUMP_FORMAT=gz selects the gz version. A mirror can supply the
        bytes. The MD5 comes from the release listing on dumps.wikimedia.org.
        Up to three connections can fetch ranges. The writer appends them in order.

        `split-dump` can follow that growing prefix. For bz2 the default decoder
        is mibz2. The thread request defaults to the available physical core count
        capped at four, with a logical fallback. WIKIDATA_BZ2_DECODER=lbzip2 selects
        the external command. For gz the split looks for igzip, pigz or gzip.

        Each batch of up to CHUNK_ENTITIES lines can supply two parts. An entity
        matching the P31 rule in scholarly.py goes to scholar, the rest to main.
        The logical row is an id and JSON for labels, descriptions, aliases,
        sitelinks, claims and entity. The part file can hold just id. Look for
        tables already built next to the part. Its manifest entry tells you which
        fields still need decoding. The three term columns and sitelinks travel
        together. A fallback for one can leave all four in the part.

        In the expected layout a term's language repeats the key. Keep the key
        and value (a list of values for aliases). A discrepancy or an extra
        field can add to mismatched_terms. Split a snak's datavalue into the
        value and datavalue_type. Preserve snaktype, hashes, statement ids and
        types, qualifier and reference order fields, badges and item value
        fields for processing. Manifest readers check the observed field sets.

        SPLIT_MANIFEST records batches in order with their parts and order
        census (_Census). A restart reads through already recorded batches.
        _Numbering places each nonempty part under its next set-local number
        and appends to that set's manifest.jsonl. Followers can take a numbered
        part before the dump is complete. Check download and split status too.

        A fresh split finishes with route(). A split.done marker can outlive an
        interrupted route. Use `just route-release DATE` for that case. An
        older split can still need its entities separated into the two sets.
        """)
    doc('scholarly','',"""
        Recognise the scholarly set while splitting an official dump.

        The survey in scripts/p31_survey.py compared the older copy with a
        dated dump (docs/journal/2026-10-01-official-dump-releases.md). The
        43 classes below are a selection. A recognised P31 main snak for any
        one of them puts the whole entity in scholar. A qualifier alone does
        not count. There is no rank filter or subclass search.
        """)
    doc('scholarly','p31',"""
        Extract item ids from P31 main snaks matching P31_SNAK.

        This recognises the compact spelling and field order in the reshaped
        dump. A JSON object with the same members in another order may not match.
        """)
    doc('scholarly','is_scholarly','Test the ids returned by p31 against SCHOLARLY_CLASSES, once per row.')
    doc('process','process',"""
        Process matching source files not yet at PROCESS, in filename order.

        data_dir
            Release parts and companion files, or the parent of the older
            build's huggingface_hub mirror. Temporary paths use data_dir/tmp.
        output_dir
            One subdirectory per Table. A release has seven, including
            entities. Per-chunk claims_labels is a placeholder until finalise.
            An empty built term table can have an index alone. The older source
            has six tables and supplies label maps in claims. Its reference
            layout can now fail in canonical_coordinates and write_refs.
        repo_id
            Source owner/dataset, used to locate the older mirror.
        state_dir
            Per-file step records.
        chunk_idx
            Restrict the glob and state to this chunk when given.
        """)
    doc('main','download',"""
        Request a snapshot under hub_dir/table for each selected target repo.

        Use HUB_REVISION, the build branch for a release. Snapshot reuse is up to
        the client. This function does no separate manifest check or pruning.
        """)
    doc('main','process_and_partition',"""
        Process and partition one chunk. A pool worker can handle several in turn.
        """)
    doc('main','finalise',"""
        For one set, compact and sort by key, publish the parts and prepare cards.

        Check for unfinished chunks and groups. The compaction and sort ledgers
        let us pick up work table by table. For a release, claims normally go
        first. WIKIDATA_FINALISE_CLAIMS_LAST=1 moves them behind the other input
        tables. A bucketed sort can have inputs, buckets and outputs on disk at
        once. Their size depends on the layout and the other files held locally.

        A committer can publish and verify finished tables while we write the next
        one. It takes up to WIKIDATA_FINALISE_COMMITTERS tables at once, two by
        default. WIKIDATA_FINALISE_PENDING_UPLOAD_GB controls when we can start
        the next. One table can cross it. Zero selects synchronous commits.

        After the claims sort, collect refs from the sidecars or the claims
        files. With cleanup enabled the local claims copy can then go. Building
        claims_labels also needs sorted labels from both sets. If the other
        set's labels are still missing we can return without finalise.done.
        Run again when those labels are ready.

        With cross-run coordination active, hold the set's lock, observe the
        other set's pending work, wait for its labels while it is running and
        signal handoff after the last table is submitted. The release driver can
        then start another pass while commits finish (cross_run.py). Wait for
        publication before updating card figures. Push changed cards before
        marking this set done. Promotion is separate.
        """)
    doc('partitioning/transforms','prepare_map_record',"""
        Expand a sitelink map. Keep the value's fields, including site and
        badges where present, and discard the map key.
        """)
    doc('partitioning/transforms','prepare_for_partition',"""
        Prepare a lazy frame for a partition sink.

        Release entities keep nullable fields. For other tables drop input
        rows with top-level nulls before transforming them. Nested nulls can
        remain. In particular an empty language list can give a null alias.

        Do not use this to place flattened statements. A null qualifiers column
        can drop a whole statement. main.partition_chunk calls place_unsplit
        directly for claims and release entities.
        """)
    doc('partitioning/claims','',"""
        Flatten claims into statements before partitioning.

        The statement belongs to the subject in id. Its property, value and
        unit may refer to other entities. Match the appropriate role and
        language in claims_labels to look up their names where available.
        Subject names are in labels. Claims themselves use the key all.
        """)
    doc('partitioning/core','write_arrow',"""
        Collect a frame. Unless empty, write slices of up to ARROW_ROW_GROUP_ROWS
        through a Zstandard ParquetWriter. Rechunk each slice before exporting
        it to Arrow. Replace dst once the temporary file closes. For the earlier
        claims writer comparison see docs/journal/2026-10-22-claims-arrow-writer.md.
        The current write_table path is separate.
        """)
    doc('partitioning/core','write_table',"""
        Write an Arrow table, including an empty one, with polars-genson.
        Pass ARROW_ROW_GROUP_ROWS and the per-column encodings. Replace dst
        with the completed temporary file.

        On the input in docs/journal/2026-10-24-genson-writer.md the four-thread
        write took 2.25 s against 8.52 s for PyArrow, with 92.8 and 97.2 MB
        respectively. Those are timings for the isolated writes.
        """)
    doc('push/core','push_group',"""
        Call upload_folder for the staged files of each populated table.
        The allow pattern selects the group. One call can cover many keys.

        Use at_once or PUSH_TABLES_AT_ONCE, up to the number of tables. The
        serial loop stops on an error. With concurrent calls, wait for the
        other futures before raising. An error can leave files uploaded to
        some repos without a pushed record. Retrying the group can repeat
        calls that already returned.
        """)
    doc('push/groups','chunk_range_name',"""
        Format chunks-FIRST-LAST. Pad to at least NAME_WIDTH and the width of
        last_chunk. For a follower this can still be the last number known so
        far. Crossing 99,999 later could give names of different widths.
        """)
    doc('sort_by_id','cell',"""
        Take the first SORT_CELL_CHARS characters, or the whole id if shorter.
        At seven, Q123456, Q1234567 and Q12345679 all give Q123456. Each cell
        is one interval in string order. Cuts between cells keep equal ids
        together when bucketing.
        """)
    doc('sort_by_id','KeyPlan.part_rows',"""
        Use the ceiling of rows / parts at each offset, up to the remaining
        number of rows. Assumes the last offset hasn't passed the end. An
        artificial plan of five rows in four parts gives [2, 2, 1, -1].
        """)
    doc('sort_by_id','KeyPlan.pack',"""
        Group consecutive buckets at cumulative row counts nearest the desired
        cuts. For n use the smaller of the requested parts and the number of
        buckets, at least one. Aim for k/n of the total for k from 1 to n-1.
        Ties take the earlier cut. Omit repeated and final cuts. This can give
        fewer files than requested even with enough buckets.
        """)
    edit('sort_by_id','several times, so a reader looking up an id can skip no file and few row groups.',
         'several times. Overlapping ranges can make a reader open many files for one id.','module')
    edit('sort_by_id','buckets: int  # id-range buckets of equal rows (_boundaries), if not in memory',
         'buckets: int  # requested intervals, before _boundaries uses the id counts','KeyPlan.buckets')
    doc('claims_refs','',"""
        Gather the refs for a claims file while writing the statements.

        The split (claims_build) feeds batches through with_refs. The pipeline
        can also build a file from claims JSON (process.normalise_claims_direct
        and write_with_refs). Write refs before the final claims file is put
        in place. For a nonempty file inside the expected work directories
        the sidecar lives under claims_refs/ for this set.

        Refs uses Arrow to gather distinct property, id and unit references
        from the main snaks, qualifiers and references across batches. Write
        (field, ref) and the statement count. with_id restores the join id.
        The filename uses the count and first and last subject ids. Those
        identify neither the middle rows nor a content digest.

        See docs/journal/2026-10-25-refs-sidecar.md for two versions measured
        on eleven inputs. After removing the sort, sidecars occupied about
        2.8% of the claims bytes. On c0, collecting the refs took 0.12 CPU-s
        with Arrow against 0.47 with the Polars pass.

        sidecar_refs uses a nonempty set of sidecars when their statement
        counts sum to the sorted claims row count. Otherwise the caller reads
        the sorted files. A stray file can offset a missing one with the same
        number of statements.
        """)
    doc('claims_refs','union',"""
        Return distinct (field, ref, id) rows ordered by field and ref.

        Combine the pending files with retained rows and deduplicate when the
        pending count reaches max(retained count, every). One file can take
        the count past this threshold. Deduplicate once more at the end.
        """)
    doc('claims_refs','write_refs',"""
        Write distinct (field, ref) pairs under a count-and-endpoint filename.

        A table argument goes through Refs.add before checking the destination.
        This expects release-shaped references. Outside the work directories
        or with no statements, return None after that step. Otherwise write the
        statement count in the metadata, replace from a temporary Parquet file
        and return the sidecar path.
        """)
    edit('claims_labels',"""The refs are the union of the sidecars written
with the claims partition files (claims_refs.py), or, without a sidecar for every claims
row, read again from the sorted claims (`collect_refs`).""",
         """Use the union of the sidecars when
their statement counts agree with the total for the set (claims_refs.py).
Without sidecars or on a mismatch read the sorted claims (`collect_refs`).""",'module')
    edit('claims_labels','chunks-0000-NNNN','chunks-00000-NNNNN','group filename')
    doc('claims_labels','collect_refs_stage',"""
        Unless already recorded, collect the set's claim references. Prefer
        sidecars when their statement counts sum to the local sorted count.
        Otherwise use collect_refs on the local copy. Record the stage before
        removing sidecars.
        """)
    doc('pull/core','',"""
        Foreground pull for the earlier Parquet build.

        State uses bare filenames. The initial size comparison and the final
        size comparison use different directories. A matching file at the
        initial location can skip a download needed at the second.
        """)
    doc('pull/core','pull_chunk',"""
        Check INIT and interrupted PULL files for one chunk. Mark matching
        INIT files PULL. For outstanding files record PULL before asking for
        all paths in one snapshot request.

        Compare sizes initially under root_data_dir. Request and recheck files
        under root_data_dir/huggingface_hub/repo_id/data. Size alone cannot
        establish content equality or even existence at the other location.
        """)
    pr.comments('src/wikidata/pull/download.py',10,14,"""
        Retry the listed exception classes, including the client's wrapper
        for an incomplete snapshot. HfHubHTTPError isn't filtered by status,
        so a persistent denial can consume the whole retry schedule.
        """)
