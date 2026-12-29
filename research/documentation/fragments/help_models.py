"""Where benchmark models take their inputs and what those inputs measure."""
def populate(pr):
    p='bench/release.py'
    pr.doc(p,'',"""
        Reference values for the benchmark projections in pipeline and overlap.
        The reference combines dates. Start with entity counts and input sizes
        from September 2026. Use October dump bytes and estimates for quantities
        such as statement counts and the number of process starts. The sample
        needn’t have the reference mix. See bench/README.md and the performance
        guide for the measurements, assumptions and earlier comparisons.
    """)
    pr.comments(p,5,6,"""
        Split and route in the serial estimate use compressed bytes
        from wikidata-20261020-all.json.bz2.
    """)
    pr.comments(p,11,17,"""
        The main claims sort had 667 buckets and 30 compacted sources
        (docs/journal/2026-10-05-sort-speed.md). At a 64 MiB target that
        bucket count corresponds to more than 666 and at most 667 such
        units of source. Use 44.7 decimal GB. The similar input size below
        refers to the chunks before compaction. COMPACT_FILE_BYTES is a
        part target. Actual file sizes can differ.
    """)
    pr.comments(p,23,26,"""
        Reference input sizes in decimal bytes, rounded from the
        20260928 manifest (docs/journal/2026-10-03-release-20260928-run.md).
        Estimate scholarly claims by multiplying the sample rates by
        the scholarly input size (pipeline.claims_model).
    """)
    pr.comments(p,28,30,"""
        Estimate starts from these chunk counts, worker count and limit
        per worker. The harness assumes equal-duration chunks.
    """)
    pr.comments(p,32,35,"""
        Use the observed September sort for the main bucket and part
        counts. The main statement count is an assumption (bench 7.4).
        For comparison see the counts for the earlier May 2026 build
        in docs/dataset_cards_metadata.json.
    """)
    pr.comments(p,38,44,"""
        Older count model for finalisation starts. Assume one worker
        per source, bucket or part. Estimate the scholarly bucket and
        part count in proportion to entity counts, at the same number
        of sources. pipeline.release_model adds an allowance for idle
        workers. In the current parallel.in_parallel, tasks_per_child=1
        selects a heavy job. One process can take several such jobs.
    """)
    pr.comments(p,50,50,"""
        Fixed multiplier for the memory scenario, independent of the arm’s environment.
    """)
    pr.comments(p,52,59,"""
        Model both sets with 30 groups. The file estimate for tables
        other than claims assumes each sample key in every group of
        both sets. A particular key can occur less often and a release
        can also have keys absent from the sample. See pipeline.files_model
        and docs/journal/2026-09-29-hub-layout-and-compaction.md.
    """)
    pr.comments(p,61,67,"""
        Scale the May 2026 build’s main rows by 1.02 for these four tables
        (docs/dataset_cards_metadata.json and the comparison in
        docs/journal/2026-10-06-entities-dropped.md). Use the sample’s rows
        per scholarly entity for the other set. See pipeline.tables_model.
    """)
    pr.comments(p,73,76,"""
        Follow a download at an assumed 14.5 decimal MB/s, based on the
        October trial (docs/journal/2026-10-25-release-profile.md).
        overlap.release_wall uses this fixed supply rate.
    """)

    p='bench/phases.py'
    pr.doc(p,'',"""
        Time selected calls made by each arm. The import hook wraps names
        in TARGETS when their modules load. A missing name is skipped.

        Install with WIKIDATA_PHASES pointing to a JSONL file. The worker
        startup hook is in phases_site. A call can still be logged on error.
        Read t0 and t as wall-clock timestamps. Wall is elapsed time for
        the whole call. Depth counts enclosing timed calls in this thread.
        The of field can name a table or key.

        CPU uses the calling thread in dump, claims_build and claims_refs.
        Elsewhere it uses the process, so other threads’ work can count too.
        The self field subtracts directly nested timed calls. Mixing clocks
        can give misleading differences. An outermost process-timed call also
        has starting process CPU pcpu0 and inclusive CPU cpu.

        summarise selects by end time and adds self by function. table_cpu
        uses the same selection and attributes calls by process and interval.
        A missing process exit can limit accounting for work outside calls.
    """)
    pr.doc(p,'track_process',"""
        With WIKIDATA_PHASES set, record PID, parent, time and cumulative
        process CPU here and register an exit handler. At exit also try to
        record VmHWM in MiB. An unobserved exit has no such record.
    """)
    pr.doc(p,'summarise',"""
        Sum self seconds for calls ending between the named markers,
        both endpoints included. A repeated marker uses its last timestamp.
    """)
    pr.doc(p,'table_cpu',"""
        Attribute self time for calls ending in each named span to tables.
        Use (table, function) keys when by_fn is true. See tables_of.
    """)
    pr.doc(p,'tables_of',"""
        Group only by PID. Use the table identified by the call or the
        last still-open named interval containing that whole call, else
        other. This can associate intervals from different threads.
    """)
    pr.comments(p,56,58,"""
        These three modules use the calling thread’s clock. Work delegated
        to other threads can be missing from it. Other modules use process
        CPU for the duration of the timed call.
    """)
    p='bench/phases_site/sitecustomize.py'
    pr.doc(p,'',"""
        On Python startup with this directory on PYTHONPATH, load phases
        by path. With WIKIDATA_PHASES set, note the start, register the
        exit handler and instrument subsequent imports of listed modules.
    """)
    p='bench/version.py'
    pr.doc(p,'',"""
        Print the harness version from bench/pyproject.toml.

        Compare changes within a harness major and workload tier. Check
        minor-version differences in pairing, scope and stored fields too.
        A major number alone cannot establish comparability.
    """)
    pr.doc(p,'compatible',"""
        Compare the strings before the first dot. Reject a missing version.
        This check doesn’t examine the workload, files or available fields.
    """)
    p='bench/pipeline.py'
    pr.doc(p,'finalise',"""
        Measure compaction then local sorting, claims first within
        each step. Include writing metadata and replacing local copies.
        Mark downloads and sourcing done locally. Selected Hub calls
        raise if reached. No publication is timed.

        Skip claims_labels here. Shut down the shared pool at each
        step boundary and include CPU of children waited for by then.
    """)
    pr.doc(p,'claims_labels_stage',"""
        When refs are present, time building, compacting and sorting
        claims_labels locally. The input already combines both sets.
        Leave an empty directory for the other set’s labels if needed.
        Use the arm’s normal file and memory thresholds here.

        Stop before counting output rows, files, keys and decimal MB.
        With keep, link those files into the comparison directory.
    """)
    pr.doc(p,'flushes',"""
        Count lines naming sort_by_id._ipc_stream in the phases log.
        The count includes every key. Without a log return zero.
    """)
    pr.doc(p,'sort_shape',"""
        Read the claims bucket plan and sum rows listed as direct
        in the bucketing records. Count the rest as spilled. Return
        the share to four decimals and the ratio of spilled rows to
        the caller’s flush count across keys. No rate with zero flushes.
    """)
    pr.doc(p,'finalise_at_scale',"""
        Measure two passes, on the sample and on three linked copies
        of the same groups under new chunk ranges. Keep the first
        pass’s output for comparison when requested.

        Divide the in-memory threshold by the ratio of reference to
        sample entities, then increase it for the triple pass. Adapt
        the file target using the claims group files where available.
        The sample can take a different path from a real release.
        Time refs and claims_labels separately where supported.

        In the initial estimate divide nonnegative extra CPU by the
        byte size of two more copies of the sample. Charge that rate
        for one copy over the worker count. The rest of the first
        elapsed time is the fixed term. Other models adjust the fit,
        starting with the observed CPU outside worker jobs.
    """)
    pr.doc(p,'release_model',"""
        Use recorded process starts and exits in both finalise passes.
        Estimate missing overhead from the mean for observed exits.
        Remove each pass’s estimated worker overhead before taking the
        difference in CPU per extra byte. Put the claims starts back
        separately at the projected count in release.py plus an allowance
        for idle workers. The harness assumes a start per job in that
        reference count. Current heavy workers can run several jobs.

        For a bucket worker’s memory, project the reference main mean
        rows per bucket times the largest-to-mean ratio of the triple
        pass. Fit a line through worker peaks against largest bucket
        sizes if the second row count exceeds the first by at least a
        fifth of the second. Otherwise scale the second peak directly
        by rows. With a parent peak from the triple pass, add six such
        worker peaks. Counts and overlap in a real release can differ.
    """)
    pr.doc(p,'claims_measured',"""
        Join pipeline calls to chunks by occurrence of each function
        per PID. Sum inclusive CPU, counting normalise_claims_direct
        as the build. The audit sidecars give claims rows and bytes.
        The sizes argument gives source bytes for each numbered part.

        A worker can place claims from one part and build claims from
        another. The first call of each kind is charged to that worker’s
        first chunk. This can give the wrong set the build CPU. Compare
        the time intervals in the chunks and phases logs.
    """)
    pr.doc(p,'claims_model',"""
        For the pipeline, scale claims build CPU by statement counts
        within each set. Keep file placements with work scaled by entity
        count. For finalise, attribute a share of the extra work to
        claims from the table differences and scale it by claims bytes.
        Use share zero if the overall increment is nonpositive.

        Use fixed main reference rows and bytes. For scholarly, project
        sample statement counts and claims bytes per byte of input
        Parquet onto the reference input size. With no scholarly file
        size use the parts and built files for that denominator instead.
        The saved _17 comparison uses that earlier convention. No
        adjustment without data on both sets and the two passes.
    """)
    pr.doc(p,'files_model',"""
        Estimate the extra CPU in PER_FILE functions outside claims,
        floored at zero. Leave an allowance for hashing the extra bytes
        at the claims check’s rate. Use the rest per two extra sets of
        files to estimate the cost per file in serial time.

        Subtract that component from work charged by bytes and adjust
        the fixed term. At reference size, assume every observed key in
        both sets’ groups. A release can have additional or absent keys.
        Keep the estimates before this adjustment with suffix _15.
    """)
    pr.doc(p,'tables_model',"""
        For labels, descriptions, aliases and links, estimate extra CPU
        outside the per-file functions using the two passes. Negative
        differences contribute zero. Compute the adjustment from using
        each table’s projected row count in place of the entity factor.

        Main projections grow the earlier build by 2%. Scholarly ones
        use the sample’s rows per scholarly entity. release_tables_eta
        is the signed change, rounded to seconds. finalise_eta_15_1 and
        eta_15_1 retain earlier assumptions for comparison.
    """)
    pr.doc(p,'pool_starts',"""
        Simulate equal-length chunks, retaining idle workers for up
        to per chunks each. Return the predicted start count.
    """)
    pr.doc(p,'starts_model',"""
        Start with the projected pipeline CPU. Replace the worker
        overhead extrapolated by entities with mean overhead times
        the projected starts from pool_starts for each set. Use the
        arm’s release limit and the harness worker count. Rescale wall
        time in proportion to total CPU. Keep the previous _10 figures.
    """)
    pr.doc(p,'tables_measured',"""
        Select calls by PID and timestamps within each chunk (end
        tolerance 1 ms). Attribute self CPU using phases.tables_of and
        sum rows and files from the audit sidecars. The output groups
        by set and table. tables_model uses the row counts when
        projecting finalisation costs.
    """)
    p='bench/combine.py'
    pr.doc(p,'shape',"""
        Report medians across rounds in the first and triple passes.
        Missing flush rates contribute zero. Skip arms missing other
        required bucket figures. File counts are optional.
    """)
    pr.doc(p,'release_notes',"""
        Describe measured worker overhead and the projections of
        process starts and peak memory. Use after where its worker
        records are available, with before as fallback.
    """)
    pr.doc(p,'claims_notes',"""
        Explain the claims row and byte projections. A build cost
        rounding to zero changes the wording, without establishing
        that no build took place.
    """)
    pr.doc(p,'measured_line',"""
        Sum the measured split and route, pipeline and first local
        finalise. This excludes refs, claims_labels and transfers.
    """)

    p='bench/misfit.py'
    pr.doc(p,'',"""
        Exercise a coordinate in a reference. See the misfit section of
        bench/README.md. The name comes from a schema this used to exceed.

            pipeline.py --misfit SRC OUT.json FILE.parquet

        Recreate the lines of one input chunk, adding a P625 globe
        coordinate to the first reference that lacks P625. Time writing
        the chunk and processing the part that received this entity.
        The two steps run in one process. Their sum excludes selecting
        the part and the separate comparison.

        misfit_claims_json counts parts that retained claims JSON. For
        the tested part, if the split built its claims, compare against
        a fresh processing pass with CLAIMS_AVRO disabled. Require equal
        rows in order, schema including metadata and row-group lengths.
        If the part kept JSON, set misfit_parity_ok true after processing
        without running a second comparison.
    """)
    pr.doc(p,'misfit_lines',"""
        Return dump-style lines with the reference change, the id and
        the zero-based line index. Exit if no eligible reference exists.
    """)
    p='bench/evolve.py'
    pr.doc(p,'',"""
        Add zz_evolve to one mainsnak and follow this field through
        discovery, processing with the field known and two ways of
        bringing an older claims file up to date.

            pipeline.py --evolve SRC OUT.json FILE.parquet

        The workflow uses c0, whose entities are in main. Measure each
        step in a fresh process. Discover the field on a JSON part. If
        that process reports a halt, record it and stop without a parity
        verdict. Otherwise copy the widened release schema to the seeded
        tests. Time splitting with the field known and, separately,
        processing a part forced to keep JSON with that schema.

        For the original chunk without the field, compare upgrading
        a version 0 file with processing in version 1. Time reading
        the older file alone and conforming it on read. CPU uses the
        step’s process clock. Memory is VmHWM in MiB. File sizes are MiB.

        Parity requires the injected value in the discovery output,
        agreement of the upgraded file including schema metadata,
        agreement of the seeded split’s rows with discovery, agreement
        of the conformed read without requiring file metadata, and no
        claims JSON in the seeded split. The separate known-schema
        forced-JSON timing isn’t itself a parity comparison.
    """)
    p='bench/pipeline.py'
    pr.doc(p,'split_gz',"""
        Run the orjson-form bz2 comparison outside the core. Also run
        the gz split and route when the arm advertises gz. The estimates
        use CPU per compressed byte and divide by the worker setting.
        Time external decoder commands separately. The bz2 command
        comes from dump.decoder('bz2') even for a native core split.
        ab.run_section compares the gz and bz2 manifest digests.
    """)
    pr.doc(p,'split_census',"""
        Ask the arm for the manifest census outside the measured steps.
        Record completeness separately. Gaps use the running maximum
        Q id in the shard. The head is below Q10,000 in the current
        implementation. A late id is strictly more than 10,000 below
        the maximum. This describes the reconstructed sample order.
    """)
    p='bench/combine.py'
    pr.doc(p,'render_gz',"""
        Compare the core split with the extra gz section for arms
        represented in each round. Split totals include routing.
        Project decoder-only wall separately. The label uses the first
        round and last included arm. This table omits the orjson test.
    """)
    pr.doc(p,'render_bz2native',"""
        Display decoder comparisons for the second arm. Average ratios
        of the round-level figures. File and thread counts use the last
        round. The parity flag aggregates available results across arms.
    """)
    pr.doc(p,'render_evolve',"""
        Show available flags for the new-field check and indicate
        whether any discovery halt was reported in each arm.
    """)
    pr.doc(p,'render_misfit',"""
        Summarise the reference-coordinate flags and distinct counts
        of parts with JSON. The fallback can pass without comparison.
    """)
    pr.doc(p,'render_census',"""
        Show rounded second-arm counts from the last included round.
        For CPU use instrumented chunk_census and split-plus-route totals,
        averaging the share across rounds when both are available.
    """)
