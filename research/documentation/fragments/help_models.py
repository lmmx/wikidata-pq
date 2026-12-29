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
    p='bench/overlap.py'
    pr.doc(p,'',"""
        What if a set could process the first numbered part while the
        split was still writing the last? Time the two schedules on one
        local sample, separately from the core. See bench/README.md.

            pipeline.py --overlap SRC OUT.json WORKERS FILE.parquet...

        The CLI sorts and deduplicates file paths for byte counts. Provide
        both sets and the corresponding reconstructed dump-slice.json.bz2
        beside OUT.json (or BENCH_DUMP_SLICE). Use WIKIDATA_RELEASE.
        The sequential order here is split, scholarly, main. When the arm
        has dump.SetManifest also start all three together. The runs then
        follow the split, at nice +10 with max(1, WORKERS // 2) each.

        In both, use a local directory stand-in. The group target here is
        0.001 GiB, small enough for many parts to close a group on their
        own. For upload_eta_modelled use sequential Parquet bytes by set,
        scaled by the ratio of reference to sample input bytes. Treat the
        link rate as an assumption.

        Repeat the concurrent test with simulated link waits. Time five
        variants of finalise on copies of the undelayed output. Require
        the same Parquet digest across those variants. See link.py.
        Use the stage results separately in the projections in release_wall.
    """)
    pr.comments(p,45,45,'Assumed group upload rate in decimal bytes per second. See bench/README.md.')
    pr.doc(p,'_tree_rss_mb',"""
        Sum the sampled RSS of pid and descendants visible through
        /proc task children lists. Return whole MiB. Missing lists,
        exits and shared pages can all affect the sum.
    """)
    pr.comments(p,156,159,"""
        At 0.001 GiB a part reaching 1,073,742 source bytes can
        make a group by itself. This lets us exercise group closure
        while splitting. Smaller parts may share a group.
    """)
    pr.doc(p,'_run',"""
        Run the steps in sequence and each step’s processes together.
        Return elapsed seconds including launches and polling, and the
        largest sampled sum of visible RSS in MiB.
    """)
    pr.doc(p,'overlap',"""
        Measure the two orchestration orders and simulated transfers.
        Keep the concurrent output for finalise if supported, otherwise
        use the sequential output. Write JSON to out after comparing all
        five finalise digests. A file named with initial s contributes
        to the scholarly denominator in these projections.
    """)
    pr.doc(p,'finalise_link',"""
        Estimate seconds from finalise start. Return None if stage bytes
        or the serial finalise ETA are absent. Scale each set’s group
        and published bytes by its input byte ratio. Assign the claims
        share of finalise time and divide the rest by group bytes. With
        no claims share use the bytes alone.

        In each set take present tables in FINALISE_TABLES order.
        Download unkept groups at the assumed rate before processing a
        table. Include the published upload at rate. Allow for main refs
        and 150 s to build claims_labels in each set’s last run. The link
        starts busy for the supplied seconds. This is a model, including
        its treatment of memory limits and its fixed order.

        With zero pending, finish each table in turn. Otherwise keep a
        separate commit clock. Before starting an ordinary table, wait
        while the set’s uncommitted bytes exceed pending. With cross_run
        set, also wait if the other set’s exceed its gate. Share the
        commit clock across the three runs. The next writer can start
        when the previous finishes writing, with additional waits for
        scholarly pushes, the first main run and label dependencies.
        See bench/README.md for the scope of the sample.
    """)
    pr.doc(p,'release_wall',"""
        Derive several schedules from one arm. Return {} when a required
        figure is missing or zero. See _phase and bench/README.md.

        The basic model allows dump download and group pushes. Release
        group k of G at fraction k/G of the two sets’ processing, allowing
        equal pushes on one link. Backlog is time beyond compute plus one
        last push. Once both sets finish, add finalise and available refs.
        Keep _17_1 for the earlier core-use assumptions. Also project a
        local schedule with the dump on disk and no transfers.

        The link variants also allow for finalise’s transfers and a
        claims_labels build. Use _link_wall for the early-start rule and
        finalise_link for table order. Vary the upload rate. Where the
        counts exist, repeat with estimated call costs via upload_rates.
    """)
    pr.doc(p,'upload_rates',"""
        Estimate effective bytes per second for group pushes and finalise.
        Return None without counts, shape, overheads or a nonzero estimate
        of upload time. Scale main and scholarly separately. Use weights
        from link.py to estimate commit and file counts. Allow eight file
        queries at once. At each call add the fixed cost to the larger of
        byte and query times.

        For concurrent pushes or commits use bounds from total bytes,
        longest table and aggregate work divided by concurrency. Include
        a shared query bound for a group’s tables. Allow both sets to
        push at once. With early start, update the share sent after the
        split 20 times, assuming one set then pushes at a time. There is
        no convergence test. Treat all rates as scenarios.
    """)
    p='bench/link.py'
    pr.doc(p,'',"""
        Time the sample with local copies and simulated transfer delays.

        Link.transfer sleeps for the sample byte count times the ratio of
        reference to sample input bytes in that set, divided by the rate
        and then by time_scale. Serialise each direction independently.
        Record the elapsed sleep, which can exceed the request. The
        scaled busy seconds exclude waiting to acquire the link.

        In the additional call-cost runs simulate queries for new files
        while transferring or waiting to transfer them. Reserve time on
        this Link’s query clock. Wait for any queries still outstanding,
        then for a fixed cost. Neither holds the transfer lock. Weight
        the counts separately from the bytes. The nominal release values
        below are assumptions. See bench/README.md.

        During the concurrent pipelines time group pushes and initial
        cards on the stand-in. For finalise restart from a copy of the
        undelayed output. Run main, scholarly and main, possibly with
        overlap across processes. Skip update_stats and write_cards.
        Start without link waits. Measure uploads at 7 and 60 MB/s with
        assumed 75 MB/s downloads, then again with call costs. These
        timings include process startup. See overlap.overlap for the
        comparison across runs and overlap.release_wall for projections.
    """)
    pr.comments(p,81,82,"""
        Two scenarios for the local sample. Use decimal MB/s.
        The release projections also try intermediate and faster rates.
    """)
    pr.comments(p,84,85,"""
        Assume 75 MB/s when reading build-branch files. The dump download
        has its own assumption in release.py.
    """)
    pr.doc(p,'release_commits',"""
        Approximate main finalise calls by treating a table’s keys as
        equally large. Allow at least one key in a batch. The limits on
        adds and operations can both affect the predicted count.
    """)
    pr.doc(p,'Link',"""
        Simulate one link in each direction with interprocess file locks.
        With no config skip the calls. With only dir, count uploads
        without simulated delays. With overheads, allow file queries
        alongside the bytes. Use capacity 100 for a nonempty value of
        HF_XET_HIGH_PERFORMANCE and eight otherwise. The overlap
        environment removes this variable.
    """)
    pr.doc(p,'Link.upload',"""
        Delay new bytes. With overheads, charge the fixed cost and any
        outstanding query time after the bytes. Scale by estimated calls
        and files unless weighted=False. Log the time after transfer
        separately, including any delay before sampling it.
    """)
    p='bench/ab.py'
    pr.doc(p,'Heartbeat',"""
        About every HEARTBEAT seconds during the core print the last
        complete stage marker seen and the lowest sampled MemAvailable
        on the machine since the previous interval. The GB field in
        the log format is thousands of MiB. lost.py parses this line.
    """)
    p='bench/lost.py'
    pr.doc(p,'',"""
        Report missing results in a comparison of forward and reverse
        jobs. A missing result may mean an artifact never arrived.

            lost.py OUT.json ROUNDS [RESULT.json ...]

        The workflow supplies GITHUB_REPOSITORY, GITHUB_RUN_ID and
        GH_TOKEN. Match jobs by the round number and order in their
        names. Look in the job log for an arm start, heartbeat and
        error. If unavailable, try failure annotations. Treat the
        output as clues. A shutdown or lost connection alone cannot
        identify the cause. On some lookup or input errors write [].
    """)
    pr.doc(p,'why',"""
        Choose the last arm start and last heartbeat independently.
        The heartbeat can belong to a different arm. Memory is in
        thousands of MiB. The out-of-memory label is a guess from
        shutdown, loss of communication or exit 143, with no test of
        the available memory. Otherwise look for cancellation, then
        the first marked error.
    """)
    p='bench/latency.py'
    pr.doc(p,'',"""
        How long until all the matching jobs finish their first
        “Comment: PR tier” step successfully? Measure from workflow
        start, falling back to creation. Include the time before
        those jobs start. This doesn’t check the resulting comment.

            latency.py OUT.json ROUNDS

        Use GITHUB_REPOSITORY, GITHUB_RUN_ID and GH_TOKEN. Look at
        this run, then recent PR runs of its workflow. Scan up to
        SCAN entries including this one. Skip older entries still
        running. Use up to WINDOW qualifying observations, including
        this run if it qualifies. On some lookup errors write {}.

        A median strictly over LIMIT_S triggers a warning. Even one
        qualifying run can do so. See bench/README.md.
    """)
    pr.doc(p,'run_latency',"""
        Return seconds to the last qualifying step’s end, given at
        least jobs_needed matching jobs and a successful, timed step
        in each. Check the count, without validating unique pairs.
        Return None for an incomplete set.
    """)
    p='bench/combine.py'
    pr.doc(p,'render_lost',"""
        Report missing results and the diagnostics from lost.py.
        Preserve the original labels with their limitations.
    """)
    pr.doc(p,'critical',"""
        Compare mean upload finish with compute plus one push using
        the rounded backlog figures. At zero also compare mean download
        with serial split ETA. The latter comparison alone cannot tell
        whether faster downloads would help.
    """)
    pr.doc(p,'render_overlap',"""
        Compare serial and concurrent sample times, then display a cap
        based on mean upload time and mean serial split ETA. Include
        simulated-link measurements and projected schedules separately.
    """)
    pr.doc(p,'render_wall',"""
        Compare estimated schedules. These use assumed release sizes,
        group counts and rates. See overlap.release_wall.
    """)
    pr.doc(p,'local_line',"""
        Estimate local elapsed time with the dump to hand, no transfers
        and available refs, omitting the claims_labels build.
    """)
    pr.doc(p,'noise',"""
        For at least two changes check whether the symmetric interval
        around their mean includes zero. Use the rounded t multipliers
        in T95 with the last one held from n=10.
    """)
    pr.doc(p,'change_of',"""
        Require a ratio in every round. If the paired interval includes
        no change, say so. Otherwise show the percentage and half-width.
    """)
