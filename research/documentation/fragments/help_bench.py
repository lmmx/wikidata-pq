"""Text read from the CLI, module descriptions and contracts in bench/."""
def populate(pr):
    p='bench/record.py'
    pr.doc(p,'',"""
        Append one summary to records.jsonl. Store the supplied results as
        runs/<tier>/<after-sha>.json. A repeat replaces that file for this head.
        Keep the historical store commit to recover the corresponding inputs.

        Rebuild RECORDS.md from the summaries. The tables group by harness
        major version and workload tier, in reverse recording order within
        each group. Read bench/RECORDS.md for the speed calculation.

            record.py <store dir> <run url> <results.json>...  (one per job)
            record.py <store dir> --view  (rewrite only RECORDS.md)
    """)
    pr.doc(p,'bench_duration',"""
        Include only jobs with a setup time. For each job add core times
        across arms and parity for the timed part. Sum the other sections
        for the supplementary part. Round the three means separately, then
        add them. Also return the largest individual sum and the job count.
        Return None without setup timings.
    """)
    p='bench/dumpslice.py'
    pr.doc(p,'',r"""
        Reconstruct a dump slice for the split benchmark.

            dumpslice.py OUT.json.bz2 FILE.parquet...

        Take the sample rows in file order. Write one entity per line,
        bracketed and comma-separated. A fresh split can put the boundaries
        elsewhere. See pipeline.split_parity for how it checks the contents.

        OUT.json.bz2 and OUT.json.gz use the same lines. Escape non-ASCII
        characters and slashes and approximate the dumps' number spelling.
        For instance, use 2.77778e-5 for 0.0000277778. Preserve integral
        floats in fixed range in orjson's spelling so that parsing can
        distinguish 52.0 from 52. Assume no collision with the temporary
        float marker in a JSON string.

        OUT.orjson.json.bz2 uses orjson directly on the reconstructed objects.
        All three files put datavalue before datatype in a snak in bench 18.
        The orjson variant lets the harness vary escaping on the same objects.
        It needn't reproduce the bytes of bench 10's slice.
    """)
    pr.doc(p,'orjson_line',"""
        Build an entity object from the sample columns and serialise it
        with orjson. Only fields in the row are available for reconstruction.
    """)
    pr.doc(p,'entity_line','Apply the dump-style escaping to orjson_line(row).')
    pr.doc(p,'dump_escaped',r"""
        Parse a line, reserving NUL + F + number + NUL for the float
        spelling from php_float. Emit compact ASCII JSON with escaped
        slashes. A string matching that marker could become a number.
    """)
    pr.doc(p,'orjson_path',"""
        Path for the current objects in orjson's spelling, bz2 compressed.
        See pipeline.split_gz for the separate comparison on those bytes.
    """)
    pr.doc(p,'make',"""
        Read batches of up to 1,000 rows. Feed bz2 and gzip streams
        together. Use lbzip2 and pigz at level 9 if available, otherwise
        the Python modules. Replace the destinations one at a time.
    """)
    pr.comments(p,86,88,"""
        Reserve a temporary string for each float while re-encoding.
        A matching literal string in an input could also be replaced.
    """)
    pr.doc('bench/primer.py','',"""
        Allocate the requested number of GiB and touch each 4 KiB step
        before exiting. The next arm can still see different cache and
        memory conditions.

            primer.py <GiB>
    """)
    p='bench/ab.py'
    pr.doc(p,'',"""
        Measure two checkouts on the same workload. See bench/README.md.

            ab.py --data DIR --out DIR --arm before=SRC --arm after=SRC
                  [--rounds 1] [--order forward|reverse] [--tier quick|full]
                  [--cache DIR [--write-cache]] [--suite suite.json]
            ab.py --data DIR --out DIR --resume

        Forward runs before first. Reverse runs after first. A workflow
        round pairs two jobs. Local repetitions here keep the selected order.
        Use each checkout's .venv/bin/python when present, otherwise this
        interpreter. Reading inputs, importing packages and priming memory
        count towards core duration, outside the individual stage timings.

        After each arm's core run its inline sections. Compare retained
        outputs across arms on the first internal round. Also check each
        run's split against the sample. Save results.json and summary.md.
        --tier selects data volume and worker settings. --suite controls
        the extra checks. Without a selection run them all inline.

        In the PR suite, run the native decoder section inline and use
        --resume on the same records for selected extras. Inspect errors
        and each arm's section_s. If a section fails, later checks can be
        reported as run despite being missed. A second --resume need not
        retry them.

        --cache can replace measuring the first arm. Check the key's scope,
        CPU model and Polars version before relying on an old measurement.
        --write-cache can add missing entries after a successful retained
        output comparison. Check the remaining parity flags separately.
    """)
    pr.doc(p,'cache_key',"""
        Key on HEAD's src, pyproject.toml and uv.lock, the harness's top-level
        Python files except record.py, the data checksum list, the workload
        settings and VERSION. A reshape-only change or a local edit to the
        candidate's src needn't change this key.
    """)
    pr.doc(p,'checks',"""
        Derive flags and add section durations by arm. A section outside
        suite.ran gets None. Within a listed section an absent parity field
        can count as true. Check for actual measurements on both arms.
    """)
    pr.doc(p,'resume',"""
        Attempt pending checks in section order for each run. On a failed
        subprocess skip the rest of that run's checks and continue with
        the next run. Clear pending and record failures before propagating
        an error. Later unattempted sections can land in ran.
    """)
    pr.arg_help(p,'--resume','run the deferred sections on the results in --out',
                'Attempt pending sections on the results in --out. Check errors before trusting later flags')
    pr.comments(p,133,134,"""
        Read each file and load packages before timing the pipeline.
        This needn't leave both arms with identical cache conditions.
    """,'    # ')
    pr.comments(p,450,452,"""
        The workflow pairs opposite orders. The geometric mean cancels
        the order effect if it is the same multiplier on both runners.
    """,'        # ')

    # Checks and the split.
    p='bench/tiers.py'
    pr.doc(p,'',"""
        Select checks for ab.py. Choose workload size separately with ab.py --tier.

            tiers.py BEFORE AFTER [--suite pr|full] [--label NAME]...
                     [--labels-json JSON] [--body-file F] [--out suite.json]

        The default full suite schedules all five sections after each arm's
        core. The PR suite schedules bz2native there. It uses changed paths
        and compared lock entries to select deferred checks after both arms.
        The label bench:full or a body line bench: full selects all checks
        in a PR suite, keeping the four extras deferred. See PATHS, LOCKED,
        PR_TIER and bench/README.md for the exact scope.

        - split_gz tests gzip and the alternative spelling of the bz2 slice.
        - overlap runs serially and concurrently, then models transfer times.
        - misfit adds a coordinate. A current schema can accept this input.
        - evolve introduces a new field and exercises widening where supported.
        - bz2native compares a native split with lbzip2 where supported.

        Print the selection as JSON. Write it to --out if supplied. Append
        the suite name and comma-separated inline and deferred lists to
        GITHUB_OUTPUT if set, and the summary to GITHUB_STEP_SUMMARY if set.
        This is a selection. Inspect each job for the sections that completed.
    """)
    pr.doc(p,'select','Return the requested sections, their timing relative to the core and the reasons for selection.')
    p='bench/pipeline.py'
    pr.doc(p,'',"""
        Take the split's parts through processing and local finalisation.

            pipeline.py SRC OUT.json PER WORKERS GROUP CHUNKS FILE.parquet...
            pipeline.py --split-gz SRC OUT.json WORKERS FILE.parquet...
            pipeline.py --overlap SRC OUT.json WORKERS FILE.parquet...

        SRC points to the arm's src directory. In the core, split and route
        the distinct files once. Take main parts then scholar parts, in
        manifest order within each set, with their companion files. Cycle
        the parts for the larger workload. Convert the configured group
        threshold to parts, rounding up.

        Run pool.process_chunks. As groups become ready, close and merge in
        the background and put the results where downloads would go. The
        processing wall stops before finalisation. Sample parent and visible
        child RSS. Overall CPU includes waited-for children. The parent CPU
        recorded for a close can include other activity in the same process.

        Time compaction and sorting, then the separate work on refs and
        claims_labels. Repeat finalisation on three copies of the group data.
        KEEP=1 retains outputs under OUT.keep for comparison. See bench/README.md
        for the timing boundaries, supplementary runs and scale assumptions.
    """)
    pr.doc(p,'tree_rss_mb',"""
        Sum RSS for `pid` and its visible direct children and truncate
        to MiB. Missing Linux thread children lists can leave only `pid`.
        Ignore children that disappear between listing and reading.
    """)
    pr.doc(p,'split_stage',"""
        Time the split command and then the route command on one temporary
        release tree. Here the split already calls route, so the second
        process should see route.done and exit.

        Use BENCH_DUMP_SLICE or a slice under work, building
        a missing input outside the timers. Select the dump-style bz2,
        gzip or the current alternative orjson spelling.

        Record separate wall and waited CPU and their sums. The peak is
        the larger sampled RSS across both steps, in MiB. Outside the
        timings run the sample comparisons and available census and hash
        the manifests with entries sorted by chunk and fields by key.

        With keep, link the numbered parts and companions and list them
        in _parts for processing.
    """)
    p='bench/parity.py'
    pr.doc(p,'',"""
        Compare the retained outputs of two pipeline runs by fingerprint.

            parity.py fingerprint RUN.keep OUT.json
            parity.py compare A.json B.json

        Use the same Polars version to make both fingerprints. That version
        is recorded. The comparison itself relies on the caller to check it.

        For each published table and key read the sorted part files in order.
        Compare row counts and two sums of hashes including position. For
        staging use the sums without positions. Report differences of staging
        order separately. In both places take the Arrow schema digest, with
        metadata, from the first file of each key. These checks allow layout
        changes and cannot certify all file contents.

        Compare quarantine Parquet paths and file digests. Compare the set of
        audit sidecars and their column digests after shortening paths. Allow
        differences in file_size. Require at least one final key.

        If this fails and both records have the coordinate comparison, apply
        its rule to the claims keys. Move latitude, longitude and precision to
        __number and reduce an all-null record there to null. Check agreement
        under that rule and that the candidate already keeps it. Report the
        permitted differences separately. See compare and bench/README.md.
    """)
    p='bench/bz2native.py'
    pr.doc(p,'',"""
        Compare splits by lbzip2 and a selected in-process decoder on the
        same bz2 slice after the arm's core. Use native by default or
        BENCH_BZ2_DECODER. On a checkout without dump.BZ2_DECODERS write {}.

            pipeline.py --bz2-native SRC OUT.json SEED

        Use BENCH_DUMP_SLICE or dump-slice.json.bz2 beside OUT.json. Odd
        seeds put lbzip2 first. For each decoder time the split command and
        a separate call to route. The split already routes here. Add their
        wall and CPU and take the larger sampled RSS. Compare
        SHA256 by relative file path under releases, excluding files directly
        inside dump directories. An empty comparison fails.

        Also time decoding alone. The in-process test here requests
        WIKIDATA_BZ2_THREADS or the logical CPU count, falling back to one.
        Its reported threads and kernels describe that call. The timed
        split may have used a different setting. See its log.
    """)
    pr.doc(p,'timed',"""
        Time a subprocess, including polling. Use the RUSAGE_CHILDREN
        difference for CPU and the largest observation from rss for
        memory. The supplied tree_rss_mb reads accessible direct children.
    """)

    # Sweep, summary statistics and timeline.
    p='bench/bz2threads.py'
    pr.doc(p,'',"""
        Compare native bz2 thread counts with auto on one machine. Start with
        a fresh output directory. See bench/README.md for the two workloads,
        which checks they run and how to interpret a paired change.

            bz2threads.py --data DATA_DIR --out DIR [--threads auto,1,2,4]
                          [--rounds N] [--src CHECKOUT] [--no-decode]
            bz2threads.py --full "--release R --windows 24 --window-mb 25" --out DIR
                          [--threads auto,4]
            bz2threads.py --report DIR

        Request the native decoder. Unset WIKIDATA_BZ2_THREADS for auto.
        Check the reported backend, each explicit thread count and that
        no chunks were already written. Other settings can be inherited.

        The split sweep takes the four quick files. Use BENCH_DUMP_SLICE
        or build the slice under DIR if missing. Check the split against
        the sample and compare the manifest digest and logged parser and
        writer counts with the first run. Wall and CPU are for the split
        command, which already routes here. Also time a second invocation
        of route. Use the larger of the two sampled RSS peaks. Unless disabled,
        also time decoding alone at the split's reported thread count.

        --full passes arguments to this harness's bench/full/run.py run.
        Fetch a matching local input first for the default local mode.
        The full sweep records parser and writer counts. It requires
        successful runs and matching published digests. Inspect the
        published file counts too. --src supplies the working directory
        for this command. Check the active environment and result metadata.

        The default number of rounds balances positions for distinct arms.
        Machine conditions can still change. The report gives medians
        and separate paired changes against auto. The latter average
        within-round ratios. A single pair has no estimated scatter even
        when the report prints a direction and a zero half-width.

        runs.jsonl is appended to. --report reads the whole file and
        machine.json and writes summary.md again.
    """)
    pr.doc(p,'topology',"""
        Count logical CPUs in the affinity set and distinct package/core
        pairs from sysfs. Fall back to one pair per unreadable CPU. Use
        cpu0 for L3 if present and report system memory in GiB.
    """)
    pr.doc(p,'paired',"""
        For each round with the requested arm and nonzero control, divide
        its value by auto's. Repeated round and arm use the last record.
    """)
    pr.doc(p,'change',"""
        Express the mean ratio as percentage change. For one observation
        the half-width is set to zero. Direction then reports that one
        comparison. For several, see combine.interval.
    """)
    pr.doc(p,'efficiency',"""
        Take mean extra CPU (arm less auto) per mean second saved
        (auto less arm). Report this ratio only for positive mean savings.
    """)
    pr.arg_help(p,'--out',"the results' directory (each run's files in a fresh directory in it)",
                'Use a new directory. Each invocation appends to runs.jsonl and rewrites machine.json')
    pr.arg_help(p,'--src','the wikidata-pq checkout whose split runs',
                'Source of the split in a split sweep, working directory for --full')
    pr.arg_help(p,'--rounds','rounds (default 2 x the arms: each arm in each position equally)',
                'Rounds (default twice the arm count for balanced positions). One gives no scatter estimate')
    pr.arg_help(p,'--decode','also time the decoder alone',
                'In the split sweep, also time the decoder alone at the observed count')
    pr.arg_help(p,'--min-free-gb','refuse to start with less disk free at --out',
                'In the split sweep require this many decimal GB free at --out before starting')
    pr.arg_help(p,'--report',"print the summary of a sweep's directory, and stop",
                'Rebuild summary.md in this sweep directory, print it and stop')
    p='bench/combine.py'
    pr.doc(p,'',"""
        Combine the supplied jobs into a Markdown summary. See bench/README.md
        for the metric definitions and bench/RECORDS.md for a worked example.
        One job can contain several internal rounds. In the workflow, pair
        the two orders for each round. Read a change as a comparison on the
        stated workload unless the row gives a projection.

            combine.py TOTAL_ROUNDS SUMMARY.md RESULTS.json...

        BENCH_LOST and BENCH_LATENCY can supply job and latency details.
    """)
    pr.doc(p,'noise',"""
        Given at least two changes, does the interval around their mean
        include zero? Always false for zero or one change.
    """)
    pr.doc(p,'interval',"""
        Half-width for the mean, using sample standard deviation and
        rounded two-sided 95% Student multipliers, held at 2.26 for n >= 10.
        Return 0 for fewer than two observations.
    """)
    pr.doc(p,'section_state',"""
        Check across jobs for failed, then pending, then skipped. Otherwise report ran, even in records
        that lack section metadata.
    """)
    pr.doc(p,'render_suite',"""
        Summarise recorded section states using selection reasons from
        the first job. Check section_s and raw fields after a failure.
    """)
    p='bench/timeline.py'
    pr.doc(p,'',"""
        Sample the machine and the pipeline during local finalisation.
        Use pipeline.py's named spans and phases.py's process and call
        records to help explain a difference in elapsed time.

        Sample at about half-second intervals. Machine CPU counters can
        include other work. Process totals use Linux task children lists.
        A missing list can hide a whole subtree. RSS sums count shared
        pages in each process. Read the process high-water marks and
        the sampled sum as different measurements.

        Within a span the job summary uses recorded starts and ends.
        Compare the last two finishing times. A gap between them can
        include idle time. For worker CPU use the jobs and exit records.
        A worker without an observed job in this span is called idle.
        Missing exit records limit both overhead and memory accounting.
    """)
    pr.doc(p,'_memory','Read resident and high-water memory in whole MiB from Linux process status.')
    pr.doc(p,'_jobs',"""
        Select jobs starting at or after a and ending by b + 0.05.
        Compute concurrency over the span from first start to last end.
        alone_at_end gives the gap between the last two finishes, or
        the whole span for a single job.
    """)

    # Comment modes and the measured interval.
    p='bench/comment.py'
    pr.doc(p,'',"""
        Update the benchmark comment for one pull request.
        Usage in the workflow with GH_TOKEN, GITHUB_REPOSITORY and RUN_URL

            comment.py <mode> <pull request> <head commit> [args]

        pending [<store> <before>] can show stored figures while we wait.
        If there are existing rounds the old score and commit can stay on
        screen, tagged pending or, with failed, tagged failed.

        launch <total> marks the job (ROUND and ORDER). The first bar has
        two cells a round, forward and reverse. A launch or result turns
        a cell blue. The second bar shows results. White up to launch,
        an arrow while running, green on receipt. Count the green pairs.

        round <results.json> <total> adds or replaces this half. The first
        complete pair supplies a new comparison. “Done” can appear before
        the extra checks. The duration takes the maximum launch to first
        receipt where both times are known. Check parity separately.

        final <total> <results.json>... rebuilds the table from the supplied
        halves with missing cells red. BENCH_LOST and BENCH_LATENCY can add
        job details and timing. With no results the workflow uses failed.

        Updates are best effort. The workflow keeps the job logs and result
        files separately. Only run against a PR you intend to update.
    """)
    pr.doc(p,'send',"""
        Send the body on stdin as JSON. The round data can make a single
        argument too long even on a host with room for many short arguments.
    """)
    pr.doc(p,'phase','Keep first launch and receipt times by head and job key.')
    pr.doc(p,'settle',"""
        Try up to eight writes, re-reading the comment after each one.
        A matching key can satisfy a check even if a concurrent update
        replaced the value. Another writer can still change the comment.
    """)
    pr.doc(p,'encode',"""
        Keep the rounds in the comment without their timelines. The final
        table can show timelines from the result files even with jobs missing.
    """)
    p='bench/combine.py'
    pr.comments(p,197,198,"""
        These display units apply to RSS, disk use and the rewritten file.
        Inputs are MiB. Keep the existing decimal multipliers visible.
    """)
    pr.doc(p,'formatter',"""
        Return a suffix and a formatter for seconds, a rate, or units
        of MiB. Choose the size multiplier on the before arm alone.
    """)
    pr.doc(p,'stages_table',"""
        Compare sample CPU and projected serial times. Rates use the
        after arm and express ETA seconds per CPU second on the sample
        at the stated scale factors. Ratios of whole-stage totals can
        include fixed work. Historical results missing build CPU can
        require the renderer from that run.
    """)
    pr.doc(p,'rounds_of',"""
        Extract a record for each distinct after-arm round in a job.
        Each ordinary metric is the median among runs selected for
        that arm. Use every cached baseline run for each round.
        Carry the job-level verdict and one parity report.
    """)
    pr.doc(p,'paired',"""
        Group by round and order, with the last of any duplicates.
        Keep complete forward and reverse pairs. Legacy records with
        no order count individually. Take the mean of the two arm
        figures and, for positive ratios, the geometric mean of the
        jobs’ changes. That cancels an identical multiplier on the
        arm that runs second.

        Both jobs must pass parity. When only one fails, the report
        selected here comes from the passing job. Inspect the two
        source files for the failure.
    """)
    pr.doc(p,'ratios_of',"""
        Collect after / before for this field. Use the paired ratio
        if present, otherwise try the ratio of the arm figures for
        that round. The latter requires a nonzero baseline.
    """)
    pr.doc(p,'render_phases',"""
        Own CPU by stage in the instrumented spans. Omitted stages
        contribute zero. The last span measures the 3× less 1×
        difference. Percent changes compare round arm figures directly.
        A zero total is replaced by one, including in the printed row.
    """)
    pr.doc(p,'render_timeline',"""
        Machine counters on the 3× run and changes since the 1× run.
        Short or small contributions can be omitted. Show selected job
        counts, concurrency summaries and finish gaps where recorded.
    """)
    pr.doc(p,'render_intended',"""
        Describe the first selected parity report with an accepted
        coordinate change, aggregating its moved cells by coordinate field and kind of change.
    """)
