"""Comments and help for the archived investigations. Preserve observations and code."""
def populate(pr):
    pr.doc('misc/bench_claims_step.py','',"""
        Time an earlier way of decoding claims through JSON and Avro metadata.

        python misc/bench_claims_step.py [--keep DIR] PREFIX [PREFIX ...]
        Each prefix must identify one local file such as chunk_0-00004-of-00546.parquet.
        The worker imports from src. --keep also writes the decoded frame to DIR.
        Check for FAILED lines even if the parent exits successfully. On Linux
        peak_rss divides the worker's maximum RSS in KiB by 1e6.
    """)
    pr.doc('misc/bench_extract_invariants.py','',"""
        Compare two normalisations of one old chunk, with and without label extraction.

        python misc/bench_extract_invariants.py [PREFIX] [--keep DIR]
        The default prefix is chunk_0-00004. Use a fresh output directory to
        avoid reading stale files after a worker fails. polars-genson 1.6.1
        supports extract_invariants. Each worker reports its own peak_gb
        (on Linux, maximum RSS in KiB divided by 1e6). Inspect the reports.
        The dtype comparison can miss label fields inside a Map.
    """)
    pr.doc('misc/bench_extract_invariants.py','strip',
           'Remove label fields through Struct and List nodes. Other types, including Map, pass through.')
    pr.doc('misc/bench_genson_versions.py','',"""
        Compare times for inferring claims schemas on an old chunk.

        python misc/bench_genson_versions.py [PREFIX] [VERSION ...]
        The default prefix is chunk_0-00004. Each requested polars-genson
        version (by default 0.7.4, 0.7.5, 0.7.6) runs in turn under uv with
        Python 3.12 and an unpinned Polars. The timer starts after reading.
        Check worker output for failures. On Linux peak_rss divides the
        worker's maximum RSS in KiB by 1e6.
    """)
    pr.doc('misc/ddmin_schema.py','',"""
        Try to reduce a claims map inference failure to a smaller set of rows.

        Recheck candidates with one set of options. The range and subset
        searches use different builder limits and count invalid CLI output
        as failure. The script leaves its temporary JSONL files on disk.
    """)
    pr.doc('misc/ddmin_schema.py','test_range',"""
        Accept an empty range. Otherwise look for additionalProperties in
        the schema or output, rejecting explicit P-number fields in claims.
    """)
    pr.doc('misc/ddmin_schema.py','ddmin_range',"""
        Shrink the failing range [start, end) from the left and then the right.

        Binary search assumes a monotone result at each end. It can miss a
        shorter example elsewhere even when failure is monotone.
    """)
    pr.doc('misc/ddmin_schema.py','ddmin_subset',
           'Remove groups of rows while the CLI test still fails. A smaller failure can exist.')
    pr.doc('misc/plot_pipeline_mem.py','',"""
        Plot a sequence of process and system samples from run_instrumented.

        The byte readings labelled GB are in GiB. Report the minimum and
        maximum sampled RSS and VMS. Write misc/pipeline_mem_plot.png as
        well as any requested output.
    """)
    pr.comments('misc/plot_pipeline_mem.py',122,122,
                'Stack the two psutil readings. Their sum need not equal physical memory.',
                prefix='    # ')
    pr.arg_help('misc/plot_pipeline_mem.py','-o','Save plot to file (png/pdf/svg)',
                'Save an extra copy (default output is misc/pipeline_mem_plot.png)')
    pr.doc('misc/run_instrumented.py','',"""
        Run wikidata.main.run with its normal side effects and a sampling thread.
        The process readings cover this PID. The GB suffix denotes GiB.
        The sleep interval leaves room for further delay before sampling.
    """)
    pr.comments('scripts/calculate_chunk_sizes.py',7,7,"""
        Read the current listing. The iterator can make several requests.
        The split at '-' below assumes names such as chunk_0-00000-of-00546.parquet.
        size_gb is GiB rounded per file. Use size for exact totals.
    """)
    pr.doc("scripts/eta.py","", """
        Estimate progress through the older one-file-per-chunk source.

        python scripts/eta.py
        Needs chunk_0.parquet in at least one audit subdirectory. Count the
        listed sizes through the highest chunk number seen, even across gaps,
        and time from the earliest file for 0 to the latest for that number.
        The listing and the printed GB and GB/h are in GiB and GiB/h.
    """)
    pr.comments("scripts/eta.py",22,22,
                "Use the first audit timestamp for chunk 0 as a proxy for the start.",prefix="    # ")
    pr.doc("scripts/profile_chunk.py","", """
        Profile process() on a local chunk of the older source.

        python scripts/profile_chunk.py [N]
        Look under the checkout's data/ for chunk_N.parquet, default 188.
        Copy it and pass temporary data, output and state directories. Other
        paths, including quarantine, still follow the process configuration.
        Use a separate working directory with WIKIDATA_RELEASE unset.
    """)
    pr.doc("scripts/debugging/profile_chunk.py","", """
        Earlier timing experiment on chunk 3 of the Parquet source.

        This can request a real download and write to misc/profile_chunk/.
        It expects the old processor API. For example normalise_map_direct
        now writes the file and returns None, so the next .lazy() fails.
        See scripts/README.md for the two different profiles.
    """)
    pr.comments("scripts/debugging/debug_aliases.py",1,1, """
        Earlier aliases probe. Targets a fixed /tmp path. The current
        normalise_map_direct accepts lists=, rejects lor= and returns None.
    """)
    pr.comments("scripts/debugging/debug_descs.py",1,1, """
        Earlier descriptions probe. Can write /tmp/debug_descs.parquet.
        The current normalise_map_direct returns None, so .head() fails.
    """)
    pr.doc("scripts/debugging/bisect_lookup.py","", """
        Search for individual label rows that fail a historical lookup decode.

        Use the older chunk_2.parquet path below and overwrite lookup_chunk_2.parquet.
        Try normalise_json without the current lookup_to_long options. Recursively
        split a failing group in two, reporting only isolated failing rows.
        A failure that needs both halves can leave no such row.
    """)
    pr.doc("scripts/p31_survey.py","", """
        Which P31 values were common among ids missing from the earlier copy?

        Supply --data with chunk_*.parquet (id, claims JSON) and --missing
        with the anti-join's id column. A built part can lack this JSON.
        Use a fresh --out for each survey. An existing output skips both
        input reads. The class label cache beside it can be filled from the
        Wikidata API.

        Take the largest Q number among retained ids as the cutoff. The
        numeric suffix comparison is a proxy for age. The regex matches a
        particular spelling of an item-valued P31 mainsnak at any rank.
        A repeated match counts again in its class's total. Select classes
        with at least 100 missing matches among the old rows and at least
        --threshold of old matches missing (default 0.99). Report how many
        old missing rows have any of those classes.
    """)
    pr.doc("scripts/refs_bench.py","", """
        Compare methods of collecting references from one statement file.

        python scripts/refs_bench.py CLAIMS_FILE [METHOD ...]
        Run the requested methods in order, each in a new process. Compare
        the sorted references with the first result and print differences.
        The method timer stops before the comparison sort. Peak RSS assumes
        Linux units. The default is all four methods.

        1. Read through Polars and explode the nested lists.
        2. Select just the needed leaves with ParquetFile.read, then use
           Polars for the explode. The same leaf paths through lists can
           fail with pyarrow.parquet.read_table.
        3. As 2 with memory mapping.
        4. Select the leaves, flatten in Arrow, then take refs in Polars.

        See docs/journal/2026-10-05-sort-speed.md for a single-file comparison.
        Current file_refs delegates to table_refs. With sidecars finalise
        can avoid this read altogether.
    """)
    pr.doc("scripts/check_transforms.py","",
           "Check column names on four older nested tables. Skip absent inputs.")
    pr.doc("scripts/debug_claims2.py","",
           "Try expanding the property labels in two rows of an older claims layout.")
    pr.doc("scripts/debug_claims3.py","", """
        Inspect an older nested sample. The label counts in the printed
        illustration are examples. The script assumes at least one
        wikibase-item statement among the first hundred.
    """)
    pr.doc("scripts/debug_claims4.py","",
           "Try language matches by datatype on the January 2026 claims layout.")
    pr.doc("scripts/debug_claims4.py","transform_quantity","""
        Match languages for a nonempty unit-label list and take the property
        languages for an empty list. A null list passes neither filter.
    """)
    pr.doc("scripts/debug_claims4.py","transform_monolingualtext",
           "Keep a row only where a property label has the text's language.")
    pr.comments("scripts/debug_claims4.py",135,139,
                "Look for a property label in that language. Without a match the row disappears.",
                prefix="        # ")
    base="scripts/blog/avoiding-cartesian-blog/"
    for path in ("scripts/debug_claims5.py",base+"compare_perf.py"):
        pr.doc(path,"","""
            Time two ways of matching labels in the old nested layout.
            Limit the base before selecting Wikibase items and properties.
            See scripts/blog/avoiding-cartesian-blog/README.md for the cases.
        """)
        pr.doc(path,"transform_efficient",
               "Keep shared languages and take the first matching value label for each.")
        pr.comments(path,115,115,"Compare counts only. A changed label can pass.",prefix="    # ")
    p=base+"debug_claims_map_elems.py"
    pr.doc(p,"","""
        Compare a Python lookup and a join in the January claims experiment.
        Time each lazy query through collection after counting eligible
        statements separately. Repeated keys can produce different answers.
    """)
    pr.doc(p,"transform_map_elements",
           "Search the value labels in Python and take the first hit per property label.")
    pr.doc(p,"transform_join_lookup",
           "Match all pairs sharing both the input row number and the language.")
    pr.comments(p,130,130,
                "Check counts, then sample the first ten in four columns. Ties can reorder.",
                prefix="    # ")
