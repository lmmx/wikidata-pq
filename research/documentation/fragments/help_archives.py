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
