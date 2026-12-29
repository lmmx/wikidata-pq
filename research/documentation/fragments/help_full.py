"""Compute benchmark. Parser descriptions, docstrings and nearby comments."""
def populate(pr):
    p='bench/full/run.py'
    pr.doc(p,'',"""
        Measure the work of the release pipeline on one machine.
        Use a local directory in place of the Hub. See bench/full/README.md for
        choosing a sample, allowing enough disk space and reading the figures.

            run.py fetch  --release R [--prefix-gb N | --windows K --window-mb W | --custom NAME --file PATH]
            run.py run    --release R [--prefix-gb N | --windows K --window-mb W | --custom NAME]
                          [--source local|stream] [--orchestration overlap|serial] [...]
            run.py report OUT_DIR [OTHER_OUT_DIR]

        fetch prepares a bz2 file and metadata. An existing pair is reused without
        checking the bytes again. A fresh whole download checks MD5. The fetch
        also compares SHA1 when available. Prefixes and windows keep a digest of
        the sample. Use a new custom name for a new local file.

        run uses the cache by default. A stream includes the time to fetch the
        input and lets the split follow the growing file. Custom files are local
        only. Overlap starts both sets alongside the split and runs them again
        afterwards to pick up unfinished work. Serial waits for the split and
        processes scholar then main. Finalise can overlap passes in either mode.
        No promotion. Use a fresh output directory for each run.

        report regenerates result.json and summary.md from raw records in existing
        result directories. Check inputs and settings before comparing two runs.
        For two directories containing only result.json use the comparison command
        python bench/full/report.py A B instead.
    """)
    pr.doc(p,'Stages.kill',"""
        Take a snapshot of the named stages' live process trees. Try TERM
        and, three seconds later, KILL on the listed pids. Wait for the stages.
    """)
    pr.arg_help(p,'--prefix-gb',"only the dump's first N GB (shard 0's head)",
                'Sample an initial range of N decimal GB. Leave room at the end and include both sets')
    pr.arg_help(p,'--windows','K evenly spaced windows of whole blocks across the dump',
                'Sample K ranges at evenly spaced centres and keep whole lines')
    pr.arg_help(p,'--window-mb',"each window's MB (default 32)",
                'Requested width per window in decimal MB (default 32). Allow for cuts at both ends')
    pr.arg_help(p,'--out',"the results' directory (default CACHE/results/NAME)",
                'Use a fresh directory for the records (default CACHE/results/NAME)')
    pr.arg_help(p,'--disk-factor',"the peak disk beside the dump, over its bytes (default {DISK_FACTOR})",
                'Allowance for work files as a multiple of the dump size (default {DISK_FACTOR})')
    pr.arg_help(p,'--digest','hash the published files after the run (untimed)',
                'Hash the build branches’ Parquet paths and contents after a successful run (default on, untimed)')
    pr.arg_help(p,'--keep-dump','streaming: cache the dump it fetched, for local runs',
                'Move a successful stream into a vacant cache path. Use one file system for work and cache. A whole dump then needs fetch for metadata')
    pr.arg_help(p,'--connections','streaming a scaled dump: its connections (1-3)',
                'Connections for a scaled stream (1 to 3). A whole download uses WIKIDATA_DUMP_CONNECTIONS')
    pr.comments(p,55,62,"""
        Disk allowance for the work beside the dump. At the reference
        size from 20261019, 2.9 times the bz2 is about 300 GB. Add the
        dump for a stream, and the margin for a whole input. See the
        October 25 release-critical-path journal for the sizes behind
        the estimate. Check free space and the layout of this run.
    """)
    pr.comments(p,529,530,"""
        Copy the stand-in logs. Outside the timed work, check metadata
        of surviving placements and optionally hash build-branch Parquet.
    """,'        # ')
    p='bench/full/splice.py'
    pr.doc(p,'',"""
        Make a smaller bz2 dump from byte ranges of a Wikidata dump.

        splice.py OUT.json.bz2 --release R (--prefix-gb N | --windows K --window-mb W)
                  [--from-file DUMP] [--connections C] [--log NET.jsonl] [--meta META.json]

        Choose a prefix for the beginning of the dump. It can miss an entire set.
        To sample more of the dump, choose K windows of W decimal MB centred at
        (i + 0.5)/K of the file, starting at i = 0. Keep windows apart and allow
        room for the last cut. Neither method guarantees a representative sample.

        A byte range can start in the middle of a compressed block. And an entity
        line can cross a block boundary. Look for successive 48-bit block markers
        at all eight alignments. For a range starting away from zero, decode from
        the first marker through the first newline and discard text through that
        newline. Hold back up to four blocks at the end and keep text through the
        last newline. These cuts assume a single stream with the expected brackets,
        commas and one entity per line. Short ranges can fail.

        Keep interior blocks in their compressed form. Compress the cut ends
        again and build a BZh9 stream with the combined CRC. A successful decode
        checks the new stream. The proportion re-encoded depends on the ranges.

        Read from --from-file or by HTTP ranges. For the latter use 1 to 3
        connections (default WIKIDATA_DUMP_CONNECTIONS or 2). The log records
        pieces when taken in order. A later piece may already have arrived.
        Write OUT.json.bz2.part and rename it at the end. This lets the split
        follow the growing file when invoked by run.py.
    """)
    pr.doc(p,'blocks',"""
        Yield the bits and length between each consecutive pair of block
        markers in the supplied pieces. The final marker has no partner.
        `start` is unused. No search for an end-of-stream marker here.
    """)
    p='bench/full/standin.py'
    pr.doc(p,'',"""
        Answer supported Hub operations from root/{owner}__{repo}/{revision}.

        Prefer hard links for file paths and copy on link failure. A byte
        upload may write the bytes directly. Read single files in place.
        A snapshot can reuse matching local files. The run checks the last
        placement per destination still present, by inode, size and mtime.

        Log logical operations, files and bytes. No Hub transfer takes place.
        Local work including hashing contributes to the run's time. A request
        for a file's SHA256 can reuse a result keyed by device, inode, size
        and mtime. Concurrent misses can compute the same digest. The hash
        log covers just this part of the cost.

        hook/sitecustomize.py installs the import hooks when BENCH_FULL_HUB is
        set. run.py also sets Hub offline mode and a loopback endpoint.
    """)
    pr.doc(p,'LocalHub._place',"""
        Put `src` at `dst` via a temporary path. Try a hard link, copy on
        link failure, then replace the destination and record placement.
    """)
    pr.doc(p,'LocalHub.snapshot_download',"""
        Select files by pattern, skipping .part files. Reuse an existing
        destination if it is the same file or has matching size and SHA256.
        Place the rest and count their sizes in the download log.
    """)
    pr.doc(p,'_tree_cpu',"""
        Start with RUSAGE_CHILDREN. Add CPU from visible descendant
        processes including work they have reaped. Changes over a step
        can include concurrent workers. Unreadable Linux children files
        can hide live workers from the sum.
    """)
    pr.doc('bench/full/hook/sitecustomize.py','',"""
        Install the stand-in and spans for Python commands that load this
        file on startup with BENCH_FULL_HUB set. The harness adds this
        directory to PYTHONPATH. Isolated interpreters ignore PYTHONPATH.
    """)
    p='bench/full/monitor.py'
    pr.doc(p,'',"""
        Sample the stage processes and machine during run.py. Append one
        record per sample to timeline.jsonl. Allow for the time to collect
        the sample, especially when walking the work directory.

        - cpu gives the first eight aggregate /proc/stat counters. The report
          uses their changes over sampled windows to suggest a bottleneck.
          load gives the one-minute load average. mem_avail uses MemAvailable.
        - rss sums the resident bytes of each registered root pid and its
          observed descendants. rss_total sums over distinct pids in those
          trees. rss_max_proc takes the largest reading. Without readable
          /proc/PID/task/TID/children the observations can cover wrappers
          alone. Shared pages can count in more than one process. Short peaks
          can fall between samples.
        - free gives the work file system's available bytes. Where available,
          disk gives device bytes read, bytes written and milliseconds of I/O.
          net gives bytes received and sent across interfaces other than lo.
          These changes can include other work.
        - watch gives file sizes. lines counts newlines in tracked manifests.
          These samples date observations of progress.
        - du estimates allocated file bytes in the work tree, counting each
          inode number once. The next walk waits at least du_every seconds
          and at least twenty times the cost of this walk. Also walk at stop.
    """)
    pr.doc(p,'du',"""
        Sum allocated bytes in regular files reached below `root`. Count
        each inode number once, assuming one device. Skip symlinks and
        entries that raise OSError.
    """)
    pr.doc(p,'Monitor._count',"""
        Count newline-terminated records from the last complete offset.
        Restart at zero only when the file is now shorter than that offset.
        An equal-size replacement can leave the old count in place.
    """)
    p='bench/full/report.py'
    pr.doc(p,'',"""
        Build result.json and summary.md from a run directory, or compare
        two result.json files. See bench/full/README.md for units, sampling,
        the fixed four-core comparison and the linear projection by bz2 size.
    """)
    pr.doc(p,'post_checks',"""
        Check the last logged placement at each path still accessible, by
        inode, size and mtime. Count build-branch Parquet files and bytes.
        Optionally digest their relative paths and content hashes in order.
    """)
    pr.doc(p,'_at',"""
        Return the three manifest counts at the last sample at or before t,
        falling back to the first sample if t precedes it.
    """)
    pr.doc(p,'compare',"""
        Put the reported numbers side by side. For local and streaming runs
        compare the difference in elapsed time with the download duration.
        The caller must check comparability.
    """)
    pr.comments(p,16,20,"""
        Fixed four-core comparison from the October 2026 bench 17.12
        investigation. See bench/full/README.md for the recorded workload
        and how this differs from the measurements in a new run.
    """)
