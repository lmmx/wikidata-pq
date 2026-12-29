"""Proposed help for the two card generators, the earlier pull and operator scripts."""
def populate(pr):
    def doc(mod, name, text):
        pr.doc('src/wikidata/' + mod + '.py', name, text)

    doc('main', 'partition_chunk', """
        Record the partitions this chunk contributes to its group.

        Place claims and, on a release, entities as unsplit files. For the
        keyed tables keep the processed files for the group close and write
        a sidecar per input from the built index or the frame's key statistics.
        A table built by the split with no rows can have just its index.
        A release's claims_labels rows come later, at finalise.

        Record hashes of the inputs to group close before marking PARTITION.
    """)
    doc('cards', '', """
        Render the README of each dataset from the template for this set.

        Keep the text and examples with the template in CARD_TEMPLATES_DIR.
        Include the local partition metadata (DATASET_CARDS_METADATA) and
        figures (DATASET_CARDS_STATS) using these placeholders.

        - `{{configs}}` in the front matter lists the key directories and `all`.
        - `{{default}}` names the preferred config when present and `all` otherwise.
        - `{{release}}` gives the date for a release.
        - `{{key_examples}}` gives up to three large keys plus a further hyphenated key.
        - `{{sizes}}` gives totals, the largest keys and the full list.
        - `{{sample}}` shows fixed ids (card_stats.SAMPLES).
        - `{{languages}}` compares en and mul coverage for items (STATS_COLUMN).

        Check the figures' input digest where needed and some literal subset
        names. This does not run examples, check tags or verify the remote data.
        write_cards writes to RENDERED_CARDS_DIR. finalise can push changes.
    """)
    doc('cards', '_configs', """
        YAML for individual folders, except all, and a combined all config.

        Quote names so a loader cannot read e.g. no (Norwegian) as false.
    """)
    doc('cards', '_key_examples', """
        Take up to three keys by descending bytes, then name. Add the
        first remaining key with a hyphen if there is one.
    """)
    doc('cards', '_check_examples', """
        Check EXAMPLE_PATH and EXAMPLE_CONFIG matches for tables in metadata.

        E.g. `wikidata-labels/en/*` can match. A revision between table
        and slash, a variable or a different call spelling can escape this.
        `all` is always allowed as a config.
    """)
    doc('cards', 'render_card', """
        Fill one template from local metadata and figures.

        Require one configs placeholder. With keys present, every recognised
        placeholder in the template needs a value. Without keys use just
        the all config and the date for a release. Replace other known
        placeholders with empty strings. Unknown names matching PLACEHOLDER
        raise in both cases.
    """)
    doc('cards', '_card_revision', """
        Use the configured branch if found, otherwise the default branch.

        A missing branch alone does not establish promotion.
    """)
    doc('cards', 'push_card', """
        Upload README.md if changed. Return whether an upload was made.

        See _card_revision for the fallback to the default branch.
    """)
    doc('card_stats', '', """
        Figures and sample rows for the cards from the local copy in HUB_COPY_DIR.

        Look for selected ids in selected keys of labels, descriptions,
        aliases, links and claims_labels. In the four language tables count
        items (Q) and properties (P) with a row anywhere, in en, in mul, and
        in mul without en. A row can have a null value. In claims_labels the
        id is the ref. Unit URIs do not start with either prefix.

        For each prefix, flags run up to the largest number seen. A sparse
        set of high ids can still need large arrays.

        Reuse figures when the stored input digest matches. On recomputation
        compare the files, rows and bytes per key with local metadata, then
        write the results and input digest to DATASET_CARDS_STATS.
    """)
    doc('card_stats', 'inputs_digest', """
        Digest the table's metadata, sample specification, id column and
        prefixes. Files and the generated figures themselves are not hashed.
    """)
    doc('card_stats', 'current', """
        Check the stored input digest against current metadata and settings.

        Both entries must be present and nonempty. No file reads here.
    """)
    doc('pull/prefetch', '_chunk_is_complete', """
        Compare the local glob count with the number of state rows.

        Equal counts can hide a missing name or a truncated file.
    """)
    doc('pull/prefetch', '_choose_chunks_to_prefetch', """
        Consider up to max_ahead later chunks in the listing. Remove those
        with matching counts, then take the prefix that fits the GiB budget.

        Sum per-file estimates rounded to three decimals. A chunk missing
        just one file still contributes its full estimate.
    """)
    doc('pull/size_verification', '_list_all_files', """
        Cache the client's listing of the source data directory for this repo.
    """)
    doc('pull/size_verification', '_expected_sizes', """
        List chunk_N.parquet names and sizes from the cached directory listing.

        Keep the size in bytes and in GiB rounded to three decimals (size_gb).
        Pass chunk_idx to select a single number.
    """)
    pr.doc('scripts/release_eta.py', '', """
        Read a release's ledgers and local files without attaching to a worker.

        Run `python scripts/release_eta.py 20260928` from the repo root.
        Add a window in minutes after the date to change the default 30.

        Check down a fixed list until the first incomplete step. Dots after
        it mean unchecked. Other work can be under way or complete. There
        is no check of promotion.

        For processing, weight claims audit files by the part sizes in the
        set manifest. For compaction, count downloads (the total can use a
        Hub listing) and the source bytes rewritten. For sort, look for
        local files, then keys or bucket and part counts. Refs and
        claims_labels have ledger stages. Per-file refs and language groups
        give counts on some paths. Sidecars and direct parts can bypass them.

        Measure a rate between distinct recent event times. A gap between
        them counts, one after the last does not. A file can have an old mtime.
    """)
    pr.doc('scripts/release_eta.py', 'steps', """
        Pairs of display label and check in the order to inspect them.
    """)
    pr.comments('scripts/release_eta.py', 226, 226,
                'Late stages. Some paths also leave countable files.', '    # ')
    pr.doc('scripts/hub_audit.py', '', """
        Inspect both sets of one release via the Hub. Reads refs, listings
        and Parquet footers. Run `python scripts/hub_audit.py [RELEASE]`.
        Defaults to 20260928.

        On main and the build branch if still present, compare rows per
        key with local card metadata and check the numbers found in part
        filenames. Show earlier totals beside the main set. Tags are listed.

        The entity comparison needs data/route.jsonl. A split that did its
        own routing can leave that log empty. Check the two numbered manifests
        before interpreting ENTITIES SHORT, which reports either direction
        of a difference. Read the summary even on exit zero.
    """)
    pr.change('scripts/hub_audit.py','def routed() -> dict[str, int]:',
              '''def routed() -> dict[str, int]:
    """Sum only the older route log. A missing log raises on read."""''',
              'routed')
    pr.doc('scripts/bench_workers.py', '', """
        Historical worker-count trial on self-contained source chunks.

        `python scripts/bench_workers.py 20260928 [--set scholar|main]
        [--chunks 30] [--workers 1,2,3,4,6,8]`

        Each trial recreates a directory under releases/_bench_workers/.
        It links or copies the same sample of numbered parts there. Missing
        companions (built tables and indexes) can now stop the run. The
        group close is replaced with a local merge and discard. The threshold
        functions assigned below no longer decide when the group closes.

        Source MB count the parts alone. Compare wall time with the first
        worker count. CPU is machine-wide. Peak RSS is a sampled total over
        processes in the trial directory. Use an idle machine.
    """)
    pr.comments('scripts/bench_workers.py', 140, 140,
                'Earlier trials aimed for three groups. Only the close override still applies.', '    # ')
    pr.doc('scripts/test_partitioning.py', '', """
        Exercise the partition helper for one fixed filename in each table.

        Missing inputs are skipped. Even a successful table check can miss
        rows filtered during preparation. In production, partition_chunk
        calls place_unsplit directly on claims and release entities.
    """)
