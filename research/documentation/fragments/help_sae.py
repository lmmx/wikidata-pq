"""Help and inline notes for the optional SAE experiment and its reader."""

def populate(pr):
    p = 'sae/id_sets.py'
    pr.doc(p, '', """
        Count sets of external-ID properties in local claims to train a sparse autoencoder.

        Use non-deprecated external-id statements. Even novalue can give a
        property entry. In each file count distinct subjects per property.
        Add the counts and keep properties at or above --min-items. Give
        them indices, most frequent first, in id_properties.parquet.

        On the second pass, in each file take each subject's sorted set
        of retained indices. Count sets of size at least --min-ids. Combine
        identical sets across parts to write id_sets.parquet (set, items).

        These counts assume a subject's claims are together. The default
        claims planner does this for one set. Check other layouts before
        use. Each fragment of a split subject may count, or fall short.
        A subject can itself be a property.

            python sae/id_sets.py
            python sae/id_sets.py --min-items 100 --min-ids 3
    """)
    pr.doc(p, 'external_ids', 'Return distinct (id, property) pairs from non-deprecated external-id statements in the file.')
    pr.doc(p, 'wikipedias', 'Count link rows by id in local folders matching the wiki filter.')
    pr.comments('sae/id_sets.sh',2,5,"""
        Count the identifier property sets with two passes over claims.
        Write id_sets.parquet, id_properties.parquet and id_sets.stdout
        under sae/output/ or sae/output/releases/$RELEASE/ for a dated run.
        See sae/release.sh. Extra arguments go to sae/id_sets.py.
    """)
    p = 'sae/train.py'
    pr.doc(p, '', """
        Train a Matryoshka sparse autoencoder over sets of external-ID properties.

        Use sae/id_sets.py for the input. A row gives a binary vector.
        Hold out each distinct set with probability 0.01. Sample training
        sets with replacement, weighted by `items ** alpha`. At zero every
        set is equally likely. At one the probabilities reflect counts.
        Default alpha 0.75 gives a set occurring 100 times about 32 times
        the weight of a singleton occurrence.

        Use the Matryoshka BatchTopK trainer in dictionary_learning.
        See sae/README.md for the nested prefixes and activation threshold.
        The trainer writes trainer_0/ae.pt and config.json under --out.
        Save settings to run.json and draw 25 batches from the held-out
        pool using the same exponent. For an input of size n, count hits
        in the n largest reconstructed entries. Divide all hits by all
        input properties drawn. Also report activity and high decoder weights.
        With the locked trainer allow at least 1,252 updates. An empty
        held-out pool can fail evaluation after the model has been written.

            uv run --group sae python sae/train.py
            uv run --group sae python sae/train.py --samples 300e6 --k 12 --alpha 1
    """)
    pr.arg_help(p,'--groups','Matryoshka group sizes, broadest first (default 64 192 768 3072)',
                'Sizes of consecutive groups, starting with the first prefix (default 64 192 768 3072)')
    pr.arg_help(p,'--k','Active features per set, on average',
                'Top-k training budget per input, pooled across a batch (default 8)')
    pr.arg_help(p,'--samples','Sets drawn in all','Target for training examples used in updates, rounded up to whole batches')
    p = 'sae/export.py'
    pr.doc(p, '', """
        Encode the distinct training inputs and describe features from a saved model.

        Encode all sets on the selected device using the saved threshold.
        Count sets, subject occurrences and co-activations. An active feature
        outside group zero gets a parent in an earlier group by the largest
        co-activation count weighted by subject occurrences. The winning
        count can even be zero. There can be many roots.

        Write features.parquet with group, label (three largest decoder
        weights), leading properties and weights, counts, parent, parent
        share and examples. --find prints features giving the specified
        properties large decoder weights.

        Use the same input parts and indices for the pass matching subjects
        to codes. Write id, features and activations to codes.parquet.
        --no-items skips this pass. If codes are present, choose examples
        by local Wikipedia links among subjects with this feature in their
        three strongest activations.

            uv run --group sae python sae/export.py --find P2812 P4215
            uv run --group sae python sae/export.py --no-items
    """)
    pr.arg_help(p,'--no-items','Reuse codes.parquet','Skip code generation. Existing codes can supply examples')
    p = 'sae/neighbours.py'
    pr.doc(p, '', """
        Find neighbours of a coded subject in the local model output.

        Multiply each activation by log(code rows / occurrences on this
        feature). Find candidates sharing at least one of the seed's
        heaviest features (eight by default). For these candidates compare
        the full weighted codes by cosine, assuming nonzero norms. Group
        the winners by the feature with the largest dot-product contribution.

        Use a Q id or an exact English label. A long code can decide an
        ambiguous name. For example, with the default Python output paths,

            uv run --group sae python sae/neighbours.py Q846780
            uv run --group sae python sae/neighbours.py "Kalman filter" --top 50
    """)
    pr.doc(p,'seed_id',"""
        Keep a Q id as given. For exact English label matches choose
        the longest feature list, then the smallest id in string order.
    """)
    p = 'sae/publish.py'
    pr.doc(p, '', """
        Build local tables and model files for the reader in space/.

        See sae/dataset_card.md for columns, nulls and example queries.

        - features includes rarity weights, children counts and up to
          40 Q ids with the largest weights per retained feature.
        - items has codes in string id order. Q-valued P31 supplies kinds.
          For Q subjects without these kinds, use P279 parents if present.
        - postings has the retained Q codes by feature and numeric id.
          Limit by weight before sorting when requested. Round each weight
          divided by its code's norm to an integer on the scale 0 to 65535.
          Scoring only selected features can omit terms. Quantisation can
          move a score in either direction.
        - classes follows parents above the kinds. members lists direct
          links for coded subjects, preferring P31 on duplicate pairs.
          A numeric id can be null for a non-Q subject.
        - names indexes lowercased labels and selected aliases of catalogued
          subjects, including subjects without codes. It does not say why a
          code is missing.
        - Copy id_properties.parquet and the model files under --out.

        The browser uses row group ranges to narrow the search. This
        command writes files locally. See sae/upload.sh for publication.

            python sae/publish.py
    """)
    pr.doc(p,'write',"""
        Write Parquet with zstd and version 2 data pages. Request dictionaries
        for columns without an explicit encoding. Row group size is a target.
    """)
    pr.arg_help(p,'--postings','Items kept per feature (default all)',
                'Maximum Q postings per feature by weight (default 0 keeps all)')
    pr.arg_help(p,'--zstd-level','zstd level (default 9; 19 is 3-10%% smaller and about 15 times slower)',
                'zstd level (default 9). Compare size and elapsed time on the same input')
    pr.change(p,'ZSTD_LEVEL = 9  # level 19 saves a further 3-10% and writes about 15 times slower',
              'ZSTD_LEVEL = 9  # See --zstd-level to measure another setting.', 'compression')
    pr.comments(p,340,342, """
        Index the selected labels and aliases for prefix search. An id
        can have an entry here even if it has no code.
    """, '    # ')
    pr.comments('sae/upload.sh',2,6,"""
        Check the run list, seven nonempty Parquet footers with consistent
        row totals and the presence of model weights and config. This can
        miss damaged data pages or a mismatched model.
        Upload the run directory, then README.md and runs.json at the root.
        The first upload can succeed without the second. Requires write access.
    """)
    pr.comments('sae/upload.sh',20,21, """
        Check the seven named tables and two model paths before either upload.
    """)
    pr.change('sae/neighbours.sh', 'image moment (one feature: a thin item)', 'image moment (one active feature in v0, three in v1)', 'seed note')
    p = 'space/data.js'
    def comment(a,b,value,spaces=0):
        pr.comments(p,a,b,value,' '*spaces+'// ')
    comment(1,7,"""
        Use hyparquet with the supplied reader and compressors in the page
        or Node. Load features and classes in full. Use footer statistics
        for the other tables, then filter the rows in the chosen groups.
    """)
    comment(12,17,"""
        Request the last MiB. For larger files the initial response must
        supply that suffix. Later reads can slice a whole-file response.
        Reuse a returned URL. Use Expires if present, otherwise 30 minutes,
        with a one-minute margin. On an unsuccessful HTTP response try
        once more at the original URL. A rejected fetch can still escape.
        Keep the opening span and at least the latest fetched span.
    """)
    pr.change(p,"// the most bytes kept from a file's earlier requests",
              '// target excluding the opening span, a single later span can exceed this', 'span budget')
    comment(76,76, "Cache each file's open promise, even on failure.", 2)
    comment(116,117, """
        Request adjacent spans together for groups where the requested
        columns account for at least 80% of the byte span.
    """,2)
    comment(129,130, """
        Read groups in parallel and concatenate in the supplied group order.
        Skip absent columns. JS numbers can lose precision on large integers.
    """,2)
    comment(148,148,"Read all classes. A failed read also returns an empty list.",4)
    comment(158,159,"""
        Direct coded members. A failed read also returns an empty list.
        A null numeric id can come through as Qnull.
    """,4)
    comment(174,180,"""
        Use a lowercase prefix. Within up to maxGroups matching groups,
        rank exact keys first, then codes, then Wikipedia counts. Another
        exact name can lie beyond the groups read. Optionally use aliases.
        With room, also try shorter prefixes and match the other words
        in the description. Deduplicate by id before returning results.
    """,4)
    comment(203,203,'Use the lowercased label to select groups and look for the id.',4)
    comment(213,213,'Read groups whose ranges overlap the requested ids, then filter on id.',4)
    comment(222,229,"""
        Pack the feature's Q numbers, normalised weights and kinds in
        typed arrays. Current files use unit16 and numeric id order.
        Older files can supply unit or weight and norm. With a finite
        limit, only the first overlapping group is read. There can be
        fewer matches and these need not have the largest weights.
    """,4)
    pr.change(p,'// rank order: the first row group leads',
              '// first overlapping group only', 'finite postings')
    comment(254,254,"""
        Intended to drop old postings. The promise race can count even a
        resolved read as zero. Do not rely on this as a cache bound.
    """,2)
    comment(295,295,'Target count, excluding the separate file buffers. See trimPostings.')
    comment(339,344,"""
        Choose the heaviest eligible seed features (up to top). For each
        other Q id in their postings, sum seed weights times stored
        normalised weights, then divide by the seed's full norm. Terms
        outside the selection don't contribute. Postings can be rounded.
        The shared positions use a 32-bit mask. Use top <= 32, limit > 0.
        Apply keep in score order. Report progress as the lists arrive.
    """)
