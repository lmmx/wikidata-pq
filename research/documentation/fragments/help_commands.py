"""The last comment over each recipe is what a reader of 'just --list' sees."""
def populate(pr):
    p = 'Justfile'
    def label(heading, text):
        pr.change(p, '\n' + heading + '\n', '\n# ' + text + '\n' + heading + '\n', heading.split()[0])
    pr.change(p, 'lint: ty flake', '# Check types and run flake8\nlint: ty flake', 'lint')
    label('run:', 'Process and push the configured set. Can also finalise the earlier build')
    label('finalise:', 'Compact and sort the configured set. Can commit tables and upload cards')
    label('download:', 'Request local snapshots of the configured dataset repos')
    label('cards:', 'Render cards locally using the metadata and figures')
    label('card-stats:', 'Refresh card figures whose stored input digest is missing or stale')
    pr.comments(p, 18, 19, 'Replace .claude/loop.md with the coordinator instructions allowing releases')
    label('loop-mergeable:', 'Replace .claude/loop.md with the instructions leaving releases pending')
    label('loop-mode:', 'Show the first line of .claude/loop.md if available')
    label('flake:', 'Run flake8 on src/wikidata')
    label('ty *args:', 'Run ty check with optional arguments')
    label('t:', 'Run the type check with concise output')
    label('fmt:', 'Run ruff format in place on src/wikidata')
    pr.comments(p, 42, 43, 'Look up the latest dated dump listing for the selected format')
    label('download-dump release:', 'Download one dated dump and check its MD5')
    label('split-dump release:', 'Split one dump for both sets and normally finish routing')
    pr.comments(p, 53, 54, """
        The split follows the growing file. A download error can leave parts
        already processed. Check the recovery instructions before resuming.
        Download and split one dated dump concurrently
    """)
    pr.comments(p, 64, 66, 'Finish numbering the parts or route chunks from an older split')
    pr.comments(p, 70, 72, """
        Sets are main (wikidata-{table}) and scholar (wikidata-scholar-{table}).
        Use scholar to set WIKIDATA_SCHOLAR=1. Chunk inputs can be removed
        in the course of processing.
        Process one set and upload its tables in groups
    """)
    pr.comments(p, 76, 76, """
        The first main pass can stop before claims_labels. That table needs
        both sets' sorted labels and a later main pass can finish the work.
        Run one finalise pass for a set, including commits where ready
    """)
    pr.comments(p, 80, 80, """
        Supply the previous date for this set. Check existing tags first.
        An existing release tag skips the repo. Promotion works repo by repo.
        Promote one finalised set to main and update release tags
    """)
    pr.comments(p, 84, 97, """
        Start download-split and both followers. They use WIKIDATA_OVERLAP_WORKERS
        workers each (default 2), at nice +10. With early finalise enabled, main
        has priority at group close. Either run can finish first.
        After successful download-split and main, start finalise at nice +10.
        The default finalise-release-runs can run all three passes. Its scholar
        pass also waits for a successful scholar run. WIKIDATA_FINALISE_CROSS_RUN=0
        leaves just one early main pass. WIKIDATA_FINALISE_EARLY=0 leaves none.
        See docs/guide/release.md before resuming or promoting with `just release`.
        Follow a split with both uploads and by default finalise, without promotion
    """)
    pr.comments(p, 126, 133, """
        Start after routing, or after overlap-release. Revisit each run
        (scholar, main), then finalise main, scholar, main. Passes can overlap
        commits by default. WIKIDATA_FINALISE_CROSS_RUN=0 serialises the passes.
        Supply the same previous date to both promotions, main then scholar.
        Process and finalise both sets, then promote them
    """)
    pr.comments(p, 149, 154, """
        bench/full/README.md covers inputs, cache checks and space. For a
        local run, fetch with the same date and scale first. An existing pair
        of data and metadata is trusted. A stream includes download time.
        Time a release pipeline with an on-disk stand-in for Hub operations
    """)
    pr.comments(p, 158, 162, """
        If bench-data/ is missing, fetch and add the pinned worktree. Check
        the files against SHA256SUMS in either case. Use a new output path.
        auto leaves the request to the checkout (physical cores capped at
        four here, with logical fallback). Check the actual count in the log.
        Compare native decoder thread requests through the split
    """)
    pr.comments(p, 174, 176, """
        With the default scale, fetch first with `just bench-full fetch
        --release R --windows 24 --window-mb 25`. Compare published digests.
        Compare decoder requests on a cached input through finalise
    """)
    pr.comments(p, 180, 182, """
        The teams experiment in docs/journal/2026-10-30-bz2-threads-teams.md
        used an earlier decoder. The name does not select a plan.
        Compare auto and eight requested threads for eight rounds on cached windows
    """)
    pr.comments(p, 186, 193, """
        bench/bz2cap.sh checks the lock before starting. It expects 0.5.6
        by default. This checkout locks 0.5.35. A version override changes
        the comparison. Inspect plans before interpreting a new run.
        Run the version-gated cap experiment and bundle its evidence locally
    """)
    pr.comments(p, 197, 202, """
        The harness and candidate must be committed and reachable on origin.
        BASE defaults to the merge base with origin/master. Use a clean checkout.
        Six jobs in sequence, with the PR suite. `just submit bench-i9 PR`
        also archives a bundle and can post on the pull request.
        Run a workstation comparison and bundle the results locally
    """)
    pr.comments(p, 206, 210, """
        Use bench/i9-ladder.tsv order. Passing names selects a subset.
        Includes its own submission even when invoked directly. A failed
        step can be recorded and followed by the next.
        Run the version ladder and submit bundles and notices
    """)
    pr.comments(p, 214, 217, """
        Auto accepts compatible additions. Strict can halt with proposals.
        Review them before accepting and rerunning. An incompatible change
        can halt even in auto mode.
        Show the release's claims schema summary
    """)
    label('accept-schema release:', "Accept pending claims additions as a new version when allowed")
    pr.comments(p, 224, 225, """
        Requires a frozen set and no pending proposals. Review the diff
        before relying on the changes in another release.
        Write claims additions into src/wikidata/schemas and show the diff stat
    """)
    pr.comments(p, 230, 230, 'Move a listed SAE run to the end of runs.json and upload that file')
    label('gdb-run:', 'Run the configured pipeline under GDB with memory sampling and log output')
    pr.comments(p, 237, 237, 'Serve the docs or run another MkDocs command with docs/docs-packages.txt')
    p = '.just/submit.just'
    pr.comments(p, 1, 6, """
        Check gh auth, run a recipe and look for one new target/*/*.tar.gz.
        A failed run can still leave a bundle for submission. bench/submit.sh
        archives it on the evidence branch and can post to the recorded PR or
        #97. Retry a saved bundle with submit-bundle. bench-i9-ladder already
        submits its own bundles, as do the queue commands through their recipes.
    """)
    pr.comments(p, 8, 8, 'Run a recipe, then archive its new bundle and post a notice')
    pr.comments(p, 21, 21, 'Submit a saved bundle without running the measurement again')
    pr.comments(p, 29, 29, 'Wait for a signal, check out the entry, run and submit it, then normally suspend')
    pr.comments(p, 33, 33, 'Run and submit eligible queue entries, change checkout and normally suspend')

    p = 'bench/bz2cap.sh'
    pr.comments(p, 2, 17, """
        Historical cap trial for mibz2 0.5.6. The default BZ2_CAP_MIBZ2
        gate refuses the checkout with 0.5.35. A different version can
        select different workers, windows and kernels even at the same
        thread request. Look at plans.txt and record the machine and version.
        See bench/README.md and docs/journal/2026-10-30-bz2-threads-teams.md.
        Compare the requests auto,6,8,9 by default, eight rounds on 24 windows
        of 25 decimal MB at release 20261019. Run through finalise and check
        published digests. The historical invocations were
    """)
    p = 'bench/i9.sh'
    pr.comments(p, 2, 6, """
        Workstation comparison (`just bench-i9 PR [BASE]`). Run six jobs
        sequentially here, forward and reverse in each of three rounds,
        then combine them. See bench/README.md for the PR suite. This script
        does not pin cores. Environment, affinity and pipeline settings
        can still limit workers. Examples
    """)
    p = 'bench/i9-ladder.sh'
    pr.change(p, """# step is measured by this checkout's harness. Nothing about the decoder is set: each arm
# runs at the pipeline's defaults (the native decoder's cap of 4 threads).""",
              """# step is measured by this checkout's harness. This driver does not set decoder
# threads. Check each arm's checkout, the inherited environment and the split log.""",
              'arm defaults')
