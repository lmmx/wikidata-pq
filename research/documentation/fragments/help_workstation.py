"""Workstation submission and queue copy. Preserve the actions and return codes."""
def populate(pr):
    p='bench/submit.sh'
    pr.comments(p,2,15,"""
        Archive a local workstation bundle on evidence and post a notice.
        Supply the original path, including the recipe directory.

            bash bench/submit.sh target/bench-i9/20261107T100854Z.tar.gz

        Run id = parent directory name + / + basename without .tar.gz.
        Use the basename as the directory inside the archive too. Read
        meta.txt there. Check the second field on the first pr entry. A positive
        decimal number without leading zeros selects that issue or PR.
        Otherwise, including missing metadata, use #97.

        The archive must be smaller than 95 MiB. With an existing path
        require the same Git blob. Look for a run and SHA-256 marker on
        the selected target before posting. These are separate steps.
        If the notice fails the archive can already be published. Keep
        the bundle at the same path and retry with just submit-bundle.
        Check the notice and archive before retrying a concurrent attempt.
    """)
    p='bench/bundle.sh'
    pr.comments(p,2,6,"""
        Bundle DIR next to it as DIR.tar.gz, replacing an existing
        tarball of that name. GNU find -size -50M takes regular files
        up to and including 49 MiB. Leave symbolic links out. Print
        the absolute path and du -h disk usage. Check the contents
        before sharing. This step alone does not submit the archive.

            bash bench/bundle.sh target/bench-i9/20261107T100854Z
    """)
    p='bench/i9.sh'
    pr.comments(p,17,20,"""
        After the initial checks, create target/bench-i9/<UTC stamp>.
        Write metadata, console output, suite, job files, summary and
        outcome as far as the attempt gets. On exit try to make a bundle.
        Look for COMPLETE, PARITY FAILED or INCOMPLETE with the step.
        A submission wrapper can publish a failed run too.
    """)
    p='bench/await-submit.sh'
    pr.comments(p,2,45,"""
        Workstation waiter, adapted from lmmx/mibz2. See bench/README.md.
        This command can change the checkout, submit evidence, post notices
        and suspend the machine.

            just submit-when-ready ENTRY BRANCH [--no-suspend] [--hours N] [--args A,B]
            bash bench/await-submit.sh ENTRY BRANCH [options]

        Use a recipe name or recipe.label, e.g. bench-i9.pr230 with --args
        230. The label distinguishes queue entries. Only the text before
        the dot selects a recipe. Run just submit RECIPE [args] except for
        self_submitting entries such as bench-i9-ladder. Use comma-separated
        arguments. Notices to #97 are best effort. AWAIT_SUBMIT_NOTICES=0
        suppresses these notices, leaving recipe submissions enabled.

        Poll origin for ready/ENTRY and hold/ENTRY at five-minute intervals.
        Allow eight hours by default. Use --hours 0 to skip the wait. On
        seeing ready, take its target (peel annotated tags), check for a
        clean tree and branch ancestry and check out that commit detached.
        A hold seen in either lookup stops the attempt. A failed final
        lookup or removal of ready does not cancel it.

        Keep logs and markers in wikidata-pq/workstation under an absolute
        XDG_STATE_HOME, else under ~/.local/state. Create ran/ENTRY-SHA
        before running. An existing marker here prevents another attempt,
        including after failure. Changing the state directory or removing
        a marker can allow another attempt at that commit.

        Normal outcomes are 0 (command succeeded), 1 (command failed),
        3 (hold), 4 (timeout) and 5 (refused). Each goes through finish,
        which normally attempts suspension after 30 s. --no-suspend skips
        that step. Argument or setup errors can exit earlier.
    """)
    pr.comments(p,115,116,"""
        Print origin’s matching refs. On a failed lookup the caller
        captures the diagnostic along with any output.
    """)
    pr.comments(p,167,167,'Reserve this entry and commit in this state directory before running.')
    p='bench/run-queue.sh'
    pr.comments(p,2,27,"""
        Workstation queue, adapted from lmmx/mibz2. See bench/README.md.
        Use a dedicated checkout and run one queue at a time. This can
        check out other commits, submit evidence and suspend the machine.

            just workstation-queue [--no-suspend] [--hours N] [--wait H]

        Read the entries and waiter from origin/master. In file order
        invoke each waiter with --hours N (whole hours per entry, default
        zero). It checks ready and hold tags, the branch and the marker for
        this state directory. After a pass with a command success or failure
        look for new eligible entries, up to ten passes including the first.

        --wait H also polls for new work after these passes, even for an
        empty queue. Allow fractional hours. Poll every five minutes by
        default. A new batch restarts this clock. Leave out --wait for
        no such polling. The separate --hours can still cause waits.

        Keep logs and ran markers in wikidata-pq/workstation under an
        absolute XDG_STATE_HOME or else ~/.local/state. Check the summary.
        A waiter returning 1 sets the queue’s failure status. A refusal
        or timeout can leave it zero. Finally try to return to master,
        fast-forward and, unless --no-suspend, suspend after 30 s.
    """)
    p='bench/workstation-queue.txt'
    pr.comments(p,1,3,"""
        Entries in workstation order. See bench/README.md before running.
        just workstation-queue reads origin’s master, checks for eligible
        work, can submit evidence and normally attempts suspension. Each
        entry and ready commit has a marker in the chosen state directory.
    """)
