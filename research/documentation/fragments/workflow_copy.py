"""Descriptions visible in the manual dispatch forms. Prose only.
Keep these suggestions separate from publication and runtime code.
"""
import json
fields={
    'bench':{
        'candidate':'After revision, by commit, branch or tag. Empty uses the dispatched commit. The harness comes from the workflow checkout.',
        'before':'Before revision. Empty uses the first parent of the after commit. Choose arms compatible with this harness.',
        'tier':'Workload. Quick uses four input files, full uses eleven and repeats the parts six times. Here that gives 5 and 42 pipeline parts.',
        'suite':'Checks. Full runs every section inline. PR runs the core and native test first and defers selected extras. Full workload with full checks can write a record.',
    },
    'bench-full':{
        'runner':'Runner label. Check free space on the work and cache disks. For a whole stream the current preflight asks for about 414 GB on the work disk.',
        'release':'Dump date in YYYYMMDD form, e.g. 20261019.',
        'scale':'Empty for the whole dump or use e.g. --windows 24 --window-mb 25. A short prefix can miss a set.',
        'source':'Local fetches or reuses a cached input before timing. Stream times download with the split.',
        'orchestration':'Overlap follows numbered parts. Serial runs scholar then main after the split. Finalise passes can overlap in either mode.',
        'cache':'Runner cache directory. A leading $HOME expands here. Use a separate directory for a different input.',
    },
    'bz2-threads':{
        'threads':'Comma-separated thread counts, including auto for the baseline with WIKIDATA_BZ2_THREADS unset. Use distinct counts.',
        'rounds':'Rounds per job. Leave empty for twice the number of arms to balance positions.',
        'full':'Empty for the quick split. For a larger input give options shared by fetch and run, e.g. --release 20261019 --windows 24 --window-mb 25.',
        'group_source_gb':'Only with full. WIKIDATA_GROUP_SOURCE_GB in GiB for each set. Empty uses release defaults. Actual group counts depend on source bytes.',
    },
    'run-signal':{
        'signal':'Set ready or hold, or request deletion of both. Ready leaves an existing hold in place. Check both tags afterwards.',
        'recipe':'Queue entry, e.g. bench-i9-ladder or bench-i9.pr230. Use a recipe or recipe.label. Start each part with a lowercase letter or digit and use lowercase letters, digits and hyphens.',
        'sha':'For ready, the 40 lowercase hex digits of the commit. The waiter also checks ancestry on the queue entry’s branch.',
    },
    'no-ai-attribution':{
        'sha':'Full 40-character commit id to check. This workflow can update the commit status and edit an associated open PR body.',
    },
}

def populate(pr):
    import yaml
    from propose import original
    for stem,choices in fields.items():
        p=f'.github/workflows/{stem}.yml'
        config=yaml.load(original(p),Loader=yaml.BaseLoader)
        args=config['on']['workflow_dispatch']['inputs']
        assert set(args)==set(choices)
        for k,v in choices.items():
            old=args[k]['description']
            assert len(v)<230 and '\n' not in v
            quote=lambda t:'description: '+json.dumps(t,ensure_ascii=False)
            pr.change(p,quote(old),quote(v),'input '+k)
    p='.github/workflows/bench.yml'
    pr.comments(p,1,11,"""
        Benchmark. See bench/README.md for workloads, checks and recording.
        Request three pairs of jobs, one in each order per pair. In a job
        compare both commits on one runner. Use each commit’s environment.
        A PR compares merge base and head. A push compares old and new tips.
        Scheduled and manual runs default to the candidate’s first parent.
        The check suite defaults to PR on a pull request and full otherwise.
        The workload defaults to quick in either case.
    """)
    pr.comments(p,53,53,'Full checks on the quick workload. Scheduled results are not recorded.',prefix='  # ')
    pr.comments(p,57,58,"""
        A new matching PR run can cancel the last. Separate unrelated
        labeling events. The finish job has additional recording conditions.
    """)
    pr.comments(p,194,195,"""
        Install external decoders and gzip tools. The current core split
        defaults to the native bz2 decoder. The comparison still uses lbzip2.
    """,prefix='      # ')
    p='.github/workflows/bench-full.yml'
    pr.comments(p,1,9,"""
        Manual dump benchmark. Local starts timing after fetch. Stream
        includes the download. Both replace remote dataset operations
        with local file operations and stop before promotion. See
        bench/full/README.md for samples, space and interpretation.
        Runner capacity and time limits can prevent completion.
    """)
    p='.github/workflows/bz2-threads.yml'
    pr.comments(p,3,8,"""
        Interleave decoder thread requests on each runner. Compare
        rounds within that job. Check the topology in machine.json
        before extrapolating to another machine. See bench/README.md.
    """)
    p='.github/workflows/site.yml'
    pr.comments(p,6,11,"""
        Deploy from master to gh-pages outside pull request events.
        The PR preview uses pr-preview/pr-<number>/. A PR close event
        can remove it. The jobs have separate selection conditions.
        The reference pages are Markdown. Benchmark history has a
        separate data generation step from the checkout and store.
    """)
    pr.comments(p,13,15,"""
        The preview job checks the Pages build type for legacy branch
        serving, not which branch is served. It also requires a same-repo
        PR. See the conditions on preview and deploy-branch below.
    """)
    pr.comments(p,22,25,"""
        Make the history JSON from bench-results before building. A
        completion event from Benchmark on master can run this workflow
        even when the benchmark failed or made no new record.
    """)
