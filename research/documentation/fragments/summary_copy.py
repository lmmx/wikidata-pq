"""Draft textual edits to the generated comparison. Line numbers are at the audit base.
The checks keep machine-readable fields, arithmetic, substitutions and marker syntax.
"""
from textwrap import dedent,indent

def populate(pr):
    from propose import lines,original
    p='bench/combine.py'
    base=original(p)
    def block(a,b,text,why):
        s=lines(base,a,b)
        spaces=len(s)-len(s.lstrip())
        pr.change(p,s,indent(dedent(text).strip('\n'),' '*spaces),f'{a}–{b} {why}')
    def line(a,*pairs,why='summary wording'):
        old=lines(base,a,a)
        s=old
        for pattern,replacement in pairs:
            assert s.count(pattern)==1,(a,pattern,s)
            s=s.replace(pattern,replacement)
        pr.change(p,old,s,f'{a} {why}')

    # The table headings are display strings. Everything to their right stays as it was.
    for i,row in enumerate(lines(base,24,124).splitlines(),24):
        s=row
        s=s.replace('measured, end to end: CPU','measured CPU sum').replace('measured, end to end: wall','measured wall sum')
        s=s.replace('ETA, a release','serial ETA').replace('measured, end to end, with the claims refs: ', 'stage sum plus claims refs, ')
        s=s.replace('split + pipeline', 'split and route + pipeline')
        s=s.replace('peak RSS, split then each set\'s pipeline: every process', 'sampled peak RSS, sequential, visible processes')
        s=s.replace('peak RSS, split and both sets\' pipelines at once: every process', 'sampled peak RSS, concurrent, visible processes')
        s=s.replace('peak RSS, all processes','pipeline, peak sampled sum of RSS').replace(': all processes',', visible processes')
        s=s.replace('measured, both sets\' pipelines at once, pushes','measured, split and both pipelines, pushes')
        s=s.replace('over a 7 MB/s link','over a simulated 7 MB/s link').replace('over a 60 MB/s link','over a simulated 60 MB/s link')
        s=s.replace('a misfit chunk (c0 with a reference\'s coordinate)', 'misfit test (added reference coordinate)')
        s=s.replace(' (MB, until merged)',' (size of rewritten file)')
        s=s.replace('wall, with finalise','pipeline + first finalise, wall').replace('("wall", "wall",','("pipeline, wall", "wall",')
        s=s.replace('"CPU, split", "split_cpu_total"', '"CPU, split and route", "split_cpu_total"')
        s=s.replace('"split: split"', '"split command, includes routing here"').replace('"split: route"', '"separate route command (second call here)"')
        s=s.replace('peak RSS, split"', 'peak sampled RSS, split or route"')
        s=s.replace('CPU, split from gz', 'CPU, split from gz and route')
        s=s.replace('throughput (entities/s)', 'pipeline throughput (entities/s)')
        s=s.replace('CPU, all processes', 'pipeline, total CPU')
        s=s.replace('disk used, peak rise','filesystem used, peak sampled rise').replace('device bytes written', 'writes to the device, including other activity')
        if s!=row:pr.change(p,row,s,f'{i} metric labels')
    line(199,('"MB"','"MiB"'),('"GB"','"× 1,000 MiB"'),('"TB"','"× 1,000,000 MiB"'),why='binary input, decimal display factors')

    block(451,454,r"""
        return ["", f"**Add the split and route.** The sample’s three measured stages together took "
                f"CPU {pair('measured_cpu', 1)} ({change_of(rounds, 'measured_cpu')}), wall "
                f"{pair('measured_wall', 2)} ({change_of(rounds, 'measured_wall')}). CPU for split and route "
                f"{pair('split_cpu_total', 1)}, pipeline {pair('cpu_total', 1)}, first local finalise {pair('finalise_cpu', 1)}. These sums stop before claims refs."]
    """,'summed stage times')
    block(485,488,r"""
        "", "**Which savings would carry over?** Suppose a change moves work from the pipeline into the split. "
        f"The two stages use different scale factors. The rates below use {after}’s figures. They give approximate "
        "seconds in the serial estimate per CPU second here with the other inputs held fixed. A rate for a whole stage can include fixed work.", "",
        "| stage | sample | scaling assumption | rate | serial ETA |", "|---|---|---|---|---|",
    """,'interpret the scaling table')
    line(489,('its CPU time a byte of the slice\'s bz2','CPU per bz2 byte in the slice'))
    line(490,('× the dump\'s','× the reference dump’s'),('over {cores} cores','divided by {cores}'))
    line(497,("a release's starts,","reference starts,"))
    line(501,(', the claims files placed among it (the split builds them)',', including placements and any build below display precision'))
    line(507,("its time per key as measured; its CPU time per source byte (3× the","fitted fixed term plus variable CPU per source byte (extra CPU at 3× the"))
    line(508,("rows less the first run) × the release's size, the claims' bytes","rows over two extra copies, adjusted for worker and file costs where available). Scale claims by bytes"))
    line(510,("and the release's claims workers' starts, over {cores} cores","plus estimated claims starts. Divide variable work and starts by {cores}"))
    line(511,("; the other tables' per-file stages × the release's files",". Other tables, cost per file × projected files"))
    line(517,(" a CPU-s per byte"," for work per byte"))
    line(1370,(' MB of source',' MB of input Parquet'))
    line(1372,(" chunks{size}"," configured chunks{size}"))
    line(1376,(" wall time"," implied wall time. The score uses pipeline + first local finalise where present in all arms and rounds, otherwise pipeline alone. The split can change the chunk count. It excludes split and route."))
    line(1388,("**Full Wikidata ETA:**","**Serial estimate at release scale**"),("({change}):","({change}). Stages in sequence,"))
    line(1391,("The ETA by runner CPU, and how it is made","How the sample gives this estimate · assumptions and runners"))
    block(1392,1404,r"""
        f"**Scale.** Use {RELEASE}’s {RELEASE_ENTITIES:,} entities and the benchmark’s worker settings. "
        f"The first runner reports {rounds[0]['machine']['cores']} logical CPUs. Those counts can differ. "
        "Scale the pipeline’s elapsed time by its estimated increase in CPU work. Ask separately how many "
        "claims need building there, how many workers start and how many entities pass through.\n\n"
        f"**Finalise.** Use {RELEASE} for the reference size, with additional assumptions below. "
        "How much longer does it take to process three copies? Use both runs to fit a fixed term and "
        "a cost per source byte. Allow separately for files, starts and table sizes where available. "
        f"The largest relative difference between fitted and measured wall at 3× across the arm and round means is {100 * max(fits):.0f}%. "
        + ("That input also helped set the rates. This is no test on an independent release.\n\n"
           "**Split.** Include split and route on the sample’s reconstructed dump. Use compressed bytes "
           "from 20 October 2026 to project the work. All three stages run in sequence in this estimate. "
           "It leaves out transfers. If the overlap check ran, compare the separate schedules below.\n\n"
           if has_split else
           "This estimate leaves out split, route and transfers.\n\n")
    """,'expose the inputs to the fit')
    block(1412,1414,r"""
        + "\n\n**Runners.** Compare arms within a job. The table groups those jobs by CPU model. "
        "It shows the estimates in time units so you can see the variation between machines.", "",
        "| runner CPU | jobs | ETA, before | ETA, after | pipeline, before → after | finalise, before → after |",
    """,'remove unproved ceiling on runner variation')
    block(1475,1479,r"""
        note = ("**Reading the main table.** Each arm gives its mean across rounds ± sample standard deviation. "
                "On this workflow, a round averages two jobs, one in each order. The bold difference uses the "
                "displayed arms’ underlying means. For a percentage, take after / before in each job, the geometric "
                "mean of the two positive ratios, then the mean over rounds. Speed above uses the reciprocals. "
                "The ± on a percentage gives a 95% t half-width in percentage points (rounded factors, held at "
                "2.26 from ten rounds). A multiple can replace a large percentage.\\n\\n"
                "A blank can mean equal displayed values (=), no absolute difference in any round or an interval "
                "including no change. Nonpositive ratios use arithmetic averaging within a pair. Missing ratios can "
                "fall back to dividing the arm figures, then to using fewer rounds. A displayed zero width can reflect rounding. One ratio "
                "gives no scatter estimate. Without any ratio you can see a signed difference alone.\\n\\n"
                "RSS and disk use MiB with the multiplier shown. Samples can miss peaks and children. "
                "A sum of RSS can count shared memory more than once.")
    """.replace('\\\\n','\\n'),'differences versus ratios')
    line(1485,('One round.', 'One round. No estimate of scatter even where ±0 is printed. In the main table, = means the two formatted figures match. RSS and disk use MiB with the multiplier shown.'))
    line(1486,('**Runners:**', '**CPUs across jobs**'))
    line(1487,('"; {m', '". First record, {m'),(' cores, ', ' logical CPUs, '),(' GB, Python',' GiB, Python'))
    line(1489,('**Packages, {after}:**','**Packages, {after} (changed entries present here)**'))
    line(1490,('**Data:** the 11 chunk files, SHA256SUMS hashing to', '**Input manifest** · SHA-256 prefix of SHA256SUMS (covers more files than quick uses)'))
    line(1495,('Parity, {after} against {before}</summary>', 'One parity report, {after} against {before}. For a failed pair check both job files. This can show the passing half.</summary>'))
    line(1513,(" chunks, 0 rounds"," configured chunks, 0 rounds"))
    line(1516,("its figures from its own run in the results store", "stored figures, mean ± sample standard deviation if available"))
    line(1517,("until this run's rounds measure it again","while waiting for the first comparison. RSS and disk use MiB with the multiplier shown."))
    line(1446,("measured in this run","no round marked wholly cached"))
    line(1447,("an earlier measurement of the same pipeline on the ","marked cached by the local harness for the "))
    line(1448,("same CPU model, from the results store; otherwise measured in the run","same CPU model. Check raw jobs for partial reuse and compare the cache inputs"))
    line(1348,(", by the coordinate rule: {after}'s claims are {before}'s but for the cells the rule moves ",", with the coordinate rule. Compared {after} with adjusted {before}. Reported moves "))
    line(1349,("and every other value is the same","with matching fingerprints where required"))
    line(698,("per byte (the run on three times the rows less the first; what the ETA scales)","extra CPU for 3× the rows less the first run"))
    block(712,714,r"""
        out = ["", "**Which stages took CPU?** For dump, claims_build and claims_refs take thread CPU. For other timed functions take process CPU. Subtract nested "
               "timed calls. Shares use the instrumented sum. Different clocks and unobserved calls limit this breakdown. A missing stage contributes zero. "
               "The display substitutes 1 s for a zero total. Percentages in the change column use ratios of "
               "the two stage means within each round, then average across rounds.", "",
    """,'zero fallback and phase changes')
    block(774,776,r"""
        out = ["", f"**What filled the elapsed time?** `timeline.py` shows elapsed time and average CPUs busy "
               f"across the machine (out of {cores}, including work outside this job). Idle gives core-seconds "
               f"left from {cores} × elapsed after that work. Short and missing stages can be omitted.", "",
    """,'machine counters')
    line(788,('per byte: 3× the rows less the first run','difference between the runs, 3× less 1×'))
    line(792,('({after})</summary>', '({after}). Last gap is time between the last two finishes, or the span for a single job. It can include idle time.</summary>'))
    line(793,('last alone','last gap'))
    line(1255,("**Checks:** {tier}{forced}: the timed core and parity, then ","**Checks** · {tier}{forced}. Read “ran” as the section status. A missing status also defaults to “ran”. Look for each measurement and parity result. Core and parity, plus "))
    line(1272,("**The PR tier is slow:** its median over the last {latency['runs']} pull request runs is","**PR timing** · The median over {latency['runs']} qualifying PR runs is"))
    line(1273,("from a run's start to its figures","from workflow start to last successful PR comment step"))
    block(1274,1276,r"""
        f"{duration(latency['limit_s'], 0)} limit (target {duration(latency['target_s'], 0)}). Check the "
        "section durations and job starts. See “Keeping the PR tier fast” in bench/README.md.", ""]
    """,'latency causes')
    line(1313,("Section durations: the PR tier {t(mean(head))} a job, setup to its figures (the slowest ","Section durations · From setup through parity and inline checks, mean {t(mean(head))} per timed job (maximum "))
    block(1316,1318,r"""
        f"Elapsed times from {len(halves)} jobs with timing data. Each arm averages available figures. "
        "The job column shows the mean and maximum. For arm sections it adds both arms and counts a missing "
        "time as zero. Tier gives the usual selection. The full suite runs its checks inline. PR extras follow the initial results.", "",
    """,'timing sample')
    line(1320,("setup: checkouts, data, decoders, environments","setup to entry into ab.py"))
    line(1321,("the timed core: split, pipeline, finalise, finalise 3×, claims_labels, claims refs","core including warm-up, both finalise runs, refs and claims_labels where supported"))
    line(1322,("parity: both arms' outputs fingerprinted and compared","parity step"))
    line(1326,("the PR tier: a job's start to its figures","setup through core, inline checks and parity"))
    line(1327,("a job's start to its last section","from setup through deferred work if timed"))
    line(1329,("; the median of the last {latency['runs']} pull request runs' (this one among them), ",". Median over {latency['runs']} qualifying PR runs including this one, "))
    line(1331,("This run's PR tier: its figures {duration(latency['this_s'], 0)} after the run started (its ", "Last successful PR comment step completed {duration(latency['this_s'], 0)} after workflow start ("))
    line(1332,("last job's, queueing included","including waits since then"),("}; over ","}. Above "))
    # Keep each substitution in the existing order. Insert paragraph breaks
    # inside the literals so the disclosures remain local to their own figures.
    line(288,('{a}: {told}','{a} · {told}'))
    line(289,('{sp:.0%}','{sp:.2%}'),('{sp3:.0%}','{sp3:.2%}'),
         ('rows a spill flush','claims rows per recorded flush'),why='keep a small spill visible')
    block(291,292,r"""
        return ("**How much sorting did that exercise?** Medians, first pass and triple pass respectively. "
                + " · ".join(told) + ". The flush figure divides spilled claims rows by flushes across the run. A missing rate contributes zero to the median. ") if told else ""
    """,'paired order of measurements')
    block(307,316,r"""
        out += (f"\n\n**Starting processes for claims.** The two finalise passes give "
                f"({arm}) {mean('claims_workers'):.0f} and {mean('claims_workers_x3'):.0f} observed workers. "
                f"Estimated CPU outside their jobs averages {mean('claims_worker_cpu'):.2f} s per worker "
                f"({mean('claims_worker_startup_cpu'):.2f} s to first job). The fit takes overhead out of the "
                "extra cost per byte. To put it back at release scale it uses an older assumption of one start per "
                "job, though a heavy worker can now run several. The estimate charges for "
                f"{mean('release_claims_workers'):,.0f} starts ({RELEASE_CLAIMS_WORKERS['main']} from a main sort, "
                f"{RELEASE_CLAIMS_WORKERS['scholar']} for scholarly and an allowance for idle workers), "
                f"adding {duration(mean('release_claims_workers_eta'), 0)} to finalise. Including these costs "
                f"in the rate per byte instead (bench 8 model) gives {eta8(before)} → {eta8(after)}. ")
    """,'distinguish model count from runtime policy')
    line(318,(' GB',' thousand MiB'))
    block(319,324,r"""
        out += (f"\n\n**Memory scenario.** Take {mean('release_bucket_rows'):,.0f} rows, the main reference mean "
                "per bucket times the ratio of largest to mean rows from the triple pass. Use worker peaks and "
                f"largest row counts, {gb(mean('bucket_worker_rss_mb'))} at {mean('sort_bucket_rows_max'):,.0f} rows and "
                f"{gb(mean('bucket_worker_rss_mb_x3'))} at {mean('sort_bucket_rows_max_x3'):,.0f}. "
                "Fit a line if the second count exceeds the first by at least 20% of the second. Otherwise scale "
                f"the second peak in proportion to rows. This gives {gb(rss)}")
    """,'project the largest bucket and state the fallback')
    block(326,327,r"""
        out += (f". Put {RELEASE_FINALISE_WORKERS} workers at that peak simultaneously and add the parent’s sampled "
                f"peak during the triple pass’s claims bucket sorts. The sum is {gb(tree)}")
    """,'memory assumptions')
    block(352,356,r"""
        head = (f"\n\n**Where were claims built?** For the {arm} arm, pipeline build CPU rounds to zero at "
                "one decimal. Work done during the split scales with dump size. The pipeline reports "
                f"{mean('pipeline_claims_cpu'):.2f} CPU-s for claims, with placements scaled by entity count. "
                f"The claims share of the finalise increment is {mean('finalise_claims_share'):.0%}. "
                f"Replace the multiplier for {entities} with {key}. The projected row counts use "
                f"{rows}.")
    """,'a rounded zero does not identify a branch')
    block(357,366,r"""
        else:
            head = (f"\n\n**Where were claims built?** For {arm} the pipeline attributes {share:.0%} of CPU to claims "
                f"({mean('pipeline_claims_cpu'):.1f} s in all, {mean('pipeline_claims_cpu_main'):.1f} s for "
                f"{mean('pipeline_claims_rows_main'):,.0f} main rows and {mean('pipeline_claims_cpu_scholar'):.1f} s "
                f"for {mean('pipeline_claims_rows_scholar'):,.0f} scholarly). Claims account for {mean('finalise_claims_share'):.0%} "
                "of the measured finalise increment. Use statement counts for the pipeline build and claims bytes for "
                f"that increment in place of {entities}. The factors are {rows}, and {key}.")
        return (head + " Remaining pipeline work uses the entity multiplier, with an adjustment for starts where available. "
                "The saved bench 9 variant precedes the separate claims factors. Its ETA is "
                f"{nine('eta_9')}, with pipeline {nine('pipeline_eta_9')} and finalise {nine('finalise_eta_9')}. ")
    """,'per-set counts and projections')
    block(379,387,r"""
        return (f"\n\n**How many scholarly statements?** Divide sample scholarly rows and claims bytes by the "
                f"{mean('pipeline_claims_files_scholar') / 1e6:.1f} MB of input Parquet with names starting with `s`. "
                f"Project each rate onto the reference {RELEASE_SOURCE_BYTES['scholar'] / 1e9:.1f} GB of such input. "
                f"That gives {mean('release_claims_rows_scholar') / 1e6:,.0f} million statements and "
                f"{(mean('release_claims_mb') - RELEASE_CLAIMS_BYTES / 1e6) / 1000:.1f} GB of claims. "
                "Try the bytes of parts and built files in the denominator instead, as in bench 12 through 17.0. "
                f"You get {mean('release_claims_rows_scholar_17') / 1e6:,.0f} million statements and "
                f"{(mean('release_claims_mb_17') - RELEASE_CLAIMS_BYTES / 1e6) / 1000:.1f} GB. Serial ETA {old('eta_17')}, "
                f"pipeline {old('pipeline_eta_17')}, finalise {old('finalise_eta_17')}, separate refs {old('refs_eta_17')}. ")
    """,'explain change of denominator')
    block(399,407,r"""
        return (f"\n\n**Files outside claims.** A key can occur in many groups. The first pass "
                f"({arm}) has {mean('finalise_files'):,.0f} group files for {mean('finalise_keys'):,.0f} keys. "
                f"Tripling the files gives an extra {mean('finalise_file_stages_cpu'):.2f} CPU-s in planning, "
                f"linking and checking (negative differences set to zero). Allow {mean('finalise_file_hashed_cpu'):.2f} s "
                f"for hashes at the claims rate. The balance gives {mean('finalise_file_ms'):.2f} ms per extra file. "
                f"Assume {mean('release_files'):,.0f} files, every sample key in all "
                f"{' + '.join(str(g) for g in RELEASE_GROUPS.values())} groups. At one file at a time that contributes "
                f"{duration(mean('release_files_eta'), 0)}. Using entity growth for this work as in bench 15.0 gives "
                f"a serial ETA of {old('eta_15')}, with finalise {old('finalise_eta_15')}. ")
    """,'per-file and per-byte components')
    line(420,('"; ".join','" · ".join'))
    block(422,430,r"""
        return (f"\n\n**Rows outside claims.** After removing file stages, take extra CPU by table "
                f"({arm}, triple pass less first, floored at zero). Scale using each table’s row count. "
                f"Here are the costs and projections. {each}. For main use the 7 May 2026 build "
                f"({sum(RELEASE_MAIN_TABLE_ROWS.values()) / RELEASE_MAIN_TABLES_GROWTH / 1e6:,.0f} million "
                f"rows in those four tables) plus {RELEASE_MAIN_TABLES_GROWTH - 1:.0%}. For scholarly keep the sample’s "
                f"rows per scholarly entity. This adjusts the ETA by {duration(mean('release_tables_eta'), 0, sign=True)}. "
                f"Using entity growth for the four tables (bench 15.1 rules) gives ETA {old('eta_15_1')}, "
                f"pipeline {old('pipeline_eta_15_1')} (claims placements scaled by statement count) and "
                f"finalise {old('finalise_eta_15_1')}. ")
    """,'the adjustment is a delta')
    block(532,546,r"""
        return (f"\n\n**Pipeline starts.** The sample ({arm}) used {mean('pipeline_workers'):.0f} workers. "
                f"Allow up to {rounds[0]['workload'].get('chunks_per_worker', 8)} chunks per worker. The count model "
                f"gives {counted:.0f}. Estimated CPU outside chunks averages {mean('pipeline_worker_cpu'):.2f} s per worker "
                f"({mean('pipeline_worker_startup_cpu'):.2f} s to first chunk). "
                "Scaling that by entities alone would imply "
                f"{mean('pipeline_workers') * mean('scale'):,.0f} starts ({duration(mean('pipeline_workers_cpu_scaled_10'), 0)} "
                f"of CPU). Substitute {mean('release_pipeline_workers'):,.0f} starts, assuming equal-length chunks "
                f"({RELEASE_CHUNKS['main']:,} main and {RELEASE_CHUNKS['scholar']:,} scholarly, "
                f"up to {mean('release_chunks_per_worker'):.0f} per worker). Estimated overhead "
                f"{duration(mean('release_pipeline_workers_cpu'), 0)} of CPU. The bench 10 variant "
                + (f"uses entity growth and an orjson slice, giving ETA {ten('eta_10')}, "
                   f"split {ten('split_eta_10')}, pipeline {ten('pipeline_eta_10')}. "
                   if section_state(rounds, "split_gz") == "ran" else
                   f"uses entity growth, giving pipeline {ten('pipeline_eta_10')}. "
                   f"The total also needs the orjson split ({NOT_RUN}). "))
    """,'starts compared with entity scaling')
    block(818,823,r"""
        out = ["", f"**Compressed input.** Compare gz (`WIKIDATA_DUMP_FORMAT=gz`, decoder label from the first round’s "
               f"last available arm, {decoder}) with the core bz2 split. Include routing in both. "
               f"The serial split ETA uses CPU per compressed byte and the configured worker count. Use the "
               f"20 October 2026 sizes ({gb(RELEASE_DUMP_BYTES)} bz2 and {gb(RELEASE_DUMP_GZ_BYTES)} gz). "
               "Project decoder-only wall separately by compressed bytes. In this check the bz2 command alone "
               "is lbzip2 even if the core used the native decoder. The estimate needn’t exceed this separate timing.", "",
    """,'decoder-only command and projection')
    line(826,('ETA: split','serial ETA, split and route'))
    line(827,('decoding alone, wall','projected wall, decoder alone'))
    line(830,('CPU, split, the slice','CPU, split and route on slice'))
    line(832,('wall, split, the slice','wall, split and route on slice'))
    line(833,('peak RSS, split (MB)','sampled peak RSS, split or route (MiB)'))
    block(839,840,r"""
        return out + ["", "The split checks compare ids by set and check the data and built tables in each part. "
                      "For gz the job also compares sorted manifest digests with bz2. Its additional orjson-slice "
                      "check contributes to the job flag and is outside this two-format table."]
    """,'separate the displayed flags from the overall result')
    block(1129,1130,r"""
        return ["", f"**Reference coordinate (misfit)** · {'passed' if ok else '**FAILED**'}. "
                "For built claims compare against fresh inference. If the tested part kept JSON, processing "
                f"it supplies a pass without that second comparison. Distinct counts of parts left as JSON · {before} {left(before)}, {after} {left(after)}"]
    """,'different meanings of pass')
    block(1141,1144,r"""
        what = lambda a: "halted on discovery" if halts(a) else "no halt recorded"  # noqa: E731
        return ["", f"**New mainsnak field (evolve)** · {'passed' if ok else '**FAILED**'} on the available flags. "
                "Look for the field value, upgraded file, seeded split and conformed read checks. A discovery halt "
                f"can leave no verdict to compare. {before} {what(before)}, {after} {what(after)}."]
    """,'halt is not a parity verdict')
    block(1160,1161,r"""
        share = (f". Thread CPU attributed to chunk_census averages {statistics.fmean(cpu):.2f} s "
                 f"({100 * statistics.fmean(c / t for c, t in zip(cpu, split_cpu)):.2f}% of split and route CPU on average)")
    """,'thread CPU in the census')
    block(1162,1166,r"""
        return ["", f"**Order within the sample** ({after}, rounded figures from last included round). "
                f"Of {f['split_census_q_ids']:,} Q ids in {f['split_census_shards']} shards, those at or above "
                f"Q10,000 fell at most {f['split_census_lag']:,} below their shard’s running maximum. "
                f"{f['split_census_late']:,} fell more than 10,000 below it. Below Q10,000 the largest gap was "
                f"{f['split_census_head_lag']:,}, with {f['split_census_head_late']:,} more than 10,000 "
                f"below{share}. Check split_census_complete in the raw jobs before using these counts."]
    """,'selection, population and limits')
    line(1183,('no change beyond noise','interval includes no change'))
    block(1187,1194,r"""
        return ["", f"**In-process decoder vs lbzip2** ({after}). The decoder-only test reports "
                f"{f['bz2native_threads']:.0f} threads in the last included round. See the split log for its actual count. "
                "These comparisons are timed separately. For split and route together, CPU "
                f"{vs('bz2native_on_split_cpu', 'bz2native_off_split_cpu')}, wall "
                f"{vs('bz2native_on_split_wall', 'bz2native_off_split_wall', 2)}, peak sampled RSS "
                f"{vs('bz2native_on_split_rss_mb', 'bz2native_off_split_rss_mb', 0, ' MiB')}. Decoding the "
                f"slice alone, CPU {vs('bz2native_decode_cpu', 'bz2native_lbzip2_decode_cpu')}, wall "
                f"{vs('bz2native_decode_wall', 'bz2native_lbzip2_decode_wall', 2)}. Changes use ratios of round figures. "
                f"**Parity across available checks** · {'passed' if ok else '**FAILED**'}. Compare path and SHA-256 under "
                f"releases except files directly in dump directories ({f['bz2native_files']:.0f} lbzip2 files, rounded last round)."]
    """,'split and route versus decoder alone')
    line(1199,('not run on this PR (full tier on master)','skipped in this suite'))
    line(1236,("running, after the PR tier's figures ⏳","pending after the PR tier’s figures ⏳"))

    block(853,861,r"""
        out = ["", "**Can processing start before the split ends?** `overlap.py` times the sample with a local "
               "stand-in. First run split, scholarly and main in turn. Where supported, repeat with both sets "
               "following the split at nice +10, half the workers each. Stop at the last finish. "
               "Project group bytes by scaling each set’s sequential output by input bytes. Treat 7 MB/s as an assumption.", "",
    """,'explain the second run')
    line(865,('measured: split, then each set\'s pipeline, wall','sequential wall'))
    line(866,('measured: split and both pipelines at once, wall','concurrent wall'))
    line(867,('measured: peak RSS, one after another (MB)','sampled peak RSS, sequential (MiB)'))
    line(868,('measured: peak RSS, at once (MB)','sampled peak RSS, concurrent (MiB)'))
    line(869,("measured: the groups' bytes uploaded (MB)",'sequential group files on disk (MB)'))
    line(870,('modelled: uploads at a release, at 7 MB/s','projected upload time at 7 MB/s'))
    line(879,('modelled: of those, under a release\'s split (the least of them and the split\'s ETA)',
              'possible overlap, capped at the smaller mean of upload time and serial split ETA'))
    block(894,907,r"""
        out = ["", "**What if transfers took time?** `link.py` adds delays to the sample, one link each way. "
               "Scale bytes by set. Divide release seconds by "
               f"{TIME_SCALE['overlap']:.0f} for concurrent processing and {TIME_SCALE['finalise']:.0f} for finalise "
               "on quick. For finalise use copies of the undelayed output, "
               f"{DOWNLOAD_RATE / 1e6:.0f} MB/s downloads and three runs (main, scholarly, main). "
               "The second test adds assumed costs per call. At release scale allow "
               f"{COMMIT_COST:g} s after transfer and queries, "
               f"{COMMIT_FILE_QUERY:g} s per new file for queries in parallel with transfer. "
               "Added waits can overlap. See `bench/README.md` for scaling.", "",
    """,'sample link assumptions')
    line(911,('measured: split and both pipelines at once, pushes over a 7 MB/s link, wall','concurrent wall at 7 MB/s'))
    line(912,('of it, the link busy','link busy, both directions summed'))
    line(913,("measured: finalise's three runs, no link, wall",'finalise wall without delays'))
    line(915,("measured: finalise's three runs over a {r} MB/s link, wall",'finalise wall at {r} MB/s'))
    line(916,('of it, the link busy: up, down','link busy, up and down'))
    line(917,("the link's time under the compute (1 − the wall added over the link's)",'1 − wall increase / summed busy time (can be outside 0–100%)'))
    line(918,("measured: finalise's published bytes (MB)",'published Parquet files (MB)'))
    line(919,("**with each upload call's own costs** (bench 17.12.0): split and both pipelines at once, pushes over a ",'**With call costs** · concurrent wall at '))
    line(920,('7 MB/s link, wall','7 MB/s'))
    line(921,("of it, the link busy; the calls' costs added after their bytes, summed",'summed busy time, summed waits after transfer'))
    line(924,("with the calls' costs: finalise's three runs over a {r} MB/s link, wall",'with call costs, finalise wall at {r} MB/s'))
    line(925,("of it, the link busy (up); the calls' costs added after their bytes, summed",'upload busy time, summed waits after transfer'))
    block(946,947,r"""
        return (f"uploads extend {duration(backlog, 0)} beyond compute plus one final push "
                f"(last upload at {duration(mean('release_uploads_end_modelled'), 0)}, "
                f"compute ends at {duration(mean('release_compute_end_modelled'), 0)})")
    """,'backlog baseline')
    line(948,('"the download"','"download > serial split ETA"'),('"the split"','"download ≤ serial split ETA"'))
    block(949,950,r"""
        return (f"no rounded queue after allowing one push ({lead}, "
                f"margin {duration(-backlog, 0)}, compute ends at {duration(mean('release_compute_end_modelled'), 0)})")
    """,'no bottleneck inference from serial ETA')
    block(961,962,r"""
        change = "interval includes no change" if noise([v - 1 for v in walls]) else percent(walls)
        serial = "eta_refs" if all(r["figures"][a].get("eta_refs") for r in rounds for a in (before, after)) else "eta"
    """,'release wall interval')
    block(963,969,r"""
        return local_line(rounds) + ["", f"**Add a download and push groups at 7 MB/s** {duration(mean(before, 'release_wall_modelled'), 0)} → "
                f"{duration(mean(after, 'release_wall_modelled'), 0)} ({change}). Serial ETA"
                f"{' with refs' if serial == 'eta_refs' else ''} {duration(mean(before, serial), 0)} → "
                f"{duration(mean(after, serial), 0)}. Model for {after} · {critical(rounds, after)}"
                + (f". For {before} · {critical(rounds, before)}." if before != after else ".")] + link_line(rounds)
    """,'which transfers are in this estimate')
    block(981,986,r"""
        change = "interval includes no change" if noise([v - 1 for v in walls]) else percent(walls)
        return ["", f"**Local estimate** {duration(mean(before), 0)} → "
                f"{duration(mean(after), 0)} ({change}). Start with the dump on disk, model shared CPU, "
                f"include finalise and available refs, omit transfers and claims_labels build."]
    """,'actual worker setting')
    block(1001,1002,r"""
        change = "interval includes no change" if noise([v - 1 for v in walls]) else percent(walls)
        cells.append(f"{r} MB/s {duration(mean(before, k), 0)} → {duration(mean(after, k), 0)} ({change})")
    """,'link interval')
    block(1003,1005,r"""
        return ["", "**Add finalise transfers and claims_labels.** Model by upload rate · "
                + " · ".join(cells) + "."]
    """,'vary upload for groups and finalise')
    block(1018,1053,r"""
        out = ["", "**At release scale** (`overlap.release_wall`). Read end times from the start of the download. "
               "These are estimates throughout.", "",
               f"- Follow the dump at {RELEASE_DOWNLOAD_RATE / 1e6:.1f} MB/s.",
               "- Convert the split and pipeline estimates back to CPU work. Limit the split by its sample core "
               "use and download rate. When the runs can follow it, share CPU using nice weights 1024 and 110 "
               "and limit processing by part availability. Allow all workers for remaining work. "
               "The 17.1 variant uses the serial split ETA subject to download, and sample pipeline core use.",
               f"- Queue {sum(RELEASE_GROUPS.values())} equal pushes as equal shares of processing finish. "
               "Allow one at a time at 7 MB/s.",
               "- Wait for both sets and add local finalise and available refs.",
               "- At each upload rate, redo both sets’ pushes and also allow for downloads of unkept files, "
               "table commits and 300 s building claims_labels. With early start, favour waiting main pushes "
               "after the split. Start main finalise once compute and main pushes finish. Its uploads still wait "
               "for scholarly pushes. With cross-run overlap apply the pending-byte limits.",
               "- With call costs, estimate separate effective rates using scaled counts and concurrency. "
               "The intervals above describe variation across pairs with fixed assumptions.", "",
    """,'separate scenarios and link from transfer simulation')
    line(1060,("the compute's end on the sample's at-once over one-after-another wall instead (a check)",
               'alternative end using sample concurrent / sequential wall'))
    line(1063,("the uploads past the compute's end and the last group's upload (above zero, the uploads are the path)",
               'extra time after allowing one last push'))
    line(1066,("**the release's end: the wall**",'**wall without finalise transfers or claims_labels build**'))
    line(437,('no change to give','paired ratio unavailable'))
    for i in (438,1380):
        line(i,('no change beyond noise','interval includes no change'))
    line(1426,('≈, within noise','interval includes no change'))
    line(1427,('Full Wikidata ETA (pipeline only):','Entity projection, pipeline only'))
    block(1435,1436,r"""
        missing("overlap", "Concurrent runs, simulated transfers and release models"))
    """,'name missing section')
    block(1109,1110,r"""
        out = ["", f"**Missing results** · {len(lost)} job" + ("s" if len(lost) != 1 else "") + ". Incomplete pairs are omitted. "
               "These log labels are clues. “Never ran” means no matching job. Even a shutdown can get "
               "the out-of-memory label. The last heartbeat may precede the last arm.", ""]
    """,'missing artifact is not a diagnosis')
    line(1112,(" in `{e['run']}`'s run"," · last start `{e['run']}`"))
    line(1113,(", last seen at ", ". Last heartbeat at "),(" in) with "," in), sampled low "))
    line(1114,(' GB of memory available at its lowest',' × 1,000 MiB available'))
    line(1117,('{where}: ','{where} · '))
