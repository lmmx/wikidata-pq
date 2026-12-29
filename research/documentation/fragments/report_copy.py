"""Text the benchmark writes on a future run. Archive files are never inputs to an edit."""
import ast

HEAD = """# Records

One row per recorded comparison. Read the baseline and candidate commits
together with the run link and harness version. Eligible pushes to master use
the quick workload. A manual run with the full workload and full checks can
also appear. A table heading gives settings from the last record in that
group. After the split, the number of parts and the size of a group can differ
from the configured chunk count and threshold.

Speed is the mean of the rounds’ speeds for `wall`, processing through the
group close in the current harness. Where shown, `±` is their sample standard
deviation. From bench 17.1 each round’s speed is the geometric mean of
before / after times paired by job. Dividing the two columns of mean times
needn’t reproduce it. The current workflow summary includes finalisation in
its headline when available. [Worked comparison and earlier scoring rules](https://github.com/lmmx/wikidata-pq/blob/master/bench/RECORDS.md).
"""

def populate(pr):
    p='bench/record.py'
    t=ast.parse(pr.before(p))
    head,=[n.value for n in t.body if isinstance(n,ast.Assign) and n.targets[0].id=='HEAD']
    pr.change(p,head.value,HEAD,'Records introduction')
    p='bench/full/report.py'
    def edit(old,new,why):
        pr.change(p,old,new,why)
    def line(n,edits,why):
        from propose import original,lines
        s=lines(original(p),n,n)
        before=s
        for old,new in edits:
            assert s.count(old)==1,(s,old)
            s=s.replace(old,new)
        edit(before,s,why)
    def copy(lo,hi,new,why,spaces):
        from propose import original,lines
        old=lines(original(p),lo,hi)
        edit(old,'\n'.join(' '*spaces+l for l in new.splitlines()),why)
    copy(22,23,"""\
"what": "Fixed four-core comparison from the October 2026 bench 17.12 investigation. "
        "Assume 12,000 s for split, 5,700 s for pipeline and 7,980 s for finalise "
        "on 103,488,697,311 compressed bytes",""",'reference constants',4)
    copy(297,298,"""\
"what": "Multiply this run’s figures by the ratio of reference to sample bz2 bytes. "
        "The projection assumes constant cost per byte even for fixed work and a different mix",""",'linear projection',16)
    line(340,[("# Compute benchmark: ","# Compute benchmark · ")],'name')
    line(341,[('**Result:**','**Result**'),('; both sets finalised:', '. Finalise markers by set')],'success')
    line(342,[('**Dump:** release','**Input record** (None or – for unavailable values) · release'),("{r['label']}: ","{r['label']}, ")],'input')
    line(344,[("; the whole dump's md5", ". Source checksums where recorded · MD5"),('sha1 {','SHA1 {')],'source checksums')
    line(343,[(" GB of JSON"," GB of uncompressed JSON")],'json bytes')
    line(345,[('**Source:**','**Source**'),('no network on the timed path','cached input'),('following it\'});','following it\'}).')],'source')
    line(346,[('orchestration: ','Order · '),('; cards: ','. Cards · ')],'order')
    line(347,[('**Machine:**','**Machine**'),(' CPUs,',' CPUs in affinity,')],'machine')
    line(350,[('**Code:**','**Code**')],'version')
    line(352,[('**Decoder:**','**Decoder in main config before stage overrides** (display falls back to lbzip2 if missing) ·')],'configuration')
    line(353,[('; an in-process decoder\'s threads:',', configured threads')],'threads')
    line(354,[('); WIKIDATA','). WIKIDATA')],'environment')
    line(358,[('## Measured','## Timed stages and sampled counters')],'timing')
    line(359,[('Wall, end to end:','Elapsed through the stages'),(' s; **CPU:**',' s. **Summed stage CPU**')],'totals')
    line(361,[("Time to the first processed chunk** (the split's first chunk written):","First sample with a split-manifest entry**"),(' s; ',' s. ')],'first chunk')
    line(362,[("each set's first part ready for its run:","First sample of a numbered part in each set"),(" (±1 s, the monitor's interval)",' from the start')],'first part')
    line(363,[("Peak RSS, every process at once:**","Peak sampled sum of RSS in the monitored trees**"),(" MB (the largest process "," MB (missing child lists can hide workers, shared pages can count more than once, largest sampled process ")],'RSS')
    line(364,[(" MB); the machine's memory in use at its peak "," MB). Peak sampled machine memory in use ")],'memory')
    line(366,[('**Disk:** peak','**Disk** · peak sampled fall of'),(" GB taken (free space's fall), work tree peak "," GB in available space, sampled work tree peak ")],'disk')
    line(367,[("GB; the device read","GB. The device read")],'device')
    line(368,[("GB; the stages' own I/O read","GB. Stage I/O counters give reads of")],'stage IO')
    line(369,[(' GB and wrote ',' GB and writes of ')],'writes')
    line(370,[("**Network:**","**Network**")],"network label")
    line(371,[("(the machine's, every process)","(machine counters excluding loopback)")],'network')
    line(372,[("Other work on the machine:**","Estimated busy CPU beyond the measured stages**"),(" CPU s besides the run's own "," CPU s ")],'busy CPU')
    line(373,[('average; mean load','average, mean load')],'load')
    line(374,[('Near 0, the run had the machine to itself','This difference includes monitoring and sampling error.')],'busy CPU interpretation')
    line(375,[('peak RSS MB (tree)','peak sampled tree RSS (MB)'),('machine: user','machine user'),(' | bound |',' | bound heuristic |')],'stage headings')
    line(384,[("(Overlapped stages share the machine: their machine-wide split is the window's, not theirs alone.)","Overlapping stages contribute to each other’s machine counters and other CPU estimates.")],'overlap')
    line(386,[('largest process MB','largest process (MiB)')],'wait4 units')
    line(390,[("**claims_labels** (its build, compaction and sort, within finalise's runs): ","**claims_labels** (sum of reported build, compaction and sort spans within finalise) · ")],'span sum')
    line(391,[('"; ".join', '" · ".join')],'spans')
    line(393,[("finalise's steps and the group closes (wall, CPU incl. workers)","Finalise steps and group closes within the stages (wall, estimated CPU including workers)")],'details')
    line(398,[('## Transfers a release would make (logged by the stand-in Hub, not timed)','## Logical bytes handled by the stand-in. No Hub link timed')],'stand-in')
    line(404,[("Uploads in all: ","Upload requests cover "),(" GB (at 7 MB/s, the one rate on record: "," GB. At an assumed 7 MB/s that would take "),(" h; at 60 MB/s: "," h, at an assumed 60 MB/s " )],'upload scenarios')
    line(405,[(" h; modelled, not measured)."," h. Rounding to tenths of an hour can hide short transfers.")],'upload units')
    line(406,[("The stand-in's own cost on the timed path (the Hub-side sha256 it computes): ","Of the local work, time spent computing file hashes in the stand-in came to ")],'hashing')
    line(409,[("Linked files changed after placing: ","Last placements with changed inode, size or modification time · "),(" checked "," destinations still present and checked. ")],'placements')
    line(410,[('f"(','f"Across the full placement log, '),(" copied, not linked). Published digest: "," copies. Build-branch Parquet digest · ")],'copies')
    line(413,[("- received ","- Input file size at last sample "),(" s: "," s of download, "),("average; ","average. ")],'stream input')
    line(414,[('10-s rates p10/p50/p90','Input file growth over ten sampling intervals (MB/s), p10/p50/p90')],'growth')
    line(417,[('the first chunk was processed at','first sample with a split-manifest entry at')],'observation')
    line(418,[("else 'NOT before'} the download ended; by its end ","else 'no observation before'} the reported download end. Manifest counts at the last sample by then (or first available sample) · ")],'observation window')
    line(419,[("the split had written ",""),(" chunks and numbered "," split chunks, ")],'counts')
    line(421,[(" scholarly parts for the runs"," scholarly parts")],'set')
    line(423,[("against the CI bench's model","with the fixed four-core comparison")],'per GB')
    line(424,[("bz2; JSON ","bz2 used as denominator. On a stream check this against the observed file size above. Cached metadata takes precedence. JSON "),("the CI bench's slice","reference slice")],'input ratio')
    line(425,[("#194's 12 windows of the real dump","earlier twelve-window sample")],'source ratios')
    line(426,[("CPU / 4 cores, s / GB (measured)","CPU s / 4 / GB"),("model s / GB (CI bench)","fixed s / GB"),("measured / model |","(CPU / 4) / fixed |"),("measured / model, a JSON byte","CPU per JSON byte / model")],'model headings')
    line(434,[("The model: ","**Reference model.** "),(". Its figures are modelled; this run's are measured. A JSON ",". The pipeline row uses run_main and run_scholar only. Finalise includes any early and tail stages. For the JSON ")],'scope')
    line(435,[("byte's: the model's CPU over its slice's JSON (","comparison use model CPU divided by reference JSON bytes (")],'divisor')
    line(437,[("**Modelled** (this run's rates, linear in bz2 bytes, to the release's 103.5 GB): wall ","**Linear projection to the reference 103.5 GB** · elapsed ")],'projection')
    for old,new in [('first chunk s','first split observation s'),('other work, CPU s','busy CPU less stages, s'),
                    ('peak RSS MB','peak sampled tree RSS MB'),('peak disk GB','peak sampled fall in free GB')]:
        edit('"'+old+'"','"'+new+'"','comparison heading · '+new)
    line(469,[("Streaming took ","Stream minus local elapsed "),(" s against local; its download took "," s. For a download of "),(" s, so "," s, 1 − difference / download gives ")],'elapsed difference')
    line(470,[(" of the download was hidden behind the processing ",". ")],'ratio')
    line(471,[("(1 - extra wall / download wall).","It can fall outside 0–100%. Zero is used for a missing or zero duration. Check inputs and settings before inferring an overlap.")],'interpretation')

# Output of a thread sweep.
    p='bench/bz2threads.py'
    line(260,[('**Machine:**','**Machine**'),('}; ','}, '),('logical CPUs on ','logical CPUs, '),(' physical cores ',' estimated physical cores ')],'topology')
    line(261,[('); ',') and '),(' GB. ',' GiB. ')],'memory units')
    line(262,[("Held constant (each run's log):","Counts observed in the split logs")],'observations')
    line(263,[('writer threads; ','writer threads. ')],'writers')
    line(264,[('every split from nothing.','The checked logs reported zero chunks already written.')],'split start')
    line(267,[('"; ','". Rounds requested · '),(' rounds, each arm once a round, the order rotated and reversed (`arm_order`).','. See arm_order for the rotation and reversal schedule.')],'rounds')
    line(268,[("**Paired:** each round's ratio to `auto` in the same round, the mean and its 95% interval; *lower* or ",
               "**Paired changes** use each round’s ratio to `auto`. The mean and nominal 95% half-width use complete comparisons. ")],'interval')
    line(269,[('*higher* only when the interval excludes no change.','With one pair, ±0 and any direction describe that one observation. There is no estimate of scatter.')],'single pair')
    line(273,[('CPU-s | peak RSS (MB) | split wall (s) | split CPU-s |','median CPU-s | peak sampled RSS (MB), median | median split wall (s) | median split CPU-s |')],'full RSS')
    line(291,[("runs ok, their published files' digest the ","runs ok with the same Parquet digest as the ")],'digest')
    line(292,[('"first run\'s."', '"first recorded digest. Check the published counts too."')],'count check')
    line(294,[('The split (split-dump, routing at its end)','Split command (includes routing here). RSS includes the second route call and takes the larger sampled peak')],'split scope')
    line(299,[('bz2 MB/s | CPU-s, median | peak RSS (MB)','bz2 MB/s, median | CPU-s, median | peak sampled RSS (MiB)')],'split RSS')
    line(315,[("splits hold exactly the sample's rows, with ","splits passed the sample checks and matched ")],'sample checks')
    line(316,[("the first run's manifests, workers and writer threads.","the first run’s manifest digest and parser and writer counts.")],'manifest')
