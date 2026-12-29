"""Make a copy-only proposal for the dashboard and its generated labels.
All files go to the draft mirror. Check for unexpected upstream changes."""
from pathlib import Path
import re
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
def write(rel,body):
    p=HERE/'drafts'/rel
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(body)
def edit(body,old,new):
    assert body.count(old)==1,old
    return body.replace(old,new)
def dashboard():
    rel='docs/javascripts/bench-history.js'
    orig=(ROOT/rel).read_text()
    lines=orig.splitlines(keepends=True)
    # Map existing literal prefixes to complete replacement literals.
    sentences={
    'Direct wall-clock':'Wall on the quick sample. The combined time adds stages measured separately.',
    'Core 1× sample run':'End-to-end adds split and route, pipeline and one finalise. Claims refs have a separate timer.',
    "Finalise's three runs through":'In finalise, 0 means no link delay. The other runs simulate 7 or 60 MB/s. Overlap measures split and both pipelines together at 7 MB/s.',
    'Direct CPU-seconds':'A series can rise because it now includes work previously done in another stage. Check the total too.',
    'Pipeline and finalise sub-stages':'At #140, partition work moved from each chunk into the group close. Close CPU uses the parent process clock. Compare changes with total CPU.',
    'Per-byte CPU time from':'For each timer subtract CPU on the original rows from CPU on three times the rows. This gives extra seconds. There is no division by bytes.',
    'Per-function own CPU':'CPU attributed to selected functions. The selection can come from an older backfill. A missing timer leaves a gap.',
    'Sample rates extrapolated':'Projections from the sample. Release inputs and scaling rules vary with the model.',
    'Extrapolated serial compute':'Serial compute with no download or upload. Check the version before adding stage estimates. Choose one series to compare earlier models.',
    'Modelled wall time with download':'Four link scenarios include finalise transfers. Uploads only leaves those out. All five are modelled.',
    'Peak resident set size':'Read sample peaks by stage. Projected release peaks have a separate scope. Check the unit conversions in the guide.',
    'Per-stage process-tree peak':'These stages can peak at different times. Adding the peaks would overstate the simultaneous requirement.',
    'Unlike units and semantics':'Choose scratch space, device writes or group file count separately.',
    'Each metric carries':'The two disk counters use MiB in the current harness. The count covers group files fed to finalise outside claims/all.',
    'Explicitly normalised':'Changes chained from a common baseline. Each preset uses either sample figures or projections.',
    'Measured on the sample, nothing':'For the interval around one curve, hover or focus its legend entry. Select the entry to hide or show it.',
    'Measured CPU total':'Compare total CPU with its three stages. At #134 some claims work moved to the split and at #148 so did work on terms and sitelinks.',
    'Modelled serial release ETA total':'The dashed curves give changes in serial release estimates relative to the baseline.',
    "How long master's full-tier":"Recorded sections of a quick-workload job on master, from bench 17.15.0. Only the CPU and mixed views apply.",
    "Mean wall time per round job":'Mean of jobs reporting setup time. The timed section includes both arms and parity. These numbers exclude queue time.',
    '<strong>Mixed runner CPUs:':'<strong>Mixed runner CPUs</strong> can move the average even on the same code. Choose <strong>One runner CPU</strong> to hold the model fixed, or <strong>Paired change</strong> to compare within jobs.',
    'Backfill shown':'The dashed points compare the older milestones with #132. Positive means a larger value than at #132. They never enter the cumulative series.',
    'Confidence encoding':'Filled markers have a displayed range clear of zero. Hollow ones include zero. One round gives no estimate of variability, even if the marker is filled.',
    'Shift-left commit':'Work moved between stages here. Read the total alongside the stage changes.',
    }
    for start,new in sentences.items():
        matches=[i for i,l in enumerate(lines) if '"'+start in l]
        assert len(matches)==1,(start,matches)
        i=matches[0]
        lines[i]=re.sub('"'+re.escape(start)+'[^"]*"',lambda m:'"'+new+'"',lines[i])
    out=''.join(lines)
    for old,new in [
        ('No link (0 MB/s)','No link delay'),
        ('All (per-byte)','All (extra CPU)'),
        ('Scratch disk peak (MB)','Scratch disk peak'),
        ('Device bytes written (MB)','Device writes'),
        ('"Total job"','"Recorded total"'),
        ('"Group merges"','"Group close"'),
        ('"95% CI excludes 0"','"Range excludes 0"'),
        ('"crosses 0"','"Includes 0"'),
        ('Shift-left guard: moving work between stages (#134, #140, #148) can raise one stage while total pipeline time falls. Companion total —','Shift-left guard · Check whether work moved to another stage. Compare with'),
        ('Cumulative merge effects since','Cumulative changes since'),
        ('95% intervals added in quadrature on the log scale.', 'approximate intervals assuming independent steps.'),
        ("means spliced at harness starts.", "means joined where two harness versions share a commit. Check its end date."),
        ('95% intervals added in quadrature assuming independent steps.', 'approximate ranges assuming independent steps.'),
        ('paired runs (${ledgerCount} ledger,','comparisons (${ledgerCount} ledger,'),
    ]:
        out=edit(out,old,new)
    write(rel,out)

def generator():
    rel='scripts/bench_history.py'
    body=(ROOT/rel).read_text()
    body=body.replace("today's harness run on older master commits","a recorded harness run on older master commits")
    body=edit(body,'with the 95% interval of the mean, overall and by runner CPU;',
              'with a nominal 95% interval overall\n  and by runner CPU (a single observation has width zero by convention);')
    body=edit(body,"averaged, the interval over the rounds), as combine.py computes it for the comment.",
              "averaged arithmetically, the interval over the rounds). The current PR comment\n  uses geometric pairing for positive ratios. A backfill reverses the comparison\n  after averaging each round. Bench duration belongs only to the after commit.")
    body=edit(body,"A figure's meaning holds only within a major version (bench/CHANGELOG.md), so each",
              "Check bench/CHANGELOG.md for changes within and across major versions. Each")
    body=edit(body,"join that model's line.","form separate lines.")
    body=edit(body,"today's harness on an older commit, against master's head as the",
              "the recorded harness comparing an older commit with its chosen")
    body=edit(body,'"per_byte": "finalise, per byte"','"per_byte": "finalise, 3× minus 1×"')
    body=edit(body,"CPU, group merges","CPU, group close (parent)")
    body=edit(body,"Group files, finalise (the other tables')","Group files fed to finalise outside claims/all")
    body=edit(body,"The stages charted (span, stage, key): the latest record with each span, its",
              "The stages charted (span, stage, key): the last entry with each span (which\n    can be a backfill), its")
    body=edit(body,"pipeline, and finalise's part per byte (the run on three times the rows less the first,",
              "pipeline, and finalise's extra CPU (the run on three times the rows less the first,")
    body=edit(body,"as the comment shows it).","in seconds).")
    body=edit(body,"(combine.paired, ratios_of):","(arithmetic here):")
    body=edit(body,"a round's halves averaged.","average the ratios within a round.")
    write(rel,body)

if __name__=='__main__':
    dashboard()
    generator()
