"""Archival picture checks. Input is the local dump-shaped card fixture. Use the plots group."""
import contextlib, csv, datetime, io, os, re, runpy, shutil, sys, tempfile
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "scripts"
M = ROOT / "misc"
SIZE = S / "source_size/old"
G = 2**30


def run(path, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(path), **kw)


def log_samples():
    traces = {}
    specs = {"001":(113, 78.33, "received signal SIGINT"),
             "004":(990, 64.78, "Schema mismatch in chunk_0-00522"),
             "005":(20, 9.71, "received signal SIGINT"),
             "006":(73, 8.30, "ComputeError: error deserializing JSON"),
             "007":(1, 0.05, 'ColumnNotFoundError: unable to find column "language"')}
    for stem, (n, peak, why) in specs.items():
        text = (M / "pipeline_logs" / (stem + ".log")).read_text()
        rows = re.findall(r"\[MEM\] RSS=([\d.]+)GB VMS=([\d.]+)GB Avail=([\d.]+)GB \((\d+)%\)", text)
        a = traces[stem] = np.array(rows, float)
        assert a.shape == (n, 4) and a[:,0].max() == peak
        assert why in text and "SIGSEGV" not in text
        if stem in {"004","006","007"}:
            assert "exited with code 01" in text
        print("log", stem, n, "RSS max, VMS max, min available, usage max",
              peak, a[:,1].max(), a[:,2].min(), a[:,3].max(), why)

    # Footer values transcribed from the images. The logs lack the original
    # per-sample time stamps. Test compatibility with peaks and duration only.
    base = M / "pipeline_mem/plots"
    assert (base/"001.png").read_bytes() == (base/"002.png").read_bytes()
    print("001 and 002 identical files")
    for fig, log, count, start, stop, minutes, shown in [
        ("001", "001", 110, "23:24:03", "01:25:23", 121.3, 78.3),
        ("003", "004", 690, "01:31:31", "11:15:11", 583.7, 64.8),
        ("004", "004", 990, "01:31:31", "14:05:21", 753.8, 64.8)]:
        t = lambda v: datetime.datetime.strptime(v, "%H:%M:%S")
        seconds = (t(stop) - t(start)).seconds
        peak = traces[log][:count,0].max()
        assert round(peak,1) == shown and round(seconds / 60,1) == minutes
        print("plot",fig,"compatible with",log,"first",count,"peak",peak,
              "duration",minutes,"min, implied mean interval",round(seconds/(count-1),2),"s")
    # Testing the renderer does not require calling run_instrumented.main.
    # Use an interval with an unsampled excursion, and distinct initial/min RSS.
    df = pl.DataFrame(dict(timestamp=[0, 5, 65], rss_gb=[2., 1., 3.],
                           vms_gb=[8., 7., 9.], sys_used_gb=[4., 3., 5.],
                           sys_avail_gb=[3., 3., 3.], sys_percent=[62., 62., 62.]))
    Path("misc").mkdir()
    df.write_parquet("case.parquet")
    with patch.object(sys, "argv", ["plot", "case.parquet","-o","out.png"]):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(M/"plot_pipeline_mem.py"), run_name="__main__")
    assert "1.00 → 3.00" in out.getvalue()
    assert Path("out.png").is_file() and Path("misc/pipeline_mem_plot.png").is_file()
    ax1, ax2, pct = plt.gcf().axes
    np.testing.assert_allclose(ax1.lines[1].get_xdata(), [0, 5/60, 65/60])
    np.testing.assert_allclose(ax2.lines[1].get_ydata(), [7,6,8])
    print("monitor plot RSS prints min → max, extra default output, top boundary = used + available")
    plt.close("all")


def sizes():
    Path("source_size").mkdir()
    for fn in ["full_file_sizes.csv","chunk_totals.csv"]:
        shutil.copyfile(SIZE / fn, Path("source_size") / fn)
    with open(SIZE / "full_file_sizes.csv") as f:
        files = list(csv.DictReader(f))
    with open(SIZE / "chunk_totals.csv") as f:
        chunks = sorted(csv.DictReader(f), key=lambda d: int(d["chunk_index"]))
    for a in chunks:
        i = int(a["chunk_index"])
        fs = [f for f in files if f["filename"].startswith(f"chunk_{i}-")]
        assert len(fs) == int(a["file_count"])
        assert sum(int(f["size"]) for f in fs) == int(a["total_size_bytes"])
    for a in files:
        assert round(int(a["size"])/G,3) == float(a["size_gb"])
    print("total", sum(int(a["size"]) for a in files) / G, "GiB, rounded column sum",
          sum(float(a["size_gb"]) for a in files))
    figs = {}
    def record(path, **kwargs):
        plt.gcf().canvas.draw()
        figs[Path(path).stem] = plt.gcf().axes
    with patch.object(plt, "savefig", record), patch.object(plt, "show"):
        run(S / "plot_file_sizes.py")
        v = run(S / "plot_file_sizes_lorenz_curve.py")
    for j, col in enumerate(["total_size_gb","file_count"]):
        target = [float(a[col]) for a in chunks]
        bars = figs["chunk_analysis"][j].patches
        line = figs["chunk_trends"][j].lines[0]
        np.testing.assert_array_equal([b.get_height() for b in bars],target)
        np.testing.assert_array_equal(line.get_ydata(), target)
        np.testing.assert_array_equal(line.get_xdata(), np.arange(113))
        print(col,len(target),"bars and trend, largest 8 indices",np.argsort(target)[-8:][::-1].tolist())
    hist, box, dots, violins = figs["file_size_distribution"]
    y = [float(a["size_gb"]) for a in files]
    h, _ = np.histogram(y, bins=50)
    np.testing.assert_array_equal([p.get_height() for p in hist.patches], h)
    for ax, expected in [(box,range(0,113,10)),(violins,range(20))]:
        assert [int(t.get_text()) for t in ax.get_xticklabels()] == list(expected)
    y0 = [float(a["size_gb"]) for a in files if a["filename"].startswith("chunk_0-")]
    assert len(y0) == 546
    np.testing.assert_array_equal(dots.collections[0].get_offsets(), np.array([np.arange(546), y0]).T)
    print("50 histogram bins", h.sum(), "files, max bin",h.max(), "12 box groups, 546 points, 20 violin groups")
    line = figs["lorenz_curve"][0].lines[0]
    x = np.sort([int(a["size"]) for a in files])
    u = np.sort(y)
    for arr in [x,u]:
        share = np.cumsum(arr)/sum(arr)
        k = next(i for i,s in enumerate(share,1) if s>=.80)
        assert k == v["k"] == 8604
        gini = sum((2*i-len(arr)-1) * float(val) for i,val in enumerate(arr,1))/(len(arr)*sum(arr))
        assert round(gini,3) == round(v["gini"],3) == .217
        print(f"Lorenz {arr.dtype} k={k} rank={k/len(arr):.1%} shares={share[k-2:k]} Gini={gini:.10f}")
    np.testing.assert_allclose(line.get_ydata(),share)
    print(f"script Gini={v['gini']:.10f} (starts at rank 1, rounded sizes)")
    print("missing triangle contribution",u[0]/(len(u)*sum(u)))
    assert abs(v["gini"]-gini-u[0]/(len(u)*sum(u))) < 1e-12
    for stem in figs:
        def features(path):
            # Measure the distribution of ink directly in each file. Binned
            # visual similarity is only a cross-check, not numerical proof.
            with Image.open(path) as im:
                a = np.asarray(im)
                darkness = 255 - a[:,:,:3].mean(axis=2,dtype=np.float32)
                starts = lambda n: np.arange(32)*n//32
                bins = np.add.reduceat(darkness, starts(im.height), axis=0)
                bins = np.add.reduceat(bins, starts(im.width), axis=1)
                return im.size, bins.ravel()
        (sj, bj), (sp, bp) = [features(SIZE/(stem+ext)) for ext in (".jpg",".png")]
        corr = np.corrcoef(bj,bp)[0,1]
        assert sj[0]==2048 and sj[1]==round(sj[0]*sp[1]/sp[0]) and corr>.97
        print(stem, sj, sp, "32x32 ink correlation",round(corr,4))
    plt.close("all")

def languages(real):
    root = Path("results/claims")
    root.mkdir(parents=True)
    file = root / "sample.parquet"
    # language used to be a column on expanded rows.
    # Include a null, a repeated language, and rows belonging to the same statement.
    vals = ["en","en","de",None] + [f"extra{i}" for i in range(48)]
    pl.DataFrame({"statement_id": ["x","y","x","z"] + ["w"] * 48,
                  "language": vals}).write_parquet(file)
    scripts = sorted(S.glob("plot_language_hist*.py"))
    assert len(scripts)==2
    for p in scripts:
        with patch.object(plt, "savefig"):
            v = run(p)
        ax = v["ax"]
        heights = [r.get_height() for r in ax.patches]
        if p.stem.endswith("_all"):
            assert ax.get_yscale() == "log"
            assert len(heights) == 51 and abs(sum(heights)-100)<1e-7
            tick = ax.yaxis.get_major_formatter()
            assert tick(.001) == tick(.0001) == "0.00%"
            print("log scale", len(heights), "including null", heights[0],
                  "%, .001 and .0001 percent ticks both 0.00%")
        else:
            assert len(heights)==50 and heights[0]==2 and sum(heights)==51
            print("counts",len(heights),"bars covering",sum(heights),"of",len(vals),
                  "rows", v["df"]["statement_id"].n_unique(),"distinct statements")
    shutil.copyfile(real, file)
    df = pl.read_parquet(file)
    print("current",df.shape,df.columns)
    assert "language" not in df.columns
    for p in scripts:
        try:
            run(p)
        except pl.exceptions.ColumnNotFoundError as e:
            assert "language" in str(e)
            print(p.name,"ColumnNotFoundError on current release-shaped output")
        else:
            raise AssertionError(p)


if __name__ == "__main__":
    claims = Path(sys.argv[1]).resolve() / "dump/claims/all/part-0-of-1.parquet"
    print("matplotlib",matplotlib.__version__,"seaborn",sns.__version__,"polars",pl.__version__)
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        log_samples()
        languages(claims)
        sizes()
