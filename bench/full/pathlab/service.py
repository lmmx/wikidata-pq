"""Where was the offline uplink busy? Reconcile service, gaps and wall from the event traces."""
import csv
import json
import math
import sys
from pathlib import Path

from analyze import read
from replay import plan


def split(r):
    # Anchor the single monotonic clock once. Wall and epoch are seconds,
    # reservation timestamps are monotonic ns shared across the process tree.
    events = sorted((e for e in r["link"] if e["kind"] in ("group", "commit")), key=lambda e: e["start"])
    first = events[0]
    origin = first["arrived"] - round(1e9 * (first["epoch"] - r["summary"]["t0"]))
    segments = [(e["kind"], (e["start"] - origin) / 1e9, (e["end"] - origin) / 1e9) for e in events]
    groups = sum(b - a for k, a, b in segments if k == "group")
    final = sum(b - a for k, a, b in segments if k == "commit")
    gaps = [a - prev for (_, _, prev), (_, a, _) in zip(segments, segments[1:])]
    lead, wall = segments[0][1], r["summary"]["wall_s"]
    tail = wall - segments[-1][2]
    if min(lead, tail, *gaps) < 0 or not math.isclose(wall, lead + groups + final + sum(gaps) + tail):
        raise ValueError("overlap or missing service")
    return (lead, groups, final, sum(gaps), tail, wall, max(gaps, default=0)), segments


def records(root, paired=False):
    for folder in ["replay", "fine"]:
        profile = json.loads((root / folder / "clock.json").read_text())
        for i, arm, rate in plan(profile):
            if paired and (arm not in ("base", "both") or rate != 7):
                continue
            raw = read(root / folder / "raw" / f"r{i}-{arm}-{rate}.json.gz")
            if raw["profile"] != profile or (arm, rate) != (raw["summary"]["arm"], raw["summary"]["rate"]):
                raise ValueError("inconsistent service record")
            yield (folder, i, arm, rate), split(raw)


def chart(rows):
    """All paired 7 MB/s observations. Gaps include any initial card calls."""
    expected = {(series, i, arm, 7) for series in ["replay", "fine"] for i in [1, 2, 3] for arm in ["base", "both"]}
    if {k for k, v in rows} != expected or len(rows) != len(expected):
        raise ValueError("all six pairs are required")
    stop = math.ceil(max(stats[5] for _, (stats, _) in rows) / 100) * 100
    left, scale = 161, 798 / stop
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 680" width="1060" height="680">',
           '<title>Uplink service during paired offline releases at 7 MB/s</title>',
           '<desc>Measured wall under simulated traffic. Group sends are removed in the private arm.</desc>',
           '<rect width="1060" height="680" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#19344b">']

    def text(x, y, label, size=15, weight=400, anchor="start"):
        svg.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{label}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect shape-rendering="crispEdges" x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    text(24, 37, "Where the uplink spent its time", 24, 700)
    text(24, 65, "Actual wall in seconds under simulated release traffic at 7 MB/s. Each pair uses the same source.")
    groups, final, rest = "#d88319", "#087f81", "#e0e7ef"
    for x, label, color in [(24, "Group service", groups), (207, "Publication service", final), (426, "Other elapsed time", rest)]:
        rect(x, 84, 21, 15, color)
        text(x + 30, 97, label)
    for j, folder in enumerate(["replay", "fine"]):
        top = 141 + j * 253
        text(24, top, "6 groups" if not j else "60 groups", 17, 700)
        for tick in range(0, stop + 1, 100):
            x = left + tick * scale
            text(x, top, str(tick), 13, anchor="middle")
            rect(x, top + 9, 1, 200, "#d1dce5")
        for (kind, i, arm, _), (stats, segments) in rows:
            if kind != folder:
                continue
            y = top + 17 + 66 * (i - 1) + 27 * (arm == "both")
            text(24, y + 16, f'{i}   {"Base" if arm == "base" else "Private + order"}', 14)
            rect(left, y, stats[5] * scale, 20, rest)
            for event, start, end in segments:
                rect(left + scale * start, y, scale * (end - start), 20, groups if event == "group" else final)
            text(left + stats[5] * scale + 8, y + 16, f"{stats[5]:.1f}", 14, 700)
    text(24, 635, "Private includes a 64 GB gate and main claims last. Other time includes overlapping compute and waits.", 14)
    text(24, 659, "Service uses release byte budgets divided by 64. Local processing is unscaled. These times are not release ETAs.", 14)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    entries = list(records(Path(sys.argv[1]), paired="--svg" in sys.argv))
    if "--svg" in sys.argv:
        sys.stdout.write(chart(entries))
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["series", "round", "arm", "rate", "lead", "groups", "published", "gaps", "tail", "wall", "max_gap"])
        for key, (stats, _) in entries:
            writer.writerow([*key, *(round(x, 4) for x in stats)])
