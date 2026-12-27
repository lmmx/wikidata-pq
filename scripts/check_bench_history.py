"""Playwright verifier for docs/guide/bench-history.md.

Checks navigation hierarchy, contract-pure shared axes, timing-boundary isolation,
point-for-point numerical data identity against assets/bench-history.json,
focus/pin/Reset focus/Escape/keyboard navigation, edge cases, legacy localStorage
migration, zero horizontal overflow, and zero clipped SVG text across viewports.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import math
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent

VIEWPORTS = {
    "desktop": (1440, 1000),
    "ipad-landscape": (1194, 834),
    "ipad-portrait": (834, 1194),
    "mobile": (390, 844),
    "wide": (1920, 1080),
}

SVG_BOUNDS_JS = r"""
() => {
  const problems = [];
  const hero = document.querySelector('#bench-hero');
  if (!hero) return ['missing #bench-hero'];
  for (const svg of hero.querySelectorAll('svg')) {
    const box = svg.getBoundingClientRect();
    if (box.width === 0 || box.height === 0) continue;
    for (const t of svg.querySelectorAll('text')) {
      const r = t.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      if (r.left < box.left - 2 || r.right > box.right + 2 || r.top < box.top - 2 || r.bottom > box.bottom + 2) {
        problems.push(`SVG text out of bounds: "${t.textContent.trim().slice(0, 50)}" (${Math.round(r.left)}..${Math.round(r.right)}, ${Math.round(r.top)}..${Math.round(r.bottom)} vs ${Math.round(box.left)}..${Math.round(box.right)}, ${Math.round(box.top)}..${Math.round(box.bottom)})`);
      }
    }
  }
  return [...new Set(problems)];
}
"""

POINTS_JS = r"""
() => [...document.querySelectorAll('#bench-hero .bh-pt')].map(el => ({
  series: el.dataset.series,
  legend: el.dataset.legend,
  commit: Number(el.dataset.commit),
  bench: Number(el.dataset.bench),
  source: el.dataset.source,
  value: Number(el.dataset.value),
  lo: Number(el.dataset.lo),
  hi: Number(el.dataset.hi),
  sig: el.dataset.sig,
}))
"""


def serve(site: Path):
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(site))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}/"


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    assert abs(actual - expected) <= tol, f"{label}: got {actual}, expected {expected} (tol {tol})"


def expected_chain(data: dict, fig: dict, since: int) -> dict[int, tuple[float, float, float]]:
    ledger = sorted(
        (r for r in data["records"] if r["source"] == "ledger"),
        key=lambda r: r["after"],
    )
    by = {(c["c"], c["vs"]): c for c in fig["changes"] if c["source"] == "ledger"}
    out: dict[int, tuple[float, float, float]] = {}
    L = V = 0.0
    for r in ledger:
        if r["after"] <= since:
            continue
        c = by.get((r["after"], r["before"]))
        if not c:
            break
        if not out:
            out[since] = (0.0, 0.0, 0.0)
        L += math.log1p(c["m"] / 100.0)
        V += (c["e"] / (100.0 + c["m"])) ** 2
        h = math.sqrt(V)
        out[r["after"]] = (100.0 * math.expm1(L), 100.0 * math.expm1(L - h), 100.0 * math.expm1(L + h))
    return out


def expected_cpu_pts(data: dict, fig: dict, cpu: str, from_major: int) -> dict[tuple[int, int], float]:
    ci = str(data["cpus"].index(cpu))
    out: dict[tuple[int, int], float] = {}
    for l in fig["lines"]:
        if l["computed"] or l["measured_by"] < from_major:
            continue
        for p in l["points"]:
            if p.get("k") and ci in p["k"]:
                out[(p["c"], l["measured_by"])] = p["k"][ci][0]
    return out


def exercise(browser, url: str, output: Path | None, layout: str, theme: str) -> None:
    width, height = VIEWPORTS[layout]
    touch = layout.startswith("ipad") or layout == "mobile"
    context = browser.new_context(viewport={"width": width, "height": height}, has_touch=touch)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))

    allowed_widget_urls = {
        "https://api.github.com/repos/lmmx/wikidata-pq",
        "https://api.github.com/repos/lmmx/wikidata-pq/releases/latest",
    }

    def on_console(msg) -> None:
        if msg.type != "error":
            return
        loc = msg.location.get("url", "") if isinstance(msg.location, dict) else ""
        if loc in allowed_widget_urls and ("status of 403" in msg.text or "status of 404" in msg.text):
            # Material for MkDocs repo widget (unauthenticated rate limit 403 / no releases 404)
            return
        errors.append(f"console.{msg.type}: {msg.text} ({loc})")

    page.on("console", on_console)

    if theme == "slate":
        page.add_init_script("""
          localStorage.setItem('/.__palette', JSON.stringify({
            index: 1, color: { scheme: 'slate', primary: 'white', accent: 'indigo' }
          }));
        """)
        page.emulate_media(color_scheme="dark")

    page.goto(url, wait_until="networkidle")
    if theme == "slate":
        page.evaluate("document.body.setAttribute('data-md-color-scheme', 'slate')")

    hero = page.locator("#bench-hero")
    hist = page.locator("#bench-history")
    expect(hero.locator("svg").first).to_be_visible()

    data = page.evaluate("fetch(document.querySelector('#bench-hero').dataset.src).then(r => r.json())")
    fig_by_key = {f["key"]: f for f in data["figures"]}
    epyc_idx = str(data["cpus"].index("EPYC 7763"))
    since_133 = next(i for i, c in enumerate(data["commits"]) if c["pr"] == 133)

    def select(label: str, group: str) -> None:
        hero.get_by_role("radiogroup", name=group, exact=True).get_by_role("radio", name=label, exact=True).click()

    def check_checked(label: str, group: str) -> None:
        expect(hero.get_by_role("radiogroup", name=group, exact=True).get_by_role("radio", name=label, exact=True)).to_have_attribute("aria-checked", "true")

    def check_layout(stage: str) -> None:
        sw = page.evaluate("document.documentElement.scrollWidth")
        iw = page.evaluate("window.innerWidth")
        assert sw <= iw + 1, f"{layout}/{theme} {stage}: overflow {sw} > {iw}"
        svg_probs = page.evaluate(SVG_BOUNDS_JS)
        assert not svg_probs, f"{layout}/{theme} {stage}: {svg_probs}"

    def shot(name: str, target: str | None = None) -> None:
        if not output:
            return
        page.wait_for_timeout(120)
        if target == "hero":
            hero.screenshot(path=output / name)
            return
        if target:
            page.locator(target).scroll_into_view_if_needed()
            page.wait_for_timeout(80)
        else:
            page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=output / name)

    # 1. Default view: Measured wall -> Core 1x -> All (total + stages), EPYC 7763, b11+
    check_checked("Measured wall", "Metric group")
    check_checked("Core 1× run", "Scope")
    check_checked("All (total + stages)", "Series")
    check_checked("One runner CPU", "View")
    assert hero.locator(".bh-badge").text_content() == "Measured"
    assert hero.locator(".bh-series-total").count() >= 1

    pts = page.evaluate(POINTS_JS)
    core_wall = ["measured_wall", "split_wall_total", "wall", "finalise_wall"]
    assert {p["series"] for p in pts} == set(core_wall)
    for key in core_wall:
        exp = expected_cpu_pts(data, fig_by_key[key], "EPYC 7763", 11)
        got = {(p["commit"], p["bench"]): p["value"] for p in pts if p["series"] == key}
        assert set(got) == set(exp), f"{key} commit/bench set mismatch"
        for k, v in exp.items():
            assert_close(got[k], v, 1e-6, f"default {key} {k}")

    # Verify harness lines are never bridged across major versions (one polyline per (series, major))
    pl_benches = page.evaluate(
        "[...document.querySelectorAll('#bench-hero svg polyline[data-bench]')].map(e => [e.dataset.series, e.dataset.bench])"
    )
    assert len(pl_benches) == len(set(map(tuple, pl_benches))), f"duplicate polyline: {pl_benches}"
    check_layout("wall-default")
    if layout == "desktop" and theme == "default":
        shot("after-desktop-wall.png")
    if layout == "desktop" and theme == "slate":
        shot("after-desktop-dark.png", "hero")
    if layout == "mobile":
        shot("after-mobile-wall.png")
        shot("after-mobile-chart.png", "#bench-hero .bh-hero-chart")

    # 2. Focus / pin / Reset focus / Escape & keyboard navigation
    leg_btn = hero.locator('.bh-ws-item[data-key="split_wall_total"]')
    reset_btn = hero.get_by_role("button", name="Reset focus", exact=True)
    leg_btn.click()
    expect(leg_btn).to_have_attribute("aria-pressed", "true")
    expect(reset_btn).to_be_visible()
    assert hero.locator(".bh-line.is-dim").count() >= 1
    reset_btn.click()
    expect(reset_btn).to_be_hidden()
    assert hero.locator(".bh-line.is-dim").count() == 0

    plot_hit = hero.locator('[data-hero-id="plot"]')
    plot_hit.focus()
    plot_hit.press("ArrowLeft")
    plot_hit.press("ArrowDown")
    plot_hit.press("Enter")
    expect(reset_btn).to_be_visible()
    plot_hit.press("Escape")
    expect(reset_btn).to_be_hidden()

    # Radiogroup roving arrow nav
    grp_radio = hero.get_by_role("radiogroup", name="Metric group", exact=True).get_by_role("radio", name="Measured wall", exact=True)
    grp_radio.focus()
    grp_radio.press("ArrowRight")
    check_checked("Measured CPU", "Metric group")
    select("Measured wall", "Metric group")

    # 3. Single-series drill-down & shift-left companion total
    select("Split + route", "Series")
    expect(hero.locator(".bh-callout")).to_contain_text("Shift-left guard")
    expect(hero.locator(".bh-callout")).to_contain_text("Wall, split + pipeline + finalise (measured)")
    check_layout("wall-split-single")

    # 4. Wall timing-boundary isolation: 3x and link scopes
    select("Scaling (3× rows)", "Scope")
    pts_x3 = page.evaluate(POINTS_JS)
    assert {p["series"] for p in pts_x3} == {"finalise_x3_wall"}
    select("Emulated link (Hub)", "Scope")
    check_checked("All (finalise 0/7/60 MB/s)", "Series")
    pts_link = page.evaluate(POINTS_JS)
    assert {p["series"] for p in pts_link} == {"finalise_link_0_wall", "finalise_link_7_wall", "finalise_link_60_wall"}
    check_layout("wall-link")

    # 5. Measured CPU group
    select("Measured CPU", "Metric group")
    check_checked("Core stages (1×)", "Scope")
    check_checked("All (total + stages)", "Series")
    pts_cpu = page.evaluate(POINTS_JS)
    assert {p["series"] for p in pts_cpu} == {"measured_cpu", "split_cpu_total", "cpu_total", "finalise_cpu"}
    select("Sub-stages (1×)", "Scope")
    select("All (finalise)", "Series")
    assert {p["series"] for p in page.evaluate(POINTS_JS)} == {"finalise_cpu", "compact_cpu", "sort_cpu"}
    select("Finalise phases (3× − 1×)", "Scope")
    check_layout("cpu-phases-pb")
    select("Split & pipeline phases (1×)", "Scope")
    check_layout("cpu-phases-1x")

    # 6. Release ETA (modelled) + earlier dashed models toggle
    select("Release ETA (modelled)", "Metric group")
    expect(hero.locator(".bh-badge").first).to_contain_text("Modelled")
    check_checked("Serial stages (compute)", "Scope")
    check_checked("All (total + stages)", "Series")
    pts_eta = page.evaluate(POINTS_JS)
    eta_keys = ["eta", "split_eta", "pipeline_eta", "finalise_eta"]
    assert {p["series"] for p in pts_eta} == set(eta_keys)
    exp_eta = expected_cpu_pts(data, fig_by_key["eta"], "EPYC 7763", 11)
    got_eta = {(p["commit"], p["bench"]): p["value"] for p in pts_eta if p["series"] == "eta"}
    assert set(got_eta) == set(exp_eta)
    for k, v in exp_eta.items():
        assert_close(got_eta[k], v, 1e-6, f"eta {k}")
    check_layout("eta-serial")
    if layout == "desktop" and theme == "default":
        shot("after-desktop-eta.png")
    if layout == "mobile":
        shot("after-mobile-eta.png")

    select("Total ETA", "Series")
    earlier_cb = hero.locator('[data-hero-id="earlier-toggle"]')
    expect(earlier_cb).to_be_checked()
    assert hero.locator("svg polyline.bh-dashed").count() >= 1
    earlier_cb.uncheck()
    assert hero.locator("svg polyline.bh-dashed").count() == 0
    earlier_cb.check()

    select("Overlapped + transfers", "Scope")
    pts_ov = page.evaluate(POINTS_JS)
    assert {p["series"] for p in pts_ov} == {
        "release_wall_link_7_modelled",
        "release_wall_link_30_modelled",
        "release_wall_link_60_modelled",
        "release_wall_link_120_modelled",
    }
    check_layout("eta-overlap")

    # 7. Peak memory (measured vs modelled release-scale separated)
    select("Peak memory", "Metric group")
    check_checked("Measured: stages (1×)", "Scope")
    assert hero.locator(".bh-badge").first.text_content() == "Measured"
    select("Measured: 1 worker & 3×", "Scope")
    assert {p["series"] for p in page.evaluate(POINTS_JS)} == {"worker_peak_mb", "refs_worker_peak_mb"}
    select("Modelled: release scale", "Scope")
    expect(hero.locator(".bh-badge").first).to_contain_text("Modelled")
    assert {p["series"] for p in page.evaluate(POINTS_JS)} == {"release_finalise_rss_mb", "release_bucket_worker_rss_mb"}
    check_layout("memory-release")

    # 8. Disk & files (NO All overlay; unlike units separated)
    select("Disk & files", "Metric group")
    assert hero.get_by_role("radiogroup", name="Metric", exact=True).get_by_role("radio").count() == 3
    assert hero.locator(".bh-ws-item").count() >= 1
    select("Finalise group files (n)", "Metric")
    assert {p["series"] for p in page.evaluate(POINTS_JS)} == {"finalise_files"}
    check_layout("disk-files")

    # 9. Relative overview (%) — dimensionless axis, exact cumulative chain identity, NO backfill
    select("Relative overview (%)", "Metric group")
    expect(hero.locator(".bh-badge").first).to_contain_text("Measured, normalised %")
    pts_rel = page.evaluate(POINTS_JS)
    assert all(p["source"] == "ledger" for p in pts_rel)
    exp_mw_rel = expected_chain(data, fig_by_key["measured_wall"], since_133)
    got_mw_rel = {p["commit"]: (p["value"], p["lo"], p["hi"]) for p in pts_rel if p["series"] == "measured_wall"}
    assert set(got_mw_rel) == set(exp_mw_rel)
    for c, (vm, vlo, vhi) in exp_mw_rel.items():
        assert_close(got_mw_rel[c][0], vm, 1e-6, f"rel measured_wall c{c}")
        assert_close(got_mw_rel[c][1], vlo, 1e-6, f"rel measured_wall lo c{c}")
        assert_close(got_mw_rel[c][2], vhi, 1e-6, f"rel measured_wall hi c{c}")
    # Measured and modelled series never share the relative axis
    for preset, kind, keys in (
        ("Modelled: release ETA", "modelled", {"eta", "split_eta", "pipeline_eta", "finalise_eta"}),
        ("Measured: CPU stages", "measured", {"measured_cpu", "split_cpu_total", "cpu_total", "finalise_cpu"}),
        ("Measured: whole pipeline", "measured",
         {"measured_wall", "measured_cpu", "worker_peak_mb", "finalise_peak_rss_mb", "disk_peak_mb"}),
    ):
        select(preset, "Preset")
        shown = {p["series"] for p in page.evaluate(POINTS_JS)}
        assert shown == keys, (preset, shown)
        assert {fig_by_key[k]["kind"] for k in shown} == {kind}, preset
        expect(hero.locator(".bh-badge").first).to_contain_text(kind.capitalize())
        assert hero.locator("svg polyline[data-series].bh-dashed").count() == (len(keys) if kind == "modelled" else 0)
        check_layout(f"relative {preset}")
        if layout == "desktop" and theme == "default" and kind == "modelled":
            shot("after-desktop-relative-eta.png")
    # Legend chips are show/hide toggles here: pressed means the series is shown
    wall_chip = hero.locator('.bh-ws-item[data-key="measured_wall"]')
    expect(hero.locator('.bh-ws-item[data-key][aria-pressed="true"]')).to_have_count(5)
    wall_chip.click()
    expect(wall_chip).to_have_attribute("aria-pressed", "false")
    expect(wall_chip).to_be_focused()
    assert "measured_wall" not in {p["series"] for p in page.evaluate(POINTS_JS)}
    hero.get_by_role("button", name="Show all", exact=True).click()
    expect(wall_chip).to_have_attribute("aria-pressed", "true")
    # A tap on a chip straight after one on the chart is not lost to the tip closing
    hero.locator('[data-hero-id="plot"]').click()
    wall_chip.click()
    expect(wall_chip).to_have_attribute("aria-pressed", "false")
    wall_chip.click()
    expect(wall_chip).to_have_attribute("aria-pressed", "true")
    # A series hidden in one preset offers no "Show all" in another
    hero.locator('.bh-ws-item[data-key="worker_peak_mb"]').click()
    select("Modelled: release ETA", "Preset")
    expect(hero.locator('[data-hero-id="rel-show-all"]')).to_be_hidden()
    select("Measured: whole pipeline", "Preset")
    hero.get_by_role("button", name="Show all", exact=True).click()
    check_layout("relative-pipeline")
    if layout == "desktop" and theme == "default":
        shot("after-desktop-relative.png")

    # 10. Bench duration (harness runtime; ONLY cpu & absolute modes)
    select("Bench duration", "Metric group")
    expect(hero.locator(".bh-badge").first).to_contain_text("Harness runtime")
    assert hero.get_by_role("radiogroup", name="View", exact=True).get_by_role("radio").count() == 2
    check_layout("bench-duration")

    # 11. Comparison modes on Measured wall: All runners (mixed), Paired (+ backfill toggle), Cumulative
    select("Measured wall", "Metric group")
    select("All runners (mixed)", "View")
    expect(hero.locator(".bh-callout-warn")).to_contain_text("Mixed runner CPUs")
    select("Paired change", "View")
    pts_p_nobf = page.evaluate(POINTS_JS)
    assert all(p["source"] == "ledger" for p in pts_p_nobf)
    assert hero.locator(".bh-marker-sig").count() >= 1
    assert hero.locator(".bh-marker-ns").count() >= 1
    check_layout("paired-nobf")
    if layout == "desktop" and theme == "default":
        shot("after-desktop-paired.png")

    # Backfill toggle must bring in b11 vs #132 even when harness dropdown was 12.0.0+
    hero.locator('[data-hero-id="from-select"]').select_option("12")
    hero.locator('[data-hero-id="backfill-toggle"]').check()
    pts_p_bf = page.evaluate(POINTS_JS)
    bf_pts = [p for p in pts_p_bf if p["source"] == "backfill" and p["series"] == "measured_wall"]
    assert len(bf_pts) == 11, f"expected 10 backfill milestones + #132 ref, got {len(bf_pts)}"
    for ch in fig_by_key["measured_wall"]["changes"]:
        if ch["source"] == "backfill":
            match = next(p for p in bf_pts if p["commit"] == ch["c"])
            assert_close(match["value"], ch["m"], 1e-6, f"backfill c{ch['c']}")
    # The tiles still head the latest merge's own change, not the backfill's 0% reference
    tiles = hero.locator(".bh-kpi-sub").all_text_contents()
    assert tiles and not any("#132" in t or "0 rnd" in t for t in tiles), tiles
    hero.locator('[data-hero-id="backfill-toggle"]').uncheck()

    # Cumulative change never chains backfill
    select("Cumulative change", "View")
    pts_cum = page.evaluate(POINTS_JS)
    assert all(p["source"] == "ledger" for p in pts_cum)
    check_layout("cumulative-wall")

    # 12. Edge cases: Harness 18.0.0 only, sparse runner, retired phase empty state
    select("One runner CPU", "View")
    hero.locator('[data-hero-id="from-select"]').select_option("18")
    pts_b18 = page.evaluate(POINTS_JS)
    assert {p["bench"] for p in pts_b18} == {18}
    select("Measured CPU", "Metric group")
    select("Split & pipeline phases (1×)", "Scope")
    select("All (pipeline, historical)", "Series")
    expect(hero.locator(".bh-empty")).to_be_visible()

    # Data table opens cleanly
    hero.locator('[data-hero-id="from-select"]').select_option("11")
    select("Measured wall", "Metric group")
    select("Core 1× run", "Scope")
    det = hero.locator("details.bh-data-table")
    det.locator("summary").click()
    expect(det.locator("tbody tr").first).to_be_visible()
    page.set_viewport_size({"width": width, "height": height - 60})
    page.wait_for_timeout(300)
    expect(det.locator("tbody tr").first).to_be_visible()

    # Summary table row & catalog quick-jump
    hist.locator("details.bh-catalog summary").click()
    expect(hist.locator("details.bh-catalog tbody tr")).to_have_count(len(data["figures"]))
    for title, kind in (("Measured on the sample", "Measured"), ("Modelled for a release (ETA)", "Modelled")):
        kinds = hist.get_by_role("table", name=title, exact=True).locator("tbody .bh-badge").all_text_contents()
        assert kinds and set(kinds) == {kind}, (title, kinds)
    hist.get_by_role("table", name="Modelled for a release (ETA)", exact=True).locator("tbody tr").first.click()
    check_checked("Release ETA (modelled)", "Metric group")

    # 13. Legacy localStorage migration (bench-history-2 -> bench-history-3)
    page.evaluate("""() => {
      localStorage.removeItem('bench-history-3');
      localStorage.setItem('bench-history-2', JSON.stringify({
        view: 'paired', cpu: 'EPYC 9V74', from: 8, backfill: true
      }));
    }""")
    page.reload(wait_until="networkidle")
    check_checked("Paired change", "View")
    expect(hero.locator('[data-hero-id="from-select"]')).to_have_value("8")
    expect(hero.locator('[data-hero-id="backfill-toggle"]')).to_be_checked()
    select("One runner CPU", "View")
    expect(hero.locator('[data-hero-id="cpu-select"]')).to_have_value("EPYC 9V74")

    assert not errors, errors
    context.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "site")
    parser.add_argument("--url", help="full URL of a built History page")
    parser.add_argument("--chromium", help="path to an installed Chromium binary")
    parser.add_argument("--out", type=Path, help="directory for screenshots")
    parser.add_argument("--layout", choices=tuple(VIEWPORTS), action="append")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    server, url = (None, args.url) if args.url else serve(args.site)
    if not args.url:
        url += "guide/bench-history/"
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chromium)
            try:
                for layout in args.layout or VIEWPORTS:
                    for theme in ("default", "slate") if layout == "desktop" else ("default",):
                        exercise(browser, url, args.out, layout, theme)
                        print(f"chromium: {layout}, {theme} passed", flush=True)
            finally:
                browser.close()
    finally:
        if server:
            server.shutdown()


if __name__ == "__main__":
    main()
