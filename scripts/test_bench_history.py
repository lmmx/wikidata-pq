"""Unit tests for scripts/bench_history.py contract metadata and data invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench_history as bh  # noqa: E402


def test_every_static_figure_has_valid_contract() -> None:
    for key, _label, _unit, _group, _back in bh.FIGURES:
        kind, boundary, role = bh.contract_of(key)
        assert kind in ("measured", "modelled", "harness"), (key, kind)
        assert isinstance(boundary, str) and boundary, (key, boundary)
        assert role in ("total", "component", "variant", "standalone"), (key, role)


def test_dynamic_phase_contracts_and_unknown_rejection() -> None:
    assert bh.contract_of("phase:split:dump.write_chunk") == (
        "measured",
        "phase_split",
        "component",
    )
    assert bh.contract_of("phase:pipeline:process.normalise_in_schema") == (
        "measured",
        "phase_pipeline",
        "component",
    )
    assert bh.contract_of("phase:per_byte:sort_by_id._sorted") == (
        "measured",
        "phase_per_byte",
        "component",
    )
    with pytest.raises(KeyError):
        bh.contract_of("phase:unknown:fn")
    with pytest.raises(KeyError):
        bh.contract_of("not_a_real_metric")


def test_boundaries_never_mix_units_or_kinds() -> None:
    by_boundary: dict[str, list[tuple[str, str, str]]] = {}
    for key, _label, unit, _group, _back in bh.FIGURES:
        kind, boundary, _role = bh.contract_of(key)
        by_boundary.setdefault(boundary, []).append((key, unit, kind))
    for boundary, members in by_boundary.items():
        units = {u for _, u, _ in members}
        kinds = {k for _, _, k in members}
        assert len(units) == 1, f"boundary {boundary} mixes units: {members}"
        assert len(kinds) == 1, f"boundary {boundary} mixes kinds: {members}"


def test_bench_duration_summation_and_missing() -> None:
    assert bh.bench_duration({}) == {}
    assert bh.bench_duration({"durations": {"parity_s": 5.0}}) == {}
    got = bh.bench_duration(
        {
            "durations": {
                "setup_s": 100.0,
                "parity_s": 10.0,
                "arms": {
                    "before": {"core": 50.0, "misfit": 20.0, "link": 30.0},
                    "after": {"core": 55.0, "misfit": 25.0, "link": 35.0},
                },
            }
        }
    )
    assert got["bench_duration_setup_s"] == 100.0
    assert got["bench_duration_timed_s"] == 115.0
    assert got["bench_duration_supplementary_s"] == 110.0
    assert got["bench_duration_total_s"] == 325.0


def test_paired_and_backfill_sign_convention(monkeypatch: pytest.MonkeyPatch) -> None:
    # Synthetic git history of 3 commits c0 -> c1 -> c2
    shas = ["a" * 40, "b" * 40, "c" * 40]
    log_lines = [
        f"{shas[2]}\x002026-12-25T00:00:00+00:00\x00feat: latest (#133)",
        f"{shas[1]}\x002026-12-24T00:00:00+00:00\x00feat: middle (#132)",
        f"{shas[0]}\x002026-12-23T00:00:00+00:00\x00feat: older (#120)",
    ]

    def fake_git(*args: str) -> str:
        if args[0] == "log":
            return "\n".join(log_lines) + "\n"
        if args[0] == "rev-parse":
            return shas[2] + "\n"
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(bh, "git", fake_git)

    ledger_entry = (
        {
            "bench": "12.0.0",
            "tier": "quick",
            "commit": shas[2],
            "previous": shas[1],
            "run": "1001",
            "source": "ledger",
        },
        [
            {
                "round": 1,
                "order": "ab",
                "machine": {"cpu": "AMD EPYC 7763 64-Core Processor"},
                "arms": {"before": {"sha": shas[1]}, "after": {"sha": shas[2]}},
                "runs": [
                    {"arm": "before", "measured_wall": 50.0, "eta": 20000.0},
                    {"arm": "after", "measured_wall": 40.0, "eta": 16000.0},
                ],
                "durations": {
                    "setup_s": 10.0,
                    "parity_s": 2.0,
                    "arms": {"before": {"core": 20.0}, "after": {"core": 18.0}},
                },
            },
            {
                "round": 1,
                "order": "ba",
                "machine": {"cpu": "AMD EPYC 7763 64-Core Processor"},
                "arms": {"before": {"sha": shas[1]}, "after": {"sha": shas[2]}},
                "runs": [
                    {"arm": "before", "measured_wall": 50.0, "eta": 20000.0},
                    {"arm": "after", "measured_wall": 40.0, "eta": 16000.0},
                ],
            },
        ],
    )
    # Backfill: older commit (c0, 100s) vs reference #132 (c1, 50s) -> older is +100% slower!
    backfill_entry = (
        {
            "bench": "11.0.0",
            "tier": "quick",
            "commit": shas[1],
            "previous": shas[0],
            "reference": "after",
            "run": "https://github.com/lmmx/wikidata-pq/actions/runs/2002",
            "source": "backfill",
        },
        [
            {
                "round": 1,
                "order": "ab",
                "machine": {"cpu": "AMD EPYC 9V45 96-Core Processor"},
                "arms": {"before": {"sha": shas[0]}, "after": {"sha": shas[1]}},
                "runs": [
                    {"arm": "before", "measured_wall": 100.0, "eta": 40000.0},
                    {"arm": "after", "measured_wall": 50.0, "eta": 20000.0},
                ],
            },
            {
                "round": 1,
                "order": "ba",
                "machine": {"cpu": "AMD EPYC 9V45 96-Core Processor"},
                "arms": {"before": {"sha": shas[0]}, "after": {"sha": shas[1]}},
                "runs": [
                    {"arm": "before", "measured_wall": 100.0, "eta": 40000.0},
                    {"arm": "after", "measured_wall": 50.0, "eta": 20000.0},
                ],
            },
        ],
    )

    built = bh.build([ledger_entry, backfill_entry], "master")
    assert built["cpus"] == ["EPYC 7763", "EPYC 9V45"]
    assert len(built["commits"]) == 3
    assert built["starts"] == {"12": 1}

    bf_rec = next(r for r in built["records"] if r["source"] == "backfill")
    assert bf_rec["reference"] == "after"
    assert "reference" not in next(r for r in built["records"] if r["source"] == "ledger")

    f_mw = next(f for f in built["figures"] if f["key"] == "measured_wall")
    assert (f_mw["kind"], f_mw["boundary"], f_mw["role"]) == ("measured", "wall_core", "total")

    ledger_ch = next(c for c in f_mw["changes"] if c["source"] == "ledger")
    assert (ledger_ch["c"], ledger_ch["vs"]) == (2, 1)
    assert ledger_ch["m"] == pytest.approx(-20.0)

    bf_ch = next(c for c in f_mw["changes"] if c["source"] == "backfill")
    assert (bf_ch["c"], bf_ch["vs"]) == (0, 1)
    assert bf_ch["m"] == pytest.approx(100.0)

    f_bd = next(f for f in built["figures"] if f["key"] == "bench_duration_total_s")
    assert (f_bd["kind"], f_bd["boundary"], f_bd["role"]) == ("harness", "bench_duration", "total")
    assert len(f_bd["lines"]) == 1
    assert len(f_bd["lines"][0]["points"]) == 1
    assert f_bd["lines"][0]["points"][0]["m"] == pytest.approx(50.0)


def test_generated_json_if_present() -> None:
    path = ROOT / "docs" / "assets" / "bench-history.json"
    if not path.exists():
        pytest.skip("docs/assets/bench-history.json not generated")
    data = json.loads(path.read_text())
    assert len(data["figures"]) >= 50
    for f in data["figures"]:
        assert f["kind"] == bh.contract_of(f["key"])[0]
        assert f["boundary"] == bh.contract_of(f["key"])[1]
        assert f["role"] == bh.contract_of(f["key"])[2]
    bf = [r for r in data["records"] if r["source"] == "backfill"]
    assert all(r.get("reference") == "after" for r in bf)
    # Never mix local/workstation/swarm records into deployed data
    assert all(r["source"] in ("ledger", "backfill") for r in data["records"])
