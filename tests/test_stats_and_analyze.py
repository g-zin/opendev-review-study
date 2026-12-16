"""Unit and empirical verification tests for src/stats_utils.py and src/analyze.py (H1-H4)."""

from __future__ import annotations

from pathlib import Path
import math
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ConstantInputWarning
from statsmodels.stats.multitest import multipletests

from src import analyze, case_studies, clean_data, collect_opendev, stats_utils, visualize
from src.exploratory import inspect_raw, inspect_suspects

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_CSV = REPO_ROOT / "data" / "patches_clean.csv"


def test_stats_utils_cliffs_delta_and_visualize_parity() -> None:
    """src/analyze.py and src/visualize.py share exact Cliff's delta math via src/stats_utils.py."""
    x = np.array([10.0, 12.0, 15.0, np.nan, 20.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    d_full, mag_full, u_stat, p_full = stats_utils.cliffs_delta_full(x, y)
    d_vis, mag_vis, p_vis = visualize.cliffs_delta(x, y)

    assert d_full == pytest.approx(1.0)
    assert mag_full == "Large"
    assert u_stat == pytest.approx(16.0)
    assert d_vis == pytest.approx(d_full)
    assert mag_vis == mag_full.lower()
    assert p_vis == pytest.approx(p_full)

    # Identical samples yield delta = 0.0 (Negligible)
    d0, mag0, _, _ = stats_utils.cliffs_delta_full([1, 2, 3], [1, 2, 3])
    assert d0 == pytest.approx(0.0)
    assert mag0 == "Negligible"

    with pytest.raises(ValueError):
        stats_utils.cliffs_delta_full([np.nan], [1.0, 2.0])


def test_holm_bonferroni_matches_statsmodels() -> None:
    """Step-down Holm-Bonferroni matches statsmodels.stats.multitest identically."""
    pvals = [9.97e-281, 6.28e-256, 4.62e-277, 0.1199, 0.5310, 8.71e-04, 2.89e-12]
    ours = stats_utils.holm_bonferroni(pvals)
    _, expected, _, _ = multipletests(pvals, alpha=0.05, method="holm")

    assert len(ours) == len(expected)
    for a, b in zip(ours, expected):
        assert math.isclose(a, float(b), rel_tol=1e-12, abs_tol=1e-15)
    assert stats_utils.holm_bonferroni([]) == []

    # Step-down monotonicity guard: unsorted p-values must enforce running maximum
    assert stats_utils.holm_bonferroni([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])

    # Romano (2006) exact threshold boundaries
    assert stats_utils.cliffs_delta_magnitude(0.1469) == "Negligible"
    assert stats_utils.cliffs_delta_magnitude(0.147) == "Small"
    assert stats_utils.cliffs_delta_magnitude(-0.33) == "Medium"
    assert stats_utils.cliffs_delta_magnitude(0.474, lowercase=True) == "large"

    with pytest.raises(ValueError, match="NaN"):
        stats_utils.holm_bonferroni([0.01, float("nan"), 0.05])


def test_format_p_value_and_rho_magnitude() -> None:
    """Verify safe p-value formatting and Spearman magnitude bands."""
    assert stats_utils.format_p_value(float("nan"), with_prefix=True) == "p = n/a"
    assert stats_utils.format_p_value(0.0, with_prefix=False) == "< 1e-300"
    assert stats_utils.format_p_value(0.1199, with_prefix=False) == "0.1199"
    assert stats_utils.rho_magnitude(0.05) == "Negligible"
    assert stats_utils.rho_magnitude(-0.21) == "Small"
    assert stats_utils.rho_magnitude(0.445) == "Moderate"
    assert stats_utils.rho_magnitude(0.510) == "Strong"


def test_master_holm_h1_to_h4_reproduces_verified_findings() -> None:
    """All 20 primary H1-H4 tests and Holm-Bonferroni FWER outcomes match verified study findings."""
    df = pd.read_csv(PATCHES_CSV)
    rows = analyze.print_master_holm_summary(df)
    assert len(rows) == 20

    by_test = {r["Primary Test"]: r for r in rows}
    assert sum(1 for r in rows if r["Sig (0.05)"] == "Yes") == 18
    assert sum(1 for r in rows if r["Sig (0.05)"] == "No") == 2

    # Key headline effect sizes and Holm outcomes
    assert by_test["Neg Vote Ever vs. None (All, Human)"]["Effect Size"] == "d = +0.856"
    assert by_test["Divergent (+ & -) vs. Non-Div (All, Human)"]["Effect Size"] == "d = +0.887"
    assert by_test["Human Reviewers <-> Comments (All, Human)"]["Effect Size"] == "rho = +0.510"
    assert by_test["Human vs. AI Agent Owner (Human Inline)"]["Effect Size"] == "d = +0.456"
    assert by_test["Human vs. AI Agent Owner (+AI Sensitivity)"]["Effect Size"] == "d = -0.052"
    assert by_test["Human vs. AI Agent Owner (+AI Sensitivity)"]["Sig (0.05)"] == "No"
    assert by_test["2+ vs. 1 Patch Set (Human-Owned, Human)"]["Effect Size"] == "d = +0.481"
    assert by_test["Patch Churn <-> Comments (Human-Owned)"]["Effect Size"] == "rho = +0.293"
    assert by_test["Primary vs. Backport (Human-Owned)"]["Effect Size"] == "d = +0.262"
    assert by_test["Touches CI/Build File vs. None (All, Human)"]["Sig (0.05)"] == "No"
    assert by_test["MERGED vs. ABANDONED (All, Human)"]["Effect Size"] == "d = +0.076"
    assert by_test["MERGED vs. ABANDONED (All, Human)"]["Magnitude"] == "Negligible"


def test_h1_to_h4_detail_and_sensitivity_tables(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify H1-H4 detailed/gradient/sensitivity tables and preserved '+' signs in tabulate output."""
    df = pd.read_csv(PATCHES_CSV)

    h1_rows = analyze.analyze_h1_pushback_and_divergence(df)
    h1_out = capsys.readouterr().out
    assert len(h1_rows) == 8
    h1_by_test = {r["Test"]: r for r in h1_rows}
    assert h1_by_test["H1a Primary (Inline Total)"]["Cliff's d"] == "+0.856"
    assert h1_by_test["H1b Divergent (Hirao TSE'22)"]["Cliff's d"] == "+0.887"
    assert "| +0.856" in h1_out
    assert "Negative-Only (no + vote)" in h1_out
    assert "89.6%" in h1_out
    assert "2.0%" in h1_out

    h2_rows = analyze.analyze_h2_reviewers_and_actors(df)
    h2_out = capsys.readouterr().out
    assert len(h2_rows) == 13
    h2_by_test = {r["Test"]: r for r in h2_rows}
    assert h2_by_test["H2a Multi-Rev (Human Inline)"]["Cliff's d"] == "+0.460"
    assert "| +0.460" in h2_out
    assert "H2 Sensitivity Check 2" in h2_out
    assert "+0.350 (Medium)" in h2_out
    assert "| +0.666" in h2_out
    assert "Shifted (Small -> Medium)" in h2_out

    h3_rows = analyze.analyze_h3_size_and_iterations(df)
    h3_out = capsys.readouterr().out
    assert len(h3_rows) == 8
    h3_by_test = {r["Test"]: r for r in h3_rows}
    assert h3_by_test["H3a Patch Sets (Human: 2+ vs 1)"]["Cliff's d"] == "+0.481"
    assert "| +0.481" in h3_out

    h4_rows = analyze.analyze_h4_context_rechecks_and_outcome(df)
    h4_out = capsys.readouterr().out
    assert len(h4_rows) == 13
    h4_by_test = {r["Test"]: r for r in h4_rows}
    assert h4_by_test["H4a Primary vs Backport (Human-Owned)"]["Cliff's d"] == "+0.262"
    assert "| +0.262" in h4_out


def test_cwd_independent_cli_defaults_across_all_scripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All src/*.py and src/exploratory/*.py CLI defaults anchor to REPO_ROOT regardless of CWD."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        monkeypatch.chdir(tmp_dir)
        try:
            expected_paths = [
                analyze.parse_args([]).data,
                case_studies.parse_args([]).json,
                case_studies.parse_args([]).csv,
                clean_data.parse_args([]).input,
                clean_data.parse_args([]).clean_output,
                clean_data.parse_args([]).registry_csv,
                clean_data.parse_args([]).patches_csv,
                collect_opendev.parse_args([]).output,
                collect_opendev.parse_args([]).checkpoint_dir,
                visualize.parse_args([]).data,
                visualize.parse_args([]).out_dir,
                inspect_raw.parse_args([]).input,
                inspect_suspects.RAW_PATH,
            ]
            for p in expected_paths:
                assert p.is_absolute(), f"Default path is not absolute: {p}"
                assert REPO_ROOT in p.parents or p == REPO_ROOT, f"Path not anchored under REPO_ROOT: {p}"

            # Verify subprocess execution from outside REPO_ROOT works without explicit --data flag
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "src" / "analyze.py"), "--hypothesis", "master"],
                cwd=str(tmp_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            assert "Loaded 4,202 patches" in proc.stdout
            assert "18/20 tests" in proc.stdout
            assert "| d = +0.856" in proc.stdout
        finally:
            monkeypatch.undo()


def test_external_reviewer_sensitivity_check(capsys: pytest.CaptureFixture[str]) -> None:
    """4th sensitivity check (human_inline_reviewer) reproduces all 16 H1-H4 comment tests cleanly."""
    df = pd.read_csv(PATCHES_CSV)
    rows = analyze.analyze_external_reviewer_sensitivity(df)
    out = capsys.readouterr().out

    assert len(rows) == 16
    assert sum(1 for r in rows if r["Sig (0.05)"] == "Yes") == 15
    assert sum(1 for r in rows if r["Sig (0.05)"] == "No") == 1
    assert "8,687 external-reviewer comments (62.5% of 13,906 total; excluded 5,219 author replies/self-notes)" in out
    assert "-0.000" not in out

    by_test = {r["Test"]: r for r in rows}
    assert by_test["Neg Vote Ever vs. None (All)"]["Ext-Rev Only"] == "d = +0.852 (Large)"
    assert by_test["Divergent (+ & -) vs. Non-Div (All)"]["Ext-Rev Only"] == "d = +0.878 (Large)"
    assert by_test["Human Reviewers <-> Comments (All)"]["Ext-Rev Only"] == "rho = +0.527 (Strong)"
    assert by_test["Human vs. AI Agent Owner"]["Ext-Rev Only"] == "d = +0.399 (Medium)"
    assert by_test["2+ vs. 1 Patch Set (Human-Owned)"]["Ext-Rev Only"] == "d = +0.444 (Medium)"
    assert by_test["2+ vs. 1 Patch Set (Human-Owned)"]["Stability"] == "Band step (Large -> Medium)"
    assert by_test["Patch Churn <-> Comments (Human-Owned)"]["Ext-Rev Only"] == "rho = +0.293 (Small)"
    assert by_test["Primary vs. Backport (Human-Owned)"]["Ext-Rev Only"] == "d = +0.235 (Small)"
    assert by_test["Recheck >=1 vs. 0 (Human-Owned)"]["Ext-Rev Only"] == "d = +0.122 (Negligible)"
    assert by_test["Touches CI/Build File vs. None (All)"]["Sig (0.05)"] == "No"
    assert by_test["Touches CI/Build File vs. None (All)"]["Holm p_adj"] == "0.1155"
    assert by_test["MERGED vs. ABANDONED (All)"]["Ext-Rev Only"] == "d = +0.096 (Negligible)"

    # Verify CLI --hypothesis sensitivity routing
    assert analyze.main(["--hypothesis", "sensitivity"]) == 0
    cli_out = capsys.readouterr().out
    assert "4th Sensitivity Check: External-Reviewer Inline Comments Only" in cli_out
    assert "| +0.017" in cli_out

    # Verify missing-column guard for all required columns
    for col in ("human_inline_total", "human_inline_reviewer", "human_inline_owner_replies"):
        with pytest.raises(ValueError, match="Missing required column"):
            analyze.analyze_external_reviewer_sensitivity(df.drop(columns=[col]))


def test_external_reviewer_sensitivity_parity_and_edge_cases(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify master-table parity, Holm-Bonferroni parity, --hypothesis all wiring, and zero-total safety."""
    df = pd.read_csv(PATCHES_CSV)
    master_rows = analyze.print_master_holm_summary(df)
    sens_rows = analyze.analyze_external_reviewer_sensitivity(df)
    capsys.readouterr()

    # Exact 1-to-1 parity between the 16 human-comment master tests and sensitivity Primary (Total) column
    non_comment_master_tests = {
        "Human vs. AI Agent Owner (+AI Sensitivity)",
        "AI vs. Human Owner: Patch Churn (LOC)",
        "AI vs. Human Owner: Review Duration (h)",
        "Recheck >=1 vs. 0 (All, Duration h)",
    }
    master_comment_rows = [r for r in master_rows if r["Primary Test"] not in non_comment_master_tests]
    assert len(master_comment_rows) == len(sens_rows) == 16
    for m_row, s_row in zip(master_comment_rows, sens_rows):
        assert m_row["ID"] == s_row["ID"]
        assert m_row["Test"] == s_row["Metric"]
        assert f"{m_row['Effect Size']} ({m_row['Magnitude']})" == s_row["Primary (Total)"]

    # Holm-Bonferroni parity check against statsmodels on parsed raw p-values (exact sig flags & rank-order scaling)
    raw_ps = [float(r["Raw p (Ext-Rev)"]) for r in sens_rows]
    reject, expected_adj, _, _ = multipletests(raw_ps, alpha=0.05, method="holm")
    for row, is_sig, exp_p in zip(sens_rows, reject, expected_adj):
        assert row["Sig (0.05)"] == ("Yes" if is_sig else "No")
        actual_p = float(row["Holm p_adj"])
        assert math.isclose(actual_p, float(exp_p), rel_tol=0.02, abs_tol=1e-12)

    # CLI --hypothesis all runs both Master summary and 4th sensitivity check
    assert analyze.main(["--hypothesis", "all"]) == 0
    all_out = capsys.readouterr().out
    assert "Master H1-H4 Summary Table" in all_out
    assert "4th Sensitivity Check: External-Reviewer Inline Comments Only" in all_out

    # All-zero constant-series guard: no ZeroDivisionError, no NaN crash in Holm, no "(Strong)" mislabel
    zero_tot_df = df.copy()
    zero_tot_df["human_inline_total"] = 0
    zero_tot_df["human_inline_reviewer"] = 0
    zero_tot_df["human_inline_owner_replies"] = 0
    with pytest.warns(ConstantInputWarning):
        zero_rows = analyze.analyze_external_reviewer_sensitivity(zero_tot_df)
    zero_out = capsys.readouterr().out
    assert len(zero_rows) == 16
    assert "(0.0% of 0 total; excluded 0 author replies/self-notes)" in zero_out
    assert "nan" not in zero_out.lower()
    spearman_zero_rows = [r for r in zero_rows if r["Metric"] == "Spearman rho"]
    assert len(spearman_zero_rows) == 4
    for r in spearman_zero_rows:
        assert r["Primary (Total)"] == "rho = n/a (N/A)"
        assert r["Ext-Rev Only"] == "rho = n/a (N/A)"
        assert r["Shift"] == "n/a"
        assert r["Raw p (Ext-Rev)"] == "n/a"
        assert r["Holm p_adj"] == "n/a"
        assert r["Sig (0.05)"] == "No"
        assert r["Outcome"] == "Not Sig."
        assert r["Stability"] == "N/A"
