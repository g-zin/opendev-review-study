"""Statistical, distributional, edge-case, and determinism tests for src/visualize.py."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import visualize

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_CSV = REPO_ROOT / "data" / "patches_clean.csv"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _brute_force_cliffs_delta(x: list[float], y: list[float]) -> float:
    wins = 0
    losses = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                wins += 1
            elif xi < yj:
                losses += 1
    return (wins - losses) / (len(x) * len(y))


def _make_synthetic_df(n: int = 12) -> pd.DataFrame:
    """Build a minimal valid DataFrame covering all columns required by src.visualize."""
    half = n // 2
    return pd.DataFrame(
        {
            "total_raw_messages": [5] * n,
            "human_review_msgs": [2] * n,
            "ai_agent_review_msgs": [0] * n,
            "pure_recheck_msgs": [1] * n,
            "ci_bot_msgs": [1] * n,
            "total_raw_inline_comments": [3] * n,
            "human_inline_total": [0, 1, 2, 5, 8, 12] + [0, 1, 3, 4, 6, 10] if n == 12 else list(range(n)),
            "human_ai_assisted_inline": [0] * n,
            "ai_agent_inline_total": [0] * n,
            "pure_trigger_inline_count": [0] * n,
            "ci_bot_inline_total": [0] * n,
            "total_inline_with_ai": [0, 1, 2, 5, 8, 12] + [0, 1, 3, 4, 6, 10] if n == 12 else list(range(n)),
            "has_negative_human_vote_ever": [True] * half + [False] * (n - half),
            "owner_is_human_total": [True] * half + [False] * (n - half),
            "owner_actor_category": ["human"] * half + ["ai_agent"] * (n - half),
            "is_backport": [False] * half + [True] * (n - half),
            "status": ["MERGED"] * half + ["ABANDONED"] * (n - half),
            "num_human_reviewers": [i % 4 for i in range(n)],
            "num_patchsets": [i % 5 + 1 for i in range(n)],
            "churn": [i * 10 for i in range(n)],
            "review_duration_hours": [float(i + 1) for i in range(n)],
            "files_changed": [i % 6 + 1 for i in range(n)],
            "total_recheck_count": [i % 3 for i in range(n)],
            "subject_len": [20 + i for i in range(n)],
            "has_build_or_ci_file": [i % 2 == 0 for i in range(n)],
        }
    )


class TestVisualizeAndStats(unittest.TestCase):
    """Independent statistical verification, helper contracts, edge cases, and determinism."""

    df: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = pd.read_csv(PATCHES_CSV)

    # --- 1. Cliff's delta brute-force, Romano thresholds, NaN handling & errors ---

    def test_cliffs_delta_matches_brute_force_and_romano_thresholds(self) -> None:
        cases = [
            ([1, 2, 3], [4, 5, 6], "large"),
            ([1, 2, 3, 4], [1, 2, 3, 4], "negligible"),
            ([5, 5, 5, 1, 1], [3, 3, 2, 2, 2], "small"),
            ([10, 10, 10, 10, 1, 1], [5, 5, 5, 5, 5, 5], "medium"),
            ([1, np.nan, 2, 3], [4, 5, np.nan, 6], "large"),
        ]
        for x, y, expected_mag in cases:
            with self.subTest(x=x, y=y):
                x_clean = [v for v in x if not np.isnan(v)]
                y_clean = [v for v in y if not np.isnan(v)]
                expected_d = _brute_force_cliffs_delta(x_clean, y_clean)
                delta, mag, p_val = visualize.cliffs_delta(np.array(x), np.array(y))
                self.assertAlmostEqual(delta, expected_d, places=12)
                self.assertEqual(mag, expected_mag)
                self.assertTrue(0.0 <= p_val <= 1.0)

    def test_cliffs_delta_raises_on_empty_or_all_nan(self) -> None:
        with self.assertRaises(ValueError):
            visualize.cliffs_delta([], [1, 2])
        with self.assertRaises(ValueError):
            visualize.cliffs_delta([1, 2], [np.nan, np.nan])

    # --- 2. Independent recomputation vs src.visualize helpers ---

    def test_compute_fig1_breakdown_matches_verified_totals(self) -> None:
        b = visualize.compute_fig1_breakdown(self.df)
        self.assertEqual(b["n_patches"], 4202)
        self.assertEqual(b["total_raw_activity"], 82069)
        self.assertEqual(b["raw_msgs_total"], 64633)
        self.assertEqual(b["m_ci"], 29232)
        self.assertEqual(b["m_sys"], 17209)
        self.assertEqual(b["m_human"], 16497)
        self.assertEqual(b["m_ai"], 1457)
        self.assertEqual(b["m_recheck"], 238)
        self.assertEqual(b["automated_non_review_msgs"], 46679)
        self.assertAlmostEqual(b["automated_non_review_pct"], 100.0 * 46679 / 64633, places=6)
        self.assertEqual(b["raw_inl_total"], 17436)
        self.assertEqual(b["i_human"], 13906)
        self.assertEqual(b["i_recheck"], 2041)
        self.assertEqual(b["i_ai"], 868)
        self.assertEqual(b["i_ci"], 621)
        right_labels = [lbl for lbl, _, _ in b["right_items"]]
        self.assertTrue(any("mostly /PATCHSET_LEVEL" in lbl for lbl in right_labels))

    def test_compute_distribution_stats_matches_independent_recomputation(self) -> None:
        counts = self.df["human_inline_total"].dropna()
        stats = visualize.compute_distribution_stats(counts, high_threshold=5)

        self.assertEqual(stats["n"], 4202)
        self.assertEqual(stats["zero_count"], 2220)
        self.assertAlmostEqual(stats["zero_pct"], 100.0 * (counts == 0).mean(), places=8)
        self.assertEqual(stats["min"], 0)
        self.assertEqual(stats["max"], 393)
        self.assertEqual(stats["q1"], 0.0)
        self.assertEqual(stats["median"], 0.0)
        self.assertEqual(stats["q3"], 2.0)
        self.assertEqual(stats["iqr"], 2.0)
        self.assertAlmostEqual(stats["p90"], 7.9, places=6)
        self.assertAlmostEqual(stats["p95"], 14.0, places=6)
        self.assertAlmostEqual(stats["p99"], 43.99, places=6)
        self.assertAlmostEqual(stats["mean"], 13906 / 4202, places=8)
        self.assertAlmostEqual(stats["std"], float(counts.std(ddof=1)), places=8)
        self.assertAlmostEqual(stats["skew"], float(counts.skew()), places=8)
        self.assertEqual(stats["high_count"], 639)
        self.assertAlmostEqual(stats["high_pct"], 100.0 * 639 / 4202, places=8)
        self.assertEqual(stats["total_comments"], 13906)
        self.assertEqual(stats["high_comment_sum"], 11499)
        self.assertAlmostEqual(stats["high_comment_share_pct"], 100.0 * 11499 / 13906, places=8)
        self.assertEqual(stats["overflow_30_count"], 91)
        self.assertEqual(stats["raw_ticks"], [0, 1, 4, 9, 29, 99, 393])

    def test_compute_group_comparisons_matches_all_four_panels(self) -> None:
        panels = visualize.compute_group_comparisons(self.df)
        self.assertEqual(len(panels), 4)

        p0, p1, p2, p3 = panels
        self.assertEqual((p0["n_a"], p0["n_b"]), (571, 3631))
        self.assertEqual((p0["median_a"], p0["median_b"]), (8.0, 0.0))
        self.assertAlmostEqual(p0["pct_high_a"], 67.6007, places=3)
        self.assertAlmostEqual(p0["pct_high_b"], 6.9678, places=3)
        self.assertAlmostEqual(p0["delta"], 0.856, places=3)
        self.assertEqual(p0["magnitude"], "large")

        self.assertEqual((p1["n_a"], p1["n_b"]), (3491, 289))
        self.assertEqual((p1["median_a"], p1["median_b"]), (1.0, 0.0))
        self.assertAlmostEqual(p1["delta"], 0.456, places=3)
        self.assertEqual(p1["magnitude"], "medium")

        self.assertEqual((p2["n_a"], p2["n_b"]), (3313, 889))
        self.assertAlmostEqual(p2["delta"], 0.198, places=3)
        self.assertEqual(p2["magnitude"], "small")

        self.assertEqual((p3["n_a"], p3["n_b"]), (3554, 648))
        self.assertEqual((p3["q1_a"], p3["median_a"], p3["q3_a"]), (0.0, 0.0, 2.0))
        self.assertEqual((p3["q1_b"], p3["median_b"], p3["q3_b"]), (0.0, 0.0, 2.0))
        self.assertAlmostEqual(p3["delta"], 0.076, places=3)
        self.assertEqual(p3["magnitude"], "negligible")
        self.assertAlmostEqual(p3["p_value"], 8.7e-4, delta=1e-4)

    def test_compute_relationship_stats_matches_spearman_and_labels(self) -> None:
        rels = visualize.compute_relationship_stats(self.df)
        self.assertEqual(len(rels), 3)
        expected = {
            "num_human_reviewers": 0.5100,
            "num_patchsets": 0.4450,
            "churn": 0.2123,
        }
        for r in rels:
            col = r["x_col"]
            self.assertEqual(r["n"], 4202)
            rho_ind, p_ind = spearmanr(self.df[col], self.df["human_inline_total"])
            self.assertAlmostEqual(r["rho"], float(rho_ind), places=12)
            self.assertAlmostEqual(r["rho"], expected[col], places=3)
            self.assertAlmostEqual(r["p_value"], float(p_ind), places=12)
        self.assertIn("visual cap at P99.5", rels[0]["xlabel"])

    def test_compute_spearman_matrix_and_collinearity(self) -> None:
        corr, pairs = visualize.compute_spearman_matrix(self.df, threshold=0.70)
        self.assertEqual(corr.shape, (12, 12))
        self.assertTrue(np.allclose(np.diag(corr.to_numpy()), 1.0))
        self.assertTrue(np.allclose(corr.to_numpy(), corr.to_numpy().T))
        self.assertEqual(len(pairs), 1)
        col_a, col_b, val = pairs[0]
        self.assertEqual({col_a, col_b}, {"Churn (LOC)", "Files Changed"})
        self.assertAlmostEqual(val, 0.764, places=3)

    def test_compute_sensitivity_summary_matches_verified_values(self) -> None:
        sens = visualize.compute_sensitivity_summary(self.df)
        self.assertEqual(
            list(sens.columns),
            ["Definition", "Total Inline", "% Patches >= 1", "% Patches >= 5", "Median (>= 1)", "Mean (all)"],
        )
        self.assertEqual(len(sens), 3)
        self.assertEqual(sens["Total Inline"].tolist(), [13743, 13906, 14774])
        self.assertEqual(sens["% Patches >= 1"].tolist(), [46.98, 47.17, 50.81])
        self.assertEqual(sens["% Patches >= 5"].tolist(), [15.02, 15.21, 16.25])
        self.assertEqual(sens["Median (>= 1)"].tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(sens["Mean (all)"].tolist(), [3.27, 3.31, 3.52])

    # --- 3. Graceful rendering edge cases ---

    def test_graceful_edge_cases_all_zero_constant_and_p_na(self) -> None:
        df_zero = _make_synthetic_df(12)
        df_zero["human_inline_total"] = 0
        df_zero["total_inline_with_ai"] = 0

        stats = visualize.compute_distribution_stats(df_zero["human_inline_total"])
        self.assertEqual(stats["nunique"], 1)
        self.assertEqual(stats["skew"], 0.0)
        self.assertEqual(stats["std"], 0.0)
        self.assertEqual(stats["high_comment_share_pct"], 0.0)
        self.assertEqual(stats["raw_ticks"], [0])

        rels = visualize.compute_relationship_stats(df_zero)
        for r in rels:
            self.assertTrue(math.isnan(r["rho"]))
            self.assertTrue(math.isnan(r["p_value"]))
            self.assertEqual(r["p_text"], "p = n/a")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p2 = visualize.plot_fig2_comment_distribution(df_zero, out)
            p4 = visualize.plot_fig4_relationship(df_zero, out)
            self.assertEqual(p2.read_bytes()[:8], PNG_SIGNATURE)
            self.assertEqual(p4.read_bytes()[:8], PNG_SIGNATURE)

    def test_graceful_edge_cases_fig1_zeros_fig2_small_max_fig3_extreme_skew_and_bool_nan(self) -> None:
        df_edge = _make_synthetic_df(12)
        for col in (
            "total_raw_messages",
            "human_review_msgs",
            "ai_agent_review_msgs",
            "pure_recheck_msgs",
            "ci_bot_msgs",
            "total_raw_inline_comments",
            "human_inline_total",
            "ai_agent_inline_total",
            "pure_trigger_inline_count",
            "ci_bot_inline_total",
        ):
            df_edge[col] = 0

        # Small max < 30 (< 99) & extreme skew >= 700 tested cleanly
        df_small = _make_synthetic_df(12)
        df_small["human_inline_total"] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15]
        small_stats = visualize.compute_distribution_stats(df_small["human_inline_total"])
        self.assertEqual(small_stats["raw_ticks"], [0, 1, 4, 9, 15])

        df_skew = _make_synthetic_df(12)
        df_skew["human_inline_total"] = [0, 0, 1, 2, 5, 950, 0, 1, 3, 4, 12, 1200]

        # Boolean NaN in Fig 5 must drop NaN rows BEFORE .astype(int)
        df_bool_nan = _make_synthetic_df(12)
        df_bool_nan["has_negative_human_vote_ever"] = df_bool_nan["has_negative_human_vote_ever"].astype(object)
        df_bool_nan.loc[0, "has_negative_human_vote_ever"] = np.nan
        df_bool_nan.loc[1, "owner_actor_category"] = np.nan
        corr, _ = visualize.compute_spearman_matrix(df_bool_nan)
        self.assertEqual(corr.shape, (12, 12))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p1 = visualize.plot_fig1_raw_vs_cleaned(df_edge, out)
            p2 = visualize.plot_fig2_comment_distribution(df_small, out)
            p3 = visualize.plot_fig3_group_comparison(df_skew, out)
            p5 = visualize.plot_fig5_spearman_corr(df_bool_nan, out)
            for p in (p1, p2, p3, p5):
                self.assertEqual(p.read_bytes()[:8], PNG_SIGNATURE)

    # --- 4. Explicit ValueError validation ---

    def test_explicit_value_errors_on_invalid_inputs(self) -> None:
        empty_df = self.df.iloc[0:0].copy()
        with self.assertRaises(ValueError):
            visualize.compute_fig1_breakdown(empty_df)
        with self.assertRaises(ValueError):
            visualize.compute_group_comparisons(empty_df)
        with self.assertRaises(ValueError):
            visualize.compute_relationship_stats(empty_df)
        with self.assertRaises(ValueError):
            visualize.compute_spearman_matrix(empty_df)
        with self.assertRaises(ValueError):
            visualize.compute_sensitivity_summary(empty_df)

        with self.assertRaises(ValueError):
            visualize.compute_distribution_stats(pd.Series([], dtype=float))
        with self.assertRaises(ValueError):
            visualize.compute_distribution_stats(pd.Series([np.nan, np.nan]))
        with self.assertRaises(ValueError):
            visualize.compute_distribution_stats(pd.Series([0, -1, 2]))
        with self.assertRaises(ValueError):
            visualize.compute_distribution_stats(pd.Series([0, 1, 2]), high_threshold=-1)

        df_missing = _make_synthetic_df(12).drop(columns=["churn"])
        with self.assertRaises(ValueError):
            visualize.compute_relationship_stats(df_missing)

        df_bad_msg = _make_synthetic_df(12)
        df_bad_msg["total_raw_messages"] = 1
        with self.assertRaises(ValueError):
            visualize.compute_fig1_breakdown(df_bad_msg)

        df_bad_sens = _make_synthetic_df(12)
        df_bad_sens["human_ai_assisted_inline"] = df_bad_sens["human_inline_total"] + 1
        with self.assertRaises(ValueError):
            visualize.compute_sensitivity_summary(df_bad_sens)

        df_bad_churn = _make_synthetic_df(12)
        df_bad_churn.loc[0, "churn"] = -5
        with self.assertRaises(ValueError):
            visualize.compute_relationship_stats(df_bad_churn)

        df_bad_ps = _make_synthetic_df(12)
        df_bad_ps.loc[0, "num_patchsets"] = 0
        with self.assertRaises(ValueError):
            visualize.compute_relationship_stats(df_bad_ps)
        with self.assertRaises(ValueError):
            visualize.compute_spearman_matrix(df_bad_ps)

        df_empty_grp = _make_synthetic_df(12)
        df_empty_grp["status"] = "MERGED"
        with self.assertRaises(ValueError):
            visualize.compute_group_comparisons(df_empty_grp)

        df_one_row = _make_synthetic_df(12).iloc[:3].copy()
        df_one_row.loc[0:1, "review_duration_hours"] = np.nan
        with self.assertRaises(ValueError):
            visualize.compute_spearman_matrix(df_one_row)

        # Non-DataFrame input rejected by _require_valid_df
        with self.assertRaises(ValueError):
            visualize.compute_fig1_breakdown({"total_raw_messages": [1]})  # type: ignore[arg-type]

        # Non-numeric string values rejected by numeric validators
        df_non_numeric = _make_synthetic_df(12)
        df_non_numeric["churn"] = df_non_numeric["churn"].astype(object)
        df_non_numeric.loc[0, "churn"] = "not-a-number"
        with self.assertRaises(ValueError):
            visualize.compute_relationship_stats(df_non_numeric)

        # All-NaN feature column yields empty pair subset -> ValueError
        df_all_nan_x = _make_synthetic_df(12)
        df_all_nan_x["churn"] = np.nan
        with self.assertRaises(ValueError):
            visualize.compute_relationship_stats(df_all_nan_x)

        # All-NaN sensitivity series -> ValueError
        df_all_nan_sens = _make_synthetic_df(12)
        df_all_nan_sens["human_inline_total"] = np.nan
        with self.assertRaises(ValueError):
            visualize.compute_sensitivity_summary(df_all_nan_sens)

    def test_helper_edge_branches_formatting_thresholds_and_cli_args(self) -> None:
        # _format_p_value boundaries: None, NaN, < 1e-300, and standard scientific notation
        self.assertEqual(visualize._format_p_value(None), "p = n/a")  # type: ignore[arg-type]
        self.assertEqual(visualize._format_p_value(float("nan")), "p = n/a")
        self.assertEqual(visualize._format_p_value(0.0), "p < 1e-300")
        self.assertEqual(visualize._format_p_value(1e-305), "p < 1e-300")
        self.assertEqual(visualize._format_p_value(0.00087), "p = 8.7e-04")

        # compute_distribution_stats accepts non-Series iterables and high_threshold=0
        stats_list_input = visualize.compute_distribution_stats([0, 1, 2, 5], high_threshold=0)
        self.assertEqual(stats_list_input["n"], 4)
        self.assertEqual(stats_list_input["high_count"], 4)
        self.assertEqual(stats_list_input["high_pct"], 100.0)
        self.assertEqual(stats_list_input["high_comment_share_pct"], 100.0)

        # compute_sensitivity_summary handles all-zero dataset cleanly (Median (>= 1) == 0.0)
        df_zero = _make_synthetic_df(12)
        df_zero["human_inline_total"] = 0
        df_zero["human_ai_assisted_inline"] = 0
        df_zero["total_inline_with_ai"] = 0
        sens_zero = visualize.compute_sensitivity_summary(df_zero)
        self.assertEqual(sens_zero["Total Inline"].tolist(), [0, 0, 0])
        self.assertEqual(sens_zero["% Patches >= 1"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(sens_zero["% Patches >= 5"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(sens_zero["Median (>= 1)"].tolist(), [0.0, 0.0, 0.0])

        # compute_spearman_matrix respects custom collinearity thresholds
        _, pairs_strict = visualize.compute_spearman_matrix(self.df, threshold=0.80)
        self.assertEqual(pairs_strict, [])
        _, pairs_relaxed = visualize.compute_spearman_matrix(self.df, threshold=0.50)
        pair_sets = [{a, b} for a, b, _ in pairs_relaxed]
        self.assertIn({"Churn (LOC)", "Files Changed"}, pair_sets)
        self.assertIn({"Human Comments", "Neg Vote Ever"}, pair_sets)
        self.assertIn({"Human Comments", "Human Reviewers"}, pair_sets)

        # parse_args defaults and custom overrides
        default_args = visualize.parse_args([])
        self.assertEqual(default_args.data, visualize.DEFAULT_DATA_PATH)
        self.assertEqual(default_args.out_dir, visualize.DEFAULT_FIGURES_DIR)
        custom_args = visualize.parse_args(["--data", "custom.csv", "--out-dir", "out_figs"])
        self.assertEqual(custom_args.data, Path("custom.csv"))
        self.assertEqual(custom_args.out_dir, Path("out_figs"))

    def test_fig3_palette_mapping_is_row_order_invariant(self) -> None:
        """Regression test: Figure 3 violin colors must follow `order`, not first-seen row order."""
        df_orig = self.df.copy()
        # Sort so MERGED appears before ABANDONED (opposite of original rows 0..2)
        df_reordered = self.df.sort_values(by=["status", "change_number"], ascending=[False, True]).reset_index(drop=True)
        self.assertEqual(df_orig.iloc[0]["status"], "ABANDONED")
        self.assertEqual(df_reordered.iloc[0]["status"], "MERGED")

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            p1 = visualize.plot_fig3_group_comparison(df_orig, Path(tmp1))
            p2 = visualize.plot_fig3_group_comparison(df_reordered, Path(tmp2))
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

    def test_fig1_inline_overflow_and_spearman_negative_duration_raise(self) -> None:
        df_bad_inl = _make_synthetic_df(6)
        df_bad_inl["total_raw_inline_comments"] = 1
        df_bad_inl["human_inline_total"] = 5
        with self.assertRaises(ValueError):
            visualize.compute_fig1_breakdown(df_bad_inl)

        df_neg_dur = _make_synthetic_df(6)
        df_neg_dur.loc[0, "review_duration_hours"] = -1.0
        with self.assertRaises(ValueError):
            visualize.compute_spearman_matrix(df_neg_dur)

    # --- 5. Determinism across full runs ---

    def test_main_png_bytes_are_deterministic_across_runs(self) -> None:
        expected_files = [
            "fig1_raw_vs_cleaned.png",
            "fig2_comment_distribution.png",
            "fig3_group_comparison.png",
            "fig4_relationship.png",
            "fig5_spearman_corr.png",
        ]
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            dir1 = Path(tmp1)
            dir2 = Path(tmp2)
            self.assertEqual(visualize.main(["--data", str(PATCHES_CSV), "--out-dir", str(dir1)]), 0)
            self.assertEqual(visualize.main(["--data", str(PATCHES_CSV), "--out-dir", str(dir2)]), 0)
            for name in expected_files:
                b1 = (dir1 / name).read_bytes()
                b2 = (dir2 / name).read_bytes()
                self.assertEqual(b1[:8], PNG_SIGNATURE)
                self.assertEqual(b1, b2, f"Non-deterministic PNG bytes detected in {name}")


if __name__ == "__main__":
    unittest.main()
