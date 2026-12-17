"""Adversarial boundary and notebook-sync regression probes (Gate 2 Challenger)."""

from __future__ import annotations

import base64
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src import visualize

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_CSV = REPO_ROOT / "data" / "patches_clean.csv"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "eda_distribution.ipynb"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _make_probe_df(n: int = 12) -> pd.DataFrame:
    half = n // 2
    return pd.DataFrame(
        {
            "total_raw_messages": [5] * n,
            "human_review_msgs": [2] * n,
            "ai_agent_review_msgs": [0] * n,
            "pure_recheck_msgs": [1] * n,
            "ci_bot_msgs": [1] * n,
            "total_raw_inline_comments": [3] * n,
            "human_inline_total": [i % 7 for i in range(n)],
            "human_ai_assisted_inline": [0] * n,
            "ai_agent_inline_total": [0] * n,
            "pure_trigger_inline_count": [0] * n,
            "ci_bot_inline_total": [0] * n,
            "total_inline_with_ai": [i % 7 for i in range(n)],
            "has_negative_human_vote_ever": [i < half for i in range(n)],
            "owner_is_human_total": [i < half for i in range(n)],
            "owner_actor_category": ["human" if i < half else "ai_agent" for i in range(n)],
            "is_backport": [i >= half for i in range(n)],
            "status": ["MERGED" if i < half else "ABANDONED" for i in range(n)],
            "num_human_reviewers": [i % 4 for i in range(n)],
            "num_patchsets": [(i % 5) + 1 for i in range(n)],
            "churn": [i * 10 for i in range(n)],
            "review_duration_hours": [float(i + 1) for i in range(n)],
            "files_changed": [(i % 6) + 1 for i in range(n)],
            "total_recheck_count": [i % 3 for i in range(n)],
            "subject_len": [20 + i for i in range(n)],
            "has_build_or_ci_file": [i % 2 == 0 for i in range(n)],
        }
    )


class TestChallengerBoundaryAndNotebookProbes(unittest.TestCase):
    """Permanent regression probes for boundary distributions and notebook sync."""

    def test_single_row_n1_boundary(self) -> None:
        df_one = _make_probe_df(1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = visualize.compute_distribution_stats(df_one["human_inline_total"])
            self.assertEqual(stats["n"], 1)
            self.assertEqual(stats["std"], 0.0)
            self.assertEqual(stats["skew"], 0.0)

            rels = visualize.compute_relationship_stats(df_one)
            for rel in rels:
                self.assertTrue(math.isnan(rel["rho"]))
                self.assertTrue(math.isnan(rel["p_value"]))
                self.assertEqual(rel["p_text"], "p = n/a")

            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                for fn in (
                    visualize.plot_fig1_raw_vs_cleaned,
                    visualize.plot_fig2_comment_distribution,
                    visualize.plot_fig4_relationship,
                ):
                    p = fn(df_one, out)
                    self.assertEqual(p.read_bytes()[:8], PNG_SIGNATURE)

            with self.assertRaises(ValueError):
                visualize.compute_group_comparisons(df_one)
            with self.assertRaises(ValueError):
                visualize.compute_spearman_matrix(df_one)

            non_dep = [w for w in caught if not issubclass(w.category, DeprecationWarning)]
            self.assertEqual(non_dep, [])

    def test_n2_constant_and_non_constant_boundaries(self) -> None:
        df_const = _make_probe_df(2)
        for col in (
            "human_inline_total",
            "total_inline_with_ai",
            "num_human_reviewers",
            "num_patchsets",
            "churn",
            "review_duration_hours",
            "files_changed",
            "total_recheck_count",
            "subject_len",
            "has_build_or_ci_file",
        ):
            df_const[col] = df_const[col].iloc[0]

        df_nonconst = _make_probe_df(2)
        df_nonconst["human_inline_total"] = [0, 10]
        df_nonconst["total_inline_with_ai"] = [0, 10]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for label, df_case in (("const", df_const), ("nonconst", df_nonconst)):
                with self.subTest(case=label):
                    st = visualize.compute_distribution_stats(df_case["human_inline_total"])
                    self.assertEqual(st["n"], 2)
                    self.assertEqual(st["skew"], 0.0)
                    corr, _ = visualize.compute_spearman_matrix(df_case)
                    self.assertEqual(corr.shape, (12, 12))
                    for fn in (
                        visualize.plot_fig2_comment_distribution,
                        visualize.plot_fig3_group_comparison,
                        visualize.plot_fig4_relationship,
                        visualize.plot_fig5_spearman_corr,
                    ):
                        p = fn(df_case, out)
                        self.assertEqual(p.read_bytes()[:8], PNG_SIGNATURE)

    def test_extreme_skew_max_5000_and_nullable_boolean_pd_na(self) -> None:
        df_ext = _make_probe_df(12)
        df_ext["human_inline_total"] = [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 2, 5000]
        df_ext["total_inline_with_ai"] = df_ext["human_inline_total"]
        st = visualize.compute_distribution_stats(df_ext["human_inline_total"])
        self.assertEqual(st["max"], 5000)
        self.assertEqual(st["raw_ticks"], [0, 1, 4, 9, 29, 99, 5000])

        df_na = _make_probe_df(12)
        df_na["has_negative_human_vote_ever"] = df_na["has_negative_human_vote_ever"].astype("boolean")
        df_na.loc[0, "has_negative_human_vote_ever"] = pd.NA
        df_na["has_build_or_ci_file"] = df_na["has_build_or_ci_file"].astype("boolean")
        df_na.loc[1, "has_build_or_ci_file"] = pd.NA
        corr, _ = visualize.compute_spearman_matrix(df_na)
        self.assertEqual(corr.shape, (12, 12))

    def test_cliffs_delta_all_tied_and_non_overlapping(self) -> None:
        d_hi, m_hi, p_hi = visualize.cliffs_delta([10, 11, 12], [1, 2, 3])
        self.assertEqual(d_hi, 1.0)
        self.assertEqual(m_hi, "large")
        self.assertTrue(0.0 <= p_hi <= 1.0)

        d_lo, m_lo, p_lo = visualize.cliffs_delta([1, 2, 3], [10, 11, 12])
        self.assertEqual(d_lo, -1.0)
        self.assertEqual(m_lo, "large")
        self.assertTrue(0.0 <= p_lo <= 1.0)

        d_tie, m_tie, p_tie = visualize.cliffs_delta([0, 0, 0], [0, 0, 0])
        self.assertEqual(d_tie, 0.0)
        self.assertEqual(m_tie, "negligible")
        # SciPy >= 1.15 returns NaN ("p = n/a") for all-tied Mann-Whitney U;
        # earlier SciPy versions (<= 1.14) return 1.0 ("p = 1.0e+00").
        self.assertIn(visualize._format_p_value(p_tie), {"p = n/a", "p = 1.0e+00"})

    def test_notebook_executed_outputs_and_embedded_pngs_match_visualize(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual([c.get("execution_count") for c in code_cells], list(range(1, 9)))
        for idx, cell in enumerate(nb["cells"]):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Error in cell {idx}")

        # Verify all 5 embedded figure PNGs are valid non-trivial PNGs
        for cell_idx in (6, 8, 10, 12, 14):
            pngs = [
                o["data"]["image/png"]
                for o in nb["cells"][cell_idx].get("outputs", [])
                if "image/png" in o.get("data", {})
            ]
            self.assertEqual(len(pngs), 1, f"Expected 1 PNG in cell {cell_idx}")
            raw = base64.b64decode(pngs[0])
            self.assertEqual(raw[:8], PNG_SIGNATURE)
            self.assertGreater(len(raw), 10_000)

        # Reconcile Cell 8, 10, 12, 14, 16 printed outputs against src.visualize
        df = pd.read_csv(PATCHES_CSV)
        dstats = visualize.compute_distribution_stats(df["human_inline_total"], high_threshold=5)
        c8_out = "".join(
            "".join(o.get("text", []))
            for o in nb["cells"][8]["outputs"]
            if o.get("output_type") == "stream"
        )
        self.assertIn(
            f"N={dstats['n']:,} | Zero={dstats['zero_count']:,} ({dstats['zero_pct']:.1f}%)",
            c8_out,
        )
        self.assertIn(
            f"Std={dstats['std']:.2f}, Skew={dstats['skew']:.2f}",
            c8_out,
        )
        self.assertIn(
            f"P90={dstats['p90']:.1f}, P95={dstats['p95']:.1f}, Max={int(round(dstats['max']))}",
            c8_out,
        )

        c10_out = "".join(
            "".join(o.get("text", []))
            for o in nb["cells"][10]["outputs"]
            if o.get("output_type") == "stream"
        )
        for g in visualize.compute_group_comparisons(df):
            self.assertIn(
                f"{g['title']}: {g['group_a']} (n={g['n_a']:,}",
                c10_out,
            )
            self.assertIn(f"Cliff's d = {g['delta']:+.3f} ({g['magnitude']})", c10_out)

        c12_out = "".join(
            "".join(o.get("text", []))
            for o in nb["cells"][12]["outputs"]
            if o.get("output_type") == "stream"
        )
        for r in visualize.compute_relationship_stats(df):
            self.assertIn(f"Spearman rho = {r['rho']:+.4f}", c12_out)

        c14_out = "".join(
            "".join(o.get("text", []))
            for o in nb["cells"][14]["outputs"]
            if o.get("output_type") == "stream"
        )
        _, pairs = visualize.compute_spearman_matrix(df, threshold=0.70)
        for col_a, col_b, val in pairs:
            self.assertIn(f"{col_a} <-> {col_b}: rho = {val:+.3f}", c14_out)

        c16_out = "".join(nb["cells"][16]["outputs"][0]["data"]["text/plain"])
        sens = visualize.compute_sensitivity_summary(df)
        for v in sens["Total Inline"].tolist():
            self.assertIn(str(v), c16_out)


if __name__ == "__main__":
    unittest.main()
