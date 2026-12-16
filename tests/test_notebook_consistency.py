"""End-to-end execution and notebook consistency tests for src/visualize.py and notebooks/eda_distribution.ipynb."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src import visualize

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_CSV = REPO_ROOT / "data" / "patches_clean.csv"
FIGURES_DIR = REPO_ROOT / "figures"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "eda_distribution.ipynb"
VISUALIZE_SCRIPT = REPO_ROOT / "src" / "visualize.py"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_FIGURES = [
    "fig1_raw_vs_cleaned.png",
    "fig2_comment_distribution.png",
    "fig3_group_comparison.png",
    "fig4_relationship.png",
    "fig5_spearman_corr.png",
]


def _cell_text(cell: dict) -> str:
    src = cell.get("source") or []
    return "".join(src) if isinstance(src, list) else str(src)


def _cell_stream_stdout(cell: dict) -> str:
    chunks: list[str] = []
    for out in cell.get("outputs") or []:
        if out.get("output_type") == "stream" and out.get("name") == "stdout":
            txt = out.get("text") or []
            chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
    return "".join(chunks)


def _cell_mime_text(cell: dict, mime: str = "text/plain") -> str:
    chunks: list[str] = []
    for out in cell.get("outputs") or []:
        if out.get("output_type") in ("execute_result", "display_data"):
            data = out.get("data") or {}
            if mime in data:
                val = data[mime]
                chunks.append("".join(val) if isinstance(val, list) else str(val))
    return "\n".join(chunks)


class TestNotebookAndEndToEndConsistency(unittest.TestCase):
    """Verify CLI execution, figure artifacts, and notebook-to-visualize consistency."""

    df: pd.DataFrame
    nb: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = pd.read_csv(PATCHES_CSV)
        cls.nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    def test_visualize_cli_subprocess_succeeds_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "figs"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(VISUALIZE_SCRIPT),
                    "--data",
                    str(PATCHES_CSV),
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Loaded 4,202 patches", proc.stdout)
            self.assertIn("Std=12.84, Skew=15.94", proc.stdout)
            self.assertIn(">=5=67.6%", proc.stdout)
            self.assertIn("Churn (LOC) <-> Files Changed: rho = +0.764", proc.stdout)
            for name in EXPECTED_FIGURES:
                fig_path = out_dir / name
                self.assertTrue(fig_path.exists(), f"Missing {name}")
                self.assertGreater(fig_path.stat().st_size, 10_000)
                self.assertEqual(fig_path.read_bytes()[:8], PNG_SIGNATURE)

    def test_committed_figures_exist_and_are_valid_pngs(self) -> None:
        for name in EXPECTED_FIGURES:
            fig_path = FIGURES_DIR / name
            self.assertTrue(fig_path.exists(), f"Missing committed figure {fig_path}")
            raw = fig_path.read_bytes()
            self.assertGreater(len(raw), 10_000)
            self.assertEqual(raw[:8], PNG_SIGNATURE)

    def test_notebook_execution_counts_zero_errors_and_five_embedded_pngs(self) -> None:
        cells = self.nb.get("cells") or []
        self.assertEqual(len(cells), 17)
        md_indices = [i for i, c in enumerate(cells) if c.get("cell_type") == "markdown"]
        code_indices = [i for i, c in enumerate(cells) if c.get("cell_type") == "code"]
        self.assertEqual(md_indices, [0, 1, 3, 5, 7, 9, 11, 13, 15])
        self.assertEqual(code_indices, [2, 4, 6, 8, 10, 12, 14, 16])

        # Sequential execution_counts 1..8 and zero errors
        exec_counts = [cells[i].get("execution_count") for i in code_indices]
        self.assertEqual(exec_counts, list(range(1, 9)))

        for idx in code_indices:
            for out in cells[idx].get("outputs") or []:
                self.assertNotEqual(
                    out.get("output_type"),
                    "error",
                    f"Error output found in cell {idx}: {out}",
                )

        # Cell 2 imports shared computation helpers from src.visualize
        setup_src = _cell_text(cells[2])
        for helper in (
            "compute_fig1_breakdown",
            "compute_distribution_stats",
            "compute_group_comparisons",
            "compute_relationship_stats",
            "compute_spearman_matrix",
            "compute_sensitivity_summary",
        ):
            self.assertIn(helper, setup_src)

        # Exactly 5 embedded PNG figure outputs across figure cells [6, 8, 10, 12, 14]
        png_cells: list[int] = []
        for idx in code_indices:
            for out in cells[idx].get("outputs") or []:
                data = out.get("data") or {}
                if "image/png" in data:
                    png_bytes = base64.b64decode(data["image/png"])
                    self.assertEqual(png_bytes[:8], PNG_SIGNATURE, f"Invalid PNG in cell {idx}")
                    self.assertGreater(len(png_bytes), 10_000)
                    png_cells.append(idx)
        self.assertEqual(png_cells, [6, 8, 10, 12, 14])

    def test_notebook_printed_outputs_match_src_visualize_recomputations(self) -> None:
        cells = self.nb["cells"]

        # Cell 2 setup stdout
        c2_out = _cell_stream_stdout(cells[2])
        self.assertIn("patches  : 4,202 rows x 62 cols", c2_out)
        self.assertIn("registry : 795 rows x 30 cols", c2_out)

        # Cell 4 author category summary table
        c4_plain = _cell_mime_text(cells[4], "text/plain")
        for token in ("human", "human_ai_assisted", "ai_agent", "3479.00", "12.00", "289.00"):
            self.assertIn(token, c4_plain)

        # Cell 8 Fig 2 stdout vs compute_distribution_stats
        dist = visualize.compute_distribution_stats(self.df["human_inline_total"], high_threshold=5)
        expected_c8 = (
            f"N={dist['n']:,} | Zero={dist['zero_count']:,} ({dist['zero_pct']:.1f}%) | "
            f"Q1={dist['q1']:.0f}, Med={dist['median']:.0f}, Mean={dist['mean']:.2f}, "
            f"Std={dist['std']:.2f}, Skew={dist['skew']:.2f}, "
            f"Q3={dist['q3']:.0f}, IQR={dist['iqr']:.0f}, "
            f"P90={dist['p90']:.1f}, P95={dist['p95']:.1f}, Max={int(round(dist['max']))} | "
            f">=5: {dist['high_count']:,} ({dist['high_pct']:.1f}%) -> "
            f"{dist['high_comment_share_pct']:.1f}% of all comments"
        )
        self.assertIn(expected_c8, _cell_stream_stdout(cells[8]))

        # Cell 10 Fig 3 stdout vs compute_group_comparisons
        c10_out = _cell_stream_stdout(cells[10])
        for stat in visualize.compute_group_comparisons(self.df):
            expected_line = (
                f"{stat['title']}: {stat['group_a']} (n={stat['n_a']:,}, med={stat['median_a']:.1f}, "
                f"mean={stat['mean_a']:.2f}, >=5={stat['pct_high_a']:.1f}%) "
                f"vs {stat['group_b']} (n={stat['n_b']:,}, med={stat['median_b']:.1f}, "
                f"mean={stat['mean_b']:.2f}, >=5={stat['pct_high_b']:.1f}%) | "
                f"MWU {stat['p_text']} | Cliff's d = {stat['delta']:+.3f} ({stat['magnitude']})"
            )
            self.assertIn(expected_line, c10_out)

        # Cell 12 Fig 4 stdout vs compute_relationship_stats
        c12_out = _cell_stream_stdout(cells[12])
        for stat in visualize.compute_relationship_stats(self.df):
            expected_line = (
                f"{stat['title']:30s} | N={stat['n']:,} | "
                f"Spearman rho = {stat['rho']:+.4f} (chart: {stat['rho']:+.2f}, {stat['p_text']})"
            )
            self.assertIn(expected_line, c12_out)

        # Cell 14 Fig 5 stdout vs compute_spearman_matrix
        c14_out = _cell_stream_stdout(cells[14])
        _, pairs = visualize.compute_spearman_matrix(self.df, threshold=0.70)
        self.assertEqual(len(pairs), 1)
        col_a, col_b, val = pairs[0]
        self.assertIn(f"{col_a} <-> {col_b}: rho = {val:+.3f}", c14_out)

        # Cell 16 sensitivity table vs compute_sensitivity_summary
        c16_plain = _cell_mime_text(cells[16], "text/plain")
        sens = visualize.compute_sensitivity_summary(self.df)
        for _, row in sens.iterrows():
            for col in ("Total Inline", "% Patches >= 1", "% Patches >= 5", "Median (>= 1)", "Mean (all)"):
                self.assertIn(str(row[col]), c16_plain)

    def test_markdown_cells_scope_audit_fixes_and_formatting_sanity(self) -> None:
        cells = self.nb["cells"]
        md_cells = [cells[i] for i in (0, 1, 3, 5, 7, 9, 11, 13, 15)]
        all_md = "\n\n".join(_cell_text(c) for c in md_cells)

        # Scope & key numbers
        c0 = _cell_text(cells[0])
        self.assertIn("November 2026", c0)
        self.assertIn("4,202", c0)
        self.assertIn("3,554", c0)
        self.assertIn("648", c0)
        self.assertIn("ci-sean-mooney", c0)
        self.assertIn("43", c0)
        self.assertIn("raghavendrat", c0)
        self.assertIn("xtrusia", c0)

        # Audit fixes across cells
        c3 = _cell_text(cells[3])
        self.assertIn("359", c3)
        self.assertIn("210", c3)
        self.assertIn("569", c3)
        self.assertIn("422", c3)

        c5 = _cell_text(cells[5])
        self.assertIn("2,040", c5)
        self.assertIn("2,041", c5)

        c9 = _cell_text(cells[9])
        self.assertIn("422", c9)
        self.assertIn("359", c9)
        self.assertIn("210", c9)

        c11 = _cell_text(cells[11])
        self.assertIn("99.5th percentile", c11)
        self.assertIn("10", c11)
        self.assertIn("8–13", c11)

        # Disallowed stale / insider jargon phrases
        for forbidden in (
            "78 accounts + 43 dual-use",
            "DC-2",
            "MF-1",
            "Step 3",
            "Maipradit",
            "Thongtanunam",
            "Romano",
            "REBELs Lab",
        ):
            self.assertNotIn(forbidden, all_md, f"Stale/jargon phrase '{forbidden}' found in markdown")

        # Formatting sanity: balanced backticks & valid headings in every markdown cell
        for idx, c in zip((0, 1, 3, 5, 7, 9, 11, 13, 15), md_cells):
            txt = _cell_text(c)
            self.assertEqual(txt.count("`") % 2, 0, f"Unbalanced backticks in markdown cell {idx}")
            first_line = txt.splitlines()[0]
            self.assertRegex(first_line, r"^#{1,3}\s+\S+", f"Invalid heading in markdown cell {idx}")
            # Ensure no bare broken markdown links
            self.assertNotIn("]( )", txt)


if __name__ == "__main__":
    unittest.main()
