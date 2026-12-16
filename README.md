# OpenDev Code Review Comment Study (November 2026)

Replication package for an empirical study of all **4,202 closed code review changes** on [OpenDev Gerrit](https://review.opendev.org) in **November 2026 UTC** (`3,554` merged, `648` abandoned across `435` repositories).

- **Main Report:** [report/REPORT.pdf](report/REPORT.pdf) ([Markdown](report/REPORT.md))
- **Case Study Appendix (C1–C6 & live screenshots):** [report/case_study_appendix.pdf](report/case_study_appendix.pdf) ([Markdown](report/case_study_appendix.md))

---

## Quick Start (One-Command Reproduction)

Requires **Python 3.12+** (tested on Python 3.12.7).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Reproduce the full pipeline from the archived raw dataset
python run_all.py
```

`python run_all.py` runs five deterministic stages from `data/opendev_nov2026_raw.json.gz`:
1. `src/clean_data.py` -> generates `data/account_registry_nov2026.csv`, `data/opendev_nov2026_clean.json.gz`, and `data/patches_clean.csv`
2. `src/analyze.py` -> runs H1–H4 non-parametric tests and Holm-Bonferroni (`m = 20`) summary
3. `src/case_studies.py` -> extracts C1–C6 metrics, vote timelines, and verbatim quotes
4. `src/visualize.py` -> generates `figures/fig1_raw_vs_cleaned.png` through `figures/fig5_spearman_corr.png` (300 DPI)
5. `pytest -v` -> verifies all `46` tests (`61` subtests)

### Runner Options

```bash
# Skip pytest stage (clean -> analyze -> case_studies -> visualize only)
python run_all.py --skip-tests

# Re-query live https://review.opendev.org before cleaning
# Note: live Gerrit state mutates after Dec 14, 2026; exact reproduction of the
# frozen study snapshot and conservation tests requires running `python run_all.py`
# from the archived data/opendev_nov2026_raw.json.gz.
python run_all.py --collect
```

---

## Individual Scripts

All scripts anchor default paths to the repository root and can be run from any working directory.

| Step | Command | Purpose & Key Flags |
| :--- | :--- | :--- |
| 1 *(optional)* | `python src/collect_opendev.py` | Fetches closed Nov 2026 changes + `/comments` from OpenDev Gerrit (`--workers`, `--fresh`, `--output`). |
| 2 | `python src/clean_data.py` | Applies deterministic rules (`src/account_rules.py`) and exports clean JSON + CSVs (`--patches-only`, `--no-export`). |
| 3 | `python src/analyze.py` | Runs H1–H4 Mann-Whitney U, Cliff's delta, Spearman rho, and Holm-Bonferroni (`--hypothesis {all,h1,h2,h3,h4,master}`). |
| 4 | `python src/case_studies.py` | Extracts C1–C6 metrics and verbatim quotes (`--case 1008081 1002555`, `--json`, `--csv`, `--json-out`). |
| 5 | `python src/visualize.py` | Generates Figures 1–5 at 300 DPI (`--data`, `--out-dir`). |
| 6 | `pytest -v` | Runs all 7 verification suites (`46` tests, `61` subtests). |
| *(optional)* | `python src/exploratory/inspect_raw.py` | Raw message/comment tag & recheck diagnostics (paired with `inspect_suspects.py`). |

---

## Repository Structure

```text
opendev-review-study/
├── README.md                            # Setup, reproduction, and repository layout
├── requirements.txt                     # Python dependencies
├── run_all.py                           # One-command pipeline & test runner
├── data/
│   ├── opendev_nov2026_raw.json.gz      # Archived raw Nov 2026 changes + /comments (4,202 changes)
│   ├── opendev_nov2026_clean.json.gz    # Cleaned dataset with actor & noise classifications
│   ├── account_registry_nov2026.csv     # Per-account classification audit table (795 accounts)
│   └── patches_clean.csv                # Per-change analysis dataset (4,202 x 62)
├── src/
│   ├── collect_opendev.py               # OpenDev Gerrit REST collector (retries + JSONL checkpoints)
│   ├── account_rules.py                 # Deterministic actor & noise classification rules
│   ├── clean_data.py                    # Cleaning pipeline and CSV/JSON exporter
│   ├── stats_utils.py                   # Shared Cliff's delta, MWU, and Holm-Bonferroni helpers
│   ├── analyze.py                       # H1–H4 statistical tests and master summary table
│   ├── case_studies.py                  # Reproducible extractor for C1–C6 metrics and quotes
│   ├── visualize.py                     # 300-DPI generator for Figures 1–5
│   └── exploratory/
│       ├── inspect_raw.py               # Raw corpus tag and trigger inspection
│       └── inspect_suspects.py          # Bot and AI-agent candidate account inspection
├── figures/
│   ├── fig1_raw_vs_cleaned.png          # Raw messages vs. cleaned inline comments
│   ├── fig2_comment_distribution.png    # Linear and log10(x + 1) comment distributions
│   ├── fig3_group_comparison.png        # Group comparisons (votes, author, branch, outcome)
│   ├── fig4_relationship.png            # Reviewers, patch sets, and churn vs. comments
│   ├── fig5_spearman_corr.png           # 12x12 Spearman rank correlation heatmap
│   └── cases/                           # 9 live Gerrit screenshots for C1–C6
├── report/
│   ├── REPORT.md                        # Main empirical study report (Markdown)
│   ├── REPORT.pdf                       # Main empirical study report (PDF)
│   ├── case_study_appendix.md           # Supplementary C1–C6 dossiers with screenshots
│   └── case_study_appendix.pdf          # Rendered PDF of case study appendix
├── notebooks/
│   └── eda_distribution.ipynb           # Interactive EDA notebook synced with src/visualize.py
├── tests/
│   ├── test_account_rules.py            # Actor and trigger rule unit tests
│   ├── test_case_studies.py             # C1–C6 metric and verbatim quote assertions
│   ├── test_challenger_probes.py        # Statistical and edge-case probes
│   ├── test_data_validation.py          # Raw-to-clean conservation and schema integrity tests
│   ├── test_notebook_consistency.py     # Notebook-to-script consistency tests
│   ├── test_stats_and_analyze.py        # Cliff's delta, Holm-Bonferroni, and H1–H4 tests
│   └── test_visualize_and_stats.py      # Chart generation and metric parity tests
└── ai_trajectories/                     # Exported AI assistant prompts and trajectories
```
