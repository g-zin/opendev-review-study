# OpenDev Code Review Comment Study (November 2026)

Data and code for an empirical study of all 4,202 closed code review changes on [OpenDev Gerrit](https://review.opendev.org) in November 2026 UTC (3,554 merged and 648 abandoned across 435 repositories).

- **Report:** [report/REPORT.pdf](report/REPORT.pdf) ([Markdown](report/REPORT.md))
- **Case Study Appendix (C1-C6 & screenshots):** [report/case_study_appendix.pdf](report/case_study_appendix.pdf) ([Markdown](report/case_study_appendix.md))

## Reproducing the Results

Requires Python 3.12+ (tested on Python 3.12.7).

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python run_all.py
```

Running `python run_all.py` reproduces the full pipeline from the archived raw snapshot (`data/opendev_nov2026_raw.json.gz`):

1. `src/clean_data.py`: classifies accounts/messages and writes `data/account_registry_nov2026.csv`, `data/opendev_nov2026_clean.json.gz`, and `data/patches_clean.csv`
2. `src/analyze.py`: runs the H1-H4 non-parametric tests and Holm-Bonferroni (`m = 20`) summary
3. `src/case_studies.py`: extracts C1-C6 metrics, vote timelines, and verbatim quotes
4. `src/visualize.py`: builds `figures/fig1_raw_vs_cleaned.png` through `figures/fig5_spearman_corr.png`
5. `pytest -v`: runs all 48 tests (61 subtests)

Useful flags for `run_all.py`:

```bash
# Run cleaning, analysis, case extraction, and figures without pytest
python run_all.py --skip-tests

# Re-fetch live data from review.opendev.org before cleaning
# Note: live Gerrit records change after Dec 14, 2026, so exact reproduction
# of the archived snapshot and conservation tests uses `python run_all.py`.
python run_all.py --collect
```

## Scripts

Scripts resolve default paths relative to the repository root and can be run from any directory.

| Command | Description |
| :--- | :--- |
| `python src/collect_opendev.py` | Optional: fetches closed Nov 2026 changes and `/comments` from Gerrit (`--workers`, `--fresh`, `--output`). |
| `python src/clean_data.py` | Applies classification rules (`src/account_rules.py`) and exports clean JSON/CSVs (`--patches-only`, `--no-export`). |
| `python src/analyze.py` | Runs H1-H4 Mann-Whitney U, Cliff's delta, Spearman rho, and Holm-Bonferroni tests (`--hypothesis {all,h1,h2,h3,h4,master,sensitivity}`). |
| `python src/case_studies.py` | Prints C1-C6 metrics, timelines, and verified quotes (`--case 1008081 1002555`, `--json`, `--csv`, `--json-out`). |
| `python src/visualize.py` | Generates Figures 1-5 at 300 DPI (`--data`, `--out-dir`). |
| `pytest -v` | Runs all 7 test suites (48 tests, 61 subtests). |
| `python src/exploratory/inspect_raw.py` | Optional diagnostics for raw tags and recheck strings (alongside `inspect_suspects.py`). |

## Repository Layout

```text
opendev-review-study/
├── README.md
├── requirements.txt
├── run_all.py
├── data/
│   ├── opendev_nov2026_raw.json.gz      # Raw Nov 2026 changes + /comments (4,202 changes)
│   ├── opendev_nov2026_clean.json.gz    # Cleaned dataset with actor and noise labels
│   ├── account_registry_nov2026.csv     # Classification table for all 795 accounts
│   └── patches_clean.csv                # Per-change analysis table (4,202 x 62)
├── src/
│   ├── collect_opendev.py               # Gerrit REST collector with retries and checkpoints
│   ├── account_rules.py                 # Actor and trigger classification rules
│   ├── clean_data.py                    # Cleaning pipeline and CSV/JSON export
│   ├── stats_utils.py                   # Cliff's delta, MWU, and Holm-Bonferroni helpers
│   ├── analyze.py                       # H1-H4 tests and master summary table
│   ├── case_studies.py                  # C1-C6 metric and quote extractor
│   ├── visualize.py                     # Generator for Figures 1-5
│   └── exploratory/
│       ├── inspect_raw.py               # Raw tag and trigger diagnostics
│       └── inspect_suspects.py          # Bot and AI-agent candidate inspection
├── figures/
│   ├── fig1_raw_vs_cleaned.png
│   ├── fig2_comment_distribution.png
│   ├── fig3_group_comparison.png
│   ├── fig4_relationship.png
│   ├── fig5_spearman_corr.png
│   └── cases/                           # Live Gerrit screenshots for C1-C6
├── report/
│   ├── REPORT.md
│   ├── REPORT.pdf
│   ├── case_study_appendix.md
│   └── case_study_appendix.pdf
├── notebooks/
│   └── eda_distribution.ipynb           # Exploratory distribution notebook
├── tests/
│   ├── test_account_rules.py
│   ├── test_case_studies.py
│   ├── test_challenger_probes.py
│   ├── test_data_validation.py
│   ├── test_notebook_consistency.py
│   ├── test_stats_and_analyze.py
│   └── test_visualize_and_stats.py
└── ai_trajectories/
    ├── prompts_index.md                 # Chronological prompt index across 4 sessions
    ├── 01_create_templates.jsonl.gz     # Task scoping and template design trajectory
    ├── 02_github_vs_opendev_main_dev.jsonl.gz  # Main pipeline, analysis, and report trajectory
    ├── 03_auditing_agents.jsonl.gz      # Codebase and multi-agent audit trajectory
    └── 04_reproducibility_auditor.jsonl.gz     # Reproducibility and traceability audit trajectory
```
