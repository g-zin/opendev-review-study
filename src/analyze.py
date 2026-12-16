"""Hypothesis testing and non-parametric statistical analysis for OpenDev Nov 2026 study.

Built incrementally hypothesis-by-hypothesis from data/patches_clean.csv:
- H1: Reviewer Pushback & Divergent Votes (Hirao et al., IEEE TSE 2022)
- H2: Human Reviewers vs. Bot & AI-Agent Authors (+ AI-agent inline sensitivity check)
- H3: Patch Size & Iterative Revisions (collinearity-screened churn/files + patch sets)
- H4: Change Context, CI Rechecks & Review Outcome (Backports, Maipradit et al. ASE 2023, Merged vs. Abandoned)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from tabulate import tabulate

try:
    from src.stats_utils import (
        cliffs_delta_full as cliffs_delta,
        format_p_value,
        holm_bonferroni,
        rho_magnitude as _rho_magnitude,
    )
except ImportError:
    from stats_utils import (
        cliffs_delta_full as cliffs_delta,
        format_p_value,
        holm_bonferroni,
        rho_magnitude as _rho_magnitude,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "patches_clean.csv"
HIGH_COMMENT_THRESHOLD = 5


def _fmt_p(p_val: float) -> str:
    return format_p_value(p_val, with_prefix=False, sci_digits=2)


def compare_two_groups(
    label: str,
    group_a_name: str,
    group_b_name: str,
    vals_a: pd.Series,
    vals_b: pd.Series,
    high_threshold: int | None = HIGH_COMMENT_THRESHOLD,
) -> dict[str, Any]:
    """Run Mann-Whitney U + Cliff's delta and return a report-ready summary dict."""
    a = vals_a.dropna()
    b = vals_b.dropna()
    delta, mag, u_stat, p_val = cliffs_delta(a, b)

    row: dict[str, Any] = {
        "Test": label,
        "Group A (n)": f"{group_a_name} ({len(a):,})",
        "Group B (n)": f"{group_b_name} ({len(b):,})",
        "Med A (IQR)": f"{a.median():.1f} ({a.quantile(0.25):.0f}-{a.quantile(0.75):.0f})",
        "Med B (IQR)": f"{b.median():.1f} ({b.quantile(0.25):.0f}-{b.quantile(0.75):.0f})",
        "Mean A vs B": f"{a.mean():.2f} vs {b.mean():.2f}",
        "% >=5 (A vs B)": (
            f"{100*(a>=high_threshold).mean():.1f}% vs {100*(b>=high_threshold).mean():.1f}%"
            if high_threshold is not None
            else "-"
        ),
        "MWU U": f"{u_stat:,.0f}",
        "p-value": _fmt_p(p_val),
        "Cliff's d": f"{delta:+.3f}",
        "Magnitude": mag,
    }
    return row


def analyze_h1_pushback_and_divergence(df: pd.DataFrame) -> list[dict[str, Any]]:
    """H1: Reviewer Pushback & Divergent Votes (Hirao et al., IEEE TSE 2022).

    Evaluates:
      - H1a: Negative non-owner human vote ever (`has_negative_human_vote_ever`) vs. None
      - H1b: Divergent non-owner human votes (`has_divergent_human_vote_ever`: both + and -) vs. Non-Divergent
      - Sensitivity checks:
          * Code-file inline comments only (`human_inline_code`)
          * Including autonomous AI-agent inline comments (`total_inline_with_ai`)
          * Human-owned patches only (`owner_is_human_total == True`)
      - Secondary process outcomes: patch sets (`num_patchsets`) & duration (`review_duration_hours`)
    """
    rows: list[dict[str, Any]] = []

    neg_mask = df["has_negative_human_vote_ever"].astype(bool)
    div_mask = df["has_divergent_human_vote_ever"].astype(bool)
    human_owned = df[df["owner_is_human_total"].astype(bool)]
    h_neg_mask = human_owned["has_negative_human_vote_ever"].astype(bool)
    h_div_mask = human_owned["has_divergent_human_vote_ever"].astype(bool)

    # Primary H1 tests (human_inline_total, N = 4,202)
    rows.append(
        compare_two_groups(
            "H1a Primary (Inline Total)",
            "Neg Vote Ever",
            "No Neg Vote",
            df.loc[neg_mask, "human_inline_total"],
            df.loc[~neg_mask, "human_inline_total"],
        )
    )
    rows.append(
        compare_two_groups(
            "H1b Divergent (Hirao TSE'22)",
            "Divergent (+ & -)",
            "Non-Divergent",
            df.loc[div_mask, "human_inline_total"],
            df.loc[~div_mask, "human_inline_total"],
        )
    )

    # Sensitivity & robustness checks
    rows.append(
        compare_two_groups(
            "H1a Code-File Inline Only",
            "Neg Vote Ever",
            "No Neg Vote",
            df.loc[neg_mask, "human_inline_code"],
            df.loc[~neg_mask, "human_inline_code"],
        )
    )
    rows.append(
        compare_two_groups(
            "H1a Incl. AI-Agent Inline",
            "Neg Vote Ever",
            "No Neg Vote",
            df.loc[neg_mask, "total_inline_with_ai"],
            df.loc[~neg_mask, "total_inline_with_ai"],
        )
    )
    rows.append(
        compare_two_groups(
            "H1a Human-Owned Only",
            "Neg Vote Ever",
            "No Neg Vote",
            human_owned.loc[h_neg_mask, "human_inline_total"],
            human_owned.loc[~h_neg_mask, "human_inline_total"],
        )
    )
    rows.append(
        compare_two_groups(
            "H1b Human-Owned Divergent",
            "Divergent (+ & -)",
            "Non-Divergent",
            human_owned.loc[h_div_mask, "human_inline_total"],
            human_owned.loc[~h_div_mask, "human_inline_total"],
        )
    )

    # Secondary process metrics (iteration & duration under pushback)
    rows.append(
        compare_two_groups(
            "H1 Process: Patch Sets",
            "Neg Vote Ever",
            "No Neg Vote",
            df.loc[neg_mask, "num_patchsets"],
            df.loc[~neg_mask, "num_patchsets"],
            high_threshold=None,
        )
    )
    rows.append(
        compare_two_groups(
            "H1 Process: Duration (h)",
            "Neg Vote Ever",
            "No Neg Vote",
            df.loc[neg_mask, "review_duration_hours"],
            df.loc[~neg_mask, "review_duration_hours"],
            high_threshold=None,
        )
    )

    # Print H1 Report
    rho_neg, p_neg = spearmanr(neg_mask.astype(int), df["human_inline_total"])
    rho_div, p_div = spearmanr(div_mask.astype(int), df["human_inline_total"])

    print("\n=== H1: Reviewer Pushback & Divergent Votes (Hirao et al., IEEE TSE 2022) ===")
    print(
        f"Spearman correlation with human_inline_total (N = {len(df):,}): "
        f"has_negative_human_vote_ever rho = {rho_neg:+.3f} (p = {_fmt_p(p_neg)}) | "
        f"has_divergent_human_vote_ever rho = {rho_div:+.3f} (p = {_fmt_p(p_div)})\n"
    )
    print(tabulate(rows, headers="keys", tablefmt="github", disable_numparse=True))

    # 3-way gradient breakdown: No Negative Vote vs. Negative-Only vs. Divergent (+ & -)
    neg_only_mask = neg_mask & (~div_mask)
    grad_rows = []
    for lbl, mask in [
        ("No Negative Human Vote", ~neg_mask),
        ("Negative-Only (no + vote)", neg_only_mask),
        ("Divergent (+ and - votes)", div_mask),
    ]:
        s = df.loc[mask, "human_inline_total"]
        m_rate = 100.0 * df.loc[mask, "merged"].mean()
        grad_rows.append(
            {
                "Vote Pattern": lbl,
                "Patches (n)": f"{len(s):,}",
                "% of Total": f"{100*len(s)/len(df):.1f}%",
                "Merge Rate": f"{m_rate:.1f}%",
                "% Zero": f"{100*(s==0).mean():.1f}%",
                "Median (Q1-Q3)": f"{s.median():.1f} ({s.quantile(0.25):.0f}-{s.quantile(0.75):.0f})",
                "Mean": f"{s.mean():.2f}",
                "P90": f"{s.quantile(0.90):.1f}",
                "% High (>=5)": f"{100*(s>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
            }
        )

    print("\n--- H1 Three-Way Vote Gradient (human_inline_total & Merge Rate) ---")
    print(tabulate(grad_rows, headers="keys", tablefmt="github"))
    return rows


def analyze_h2_reviewers_and_actors(df: pd.DataFrame) -> list[dict[str, Any]]:
    """H2: Human Reviewers vs. Bot & AI-Agent Authors (+ AI-agent inline sensitivity check).

    Evaluates:
      - H2a: Human reviewer participation (`num_human_reviewers`) — Spearman rho,
             multi-reviewer MWU/Cliff's d (overall, human-owned, and uncontested no-neg-vote),
             and reviewer-count bin gradient (0, 1, 2, 3, 4+)
      - H2b: Patch owner actor categories (`Human Total` [3,491] vs. `AI Agent` [289] vs. `CI Bot` [422]) —
             Kruskal-Wallis H, 3-way owner profile, pairwise MWU + Cliff's d on comments, churn, duration
      - H2 Sensitivity Check: `human_inline_total` vs. `total_inline_with_ai` across full dataset,
             owner categories, and key H1/H2 effect sizes
    """
    rows: list[dict[str, Any]] = []

    human_mask = df["owner_is_human_total"].astype(bool)
    ai_mask = df["owner_actor_category"] == "ai_agent"
    ci_mask = df["owner_actor_category"] == "ci_bot"
    no_neg_mask = ~df["has_negative_human_vote_ever"].astype(bool)

    human_df = df.loc[human_mask]
    no_neg_df = df.loc[no_neg_mask]

    # --- H2a: Human Reviewer Participation ---
    rho_all_h, p_all_h = spearmanr(df["num_human_reviewers"], df["human_inline_total"])
    rho_all_ai, p_all_ai = spearmanr(df["num_human_reviewers"], df["total_inline_with_ai"])
    rho_hum_h, p_hum_h = spearmanr(human_df["num_human_reviewers"], human_df["human_inline_total"])
    rho_noneg_h, p_noneg_h = spearmanr(no_neg_df["num_human_reviewers"], no_neg_df["human_inline_total"])

    rev_3plus = df["num_human_reviewers"] >= 3
    rev_1_2 = df["num_human_reviewers"].between(1, 2)
    rev_2plus = df["num_human_reviewers"] >= 2
    rev_0_1 = df["num_human_reviewers"] <= 1

    nn_rev_3plus = no_neg_df["num_human_reviewers"] >= 3
    nn_rev_1_2 = no_neg_df["num_human_reviewers"].between(1, 2)

    rev_rows: list[dict[str, Any]] = [
        compare_two_groups(
            "H2a Multi-Rev (Human Inline)",
            "2+ Human Revs",
            "0-1 Human Revs",
            df.loc[rev_2plus, "human_inline_total"],
            df.loc[rev_0_1, "human_inline_total"],
        ),
        compare_two_groups(
            "H2a Multi-Rev (With AI Inline)",
            "2+ Human Revs",
            "0-1 Human Revs",
            df.loc[rev_2plus, "total_inline_with_ai"],
            df.loc[rev_0_1, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H2a 3+ vs 1-2 (Human Inline)",
            "3+ Human Revs",
            "1-2 Human Revs",
            df.loc[rev_3plus, "human_inline_total"],
            df.loc[rev_1_2, "human_inline_total"],
        ),
        compare_two_groups(
            "H2a 3+ vs 1-2 (With AI Inline)",
            "3+ Human Revs",
            "1-2 Human Revs",
            df.loc[rev_3plus, "total_inline_with_ai"],
            df.loc[rev_1_2, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H2a Uncontested Only (No Neg)",
            "3+ Human Revs",
            "1-2 Human Revs",
            no_neg_df.loc[nn_rev_3plus, "human_inline_total"],
            no_neg_df.loc[nn_rev_1_2, "human_inline_total"],
        ),
    ]
    rows.extend(rev_rows)

    # Reviewer-count bin gradient
    rev_bin_rows = []
    for lbl, mask in [
        ("0 human reviewers", df["num_human_reviewers"] == 0),
        ("1 human reviewer", df["num_human_reviewers"] == 1),
        ("2 human reviewers", df["num_human_reviewers"] == 2),
        ("3 human reviewers", df["num_human_reviewers"] == 3),
        ("4+ human reviewers", df["num_human_reviewers"] >= 4),
    ]:
        sub = df.loc[mask]
        sh = sub["human_inline_total"]
        sa = sub["total_inline_with_ai"]
        rev_bin_rows.append(
            {
                "Reviewer Bin": lbl,
                "Patches (n)": f"{len(sub):,}",
                "% Total": f"{100*len(sub)/len(df):.1f}%",
                "Merge Rate": f"{100*sub['merged'].mean():.1f}%",
                "% Zero (H)": f"{100*(sh==0).mean():.1f}%",
                "Med H (IQR)": f"{sh.median():.1f} ({sh.quantile(0.25):.0f}-{sh.quantile(0.75):.0f})",
                "Mean H": f"{sh.mean():.2f}",
                "% >=5 (H)": f"{100*(sh>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
                "Mean +AI": f"{sa.mean():.2f}",
                "% >=5 (+AI)": f"{100*(sa>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
            }
        )

    # --- H2b: Patch Owner Actor Categories (Human vs. AI Agent vs. CI Bot) ---
    kw_h_stat, kw_h_p = kruskal(
        df.loc[human_mask, "human_inline_total"],
        df.loc[ai_mask, "human_inline_total"],
        df.loc[ci_mask, "human_inline_total"],
    )
    kw_ai_stat, kw_ai_p = kruskal(
        df.loc[human_mask, "total_inline_with_ai"],
        df.loc[ai_mask, "total_inline_with_ai"],
        df.loc[ci_mask, "total_inline_with_ai"],
    )

    owner_profile_rows = []
    for lbl, mask in [
        ("Human Total (human + ai_assisted)", human_mask),
        ("AI Agent Owner (swordnimi)", ai_mask),
        ("CI Bot Owner (release/proposal)", ci_mask),
    ]:
        sub = df.loc[mask]
        sh = sub["human_inline_total"]
        sai = sub["ai_agent_inline_total"]
        st = sub["total_inline_with_ai"]
        owner_profile_rows.append(
            {
                "Owner Category": lbl,
                "n (% Total)": f"{len(sub):,} ({100*len(sub)/len(df):.1f}%)",
                "Merge %": f"{100*sub['merged'].mean():.1f}%",
                "Med Churn": f"{sub['churn'].median():.0f}",
                "Med Dur (h)": f"{sub['review_duration_hours'].median():.1f}",
                "Med H-Revs": f"{sub['num_human_reviewers'].median():.0f}",
                "% AI-Rev": f"{100*sub['has_ai_agent_review'].astype(bool).mean():.1f}%",
                "Human Med (IQR) / Mean": f"{sh.median():.1f} ({sh.quantile(0.25):.0f}-{sh.quantile(0.75):.0f}) / {sh.mean():.2f}",
                "% >=5 (H)": f"{100*(sh>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
                "AI-Inline Mean": f"{sai.mean():.2f}",
                "With-AI Med (IQR) / Mean": f"{st.median():.1f} ({st.quantile(0.25):.0f}-{st.quantile(0.75):.0f}) / {st.mean():.2f}",
                "% >=5 (+AI)": f"{100*(st>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
            }
        )

    owner_pair_rows: list[dict[str, Any]] = [
        compare_two_groups(
            "H2b Human vs AI Owner (Human Inline)",
            "Human Owner",
            "AI Agent Owner",
            df.loc[human_mask, "human_inline_total"],
            df.loc[ai_mask, "human_inline_total"],
        ),
        compare_two_groups(
            "H2b Human vs AI Owner (With AI Inline)",
            "Human Owner",
            "AI Agent Owner",
            df.loc[human_mask, "total_inline_with_ai"],
            df.loc[ai_mask, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H2b Human vs CI Bot (Human Inline)",
            "Human Owner",
            "CI Bot Owner",
            df.loc[human_mask, "human_inline_total"],
            df.loc[ci_mask, "human_inline_total"],
        ),
        compare_two_groups(
            "H2b Human vs CI Bot (With AI Inline)",
            "Human Owner",
            "CI Bot Owner",
            df.loc[human_mask, "total_inline_with_ai"],
            df.loc[ci_mask, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H2b AI Agent vs CI Bot (Human Inline)",
            "AI Agent Owner",
            "CI Bot Owner",
            df.loc[ai_mask, "human_inline_total"],
            df.loc[ci_mask, "human_inline_total"],
        ),
        compare_two_groups(
            "H2b AI Agent vs CI Bot (With AI Inline)",
            "AI Agent Owner",
            "CI Bot Owner",
            df.loc[ai_mask, "total_inline_with_ai"],
            df.loc[ci_mask, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H2b Paradox: Churn (LOC)",
            "AI Agent Owner",
            "Human Owner",
            df.loc[ai_mask, "churn"],
            df.loc[human_mask, "churn"],
            high_threshold=None,
        ),
        compare_two_groups(
            "H2b Paradox: Duration (h)",
            "AI Agent Owner",
            "Human Owner",
            df.loc[ai_mask, "review_duration_hours"],
            df.loc[human_mask, "review_duration_hours"],
            high_threshold=None,
        ),
    ]
    rows.extend(owner_pair_rows)

    # --- Part C: Global Sensitivity Check (human_inline_total vs. total_inline_with_ai) ---
    sens_summary_rows = []
    for lbl, mask in [
        ("All Closed Patches", pd.Series(True, index=df.index)),
        ("Human Total Owners", human_mask),
        ("AI Agent Owners", ai_mask),
        ("CI Bot Owners", ci_mask),
    ]:
        sub = df.loc[mask]
        sh = sub["human_inline_total"]
        st = sub["total_inline_with_ai"]
        ai_c = sub["ai_agent_inline_total"]
        sens_summary_rows.append(
            {
                "Subset": lbl,
                "n": f"{len(sub):,}",
                "Human Sum": f"{int(sh.sum()):,}",
                "+AI Sum (Delta)": f"{int(st.sum()):,} (+{int(ai_c.sum()):,})",
                "Patches w/ AI Inline": f"{int((ai_c > 0).sum()):,} ({100*(ai_c>0).mean():.1f}%)",
                "% >=1 (H -> +AI)": f"{100*(sh>=1).mean():.1f}% -> {100*(st>=1).mean():.1f}%",
                "% >=5 (H -> +AI)": f"{100*(sh>=5).mean():.1f}% -> {100*(st>=5).mean():.1f}%",
                "Med (H -> +AI)": f"{sh.median():.1f} -> {st.median():.1f}",
                "Mean (H -> +AI)": f"{sh.mean():.2f} -> {st.mean():.2f}",
                "P90 (H -> +AI)": f"{sh.quantile(0.90):.1f} -> {st.quantile(0.90):.1f}",
            }
        )

    # Side-by-side effect size stability check (H1 + H2 metrics under Human vs. +AI)
    neg_mask = df["has_negative_human_vote_ever"].astype(bool)
    div_mask = df["has_divergent_human_vote_ever"].astype(bool)
    effect_sens_rows = []
    for name, m_a, m_b in [
        ("H1a: Neg Vote Ever vs. None", neg_mask, ~neg_mask),
        ("H1b: Divergent (+ & -) vs. Non-Div", div_mask, ~div_mask),
        ("H2a: 2+ vs. 0-1 Human Reviewers", rev_2plus, rev_0_1),
        ("H2a: 3+ vs. 1-2 Human Reviewers", rev_3plus, rev_1_2),
        ("H2b: Human vs. AI Agent Owner", human_mask, ai_mask),
        ("H2b: Human vs. CI Bot Owner", human_mask, ci_mask),
        ("H2b: AI Agent vs. CI Bot Owner", ai_mask, ci_mask),
    ]:
        d_h, mag_h, _, p_h = cliffs_delta(df.loc[m_a, "human_inline_total"], df.loc[m_b, "human_inline_total"])
        d_t, mag_t, _, p_t = cliffs_delta(df.loc[m_a, "total_inline_with_ai"], df.loc[m_b, "total_inline_with_ai"])
        shift = d_t - d_h
        verdict = "Unchanged" if mag_h == mag_t and np.sign(d_h) == np.sign(d_t) else f"Shifted ({mag_h} -> {mag_t})"
        effect_sens_rows.append(
            {
                "Comparison": name,
                "Cliff's d (Human)": f"{d_h:+.3f} ({mag_h})",
                "p (Human)": _fmt_p(p_h),
                "Cliff's d (+AI)": f"{d_t:+.3f} ({mag_t})",
                "p (+AI)": _fmt_p(p_t),
                "Delta Shift": f"{shift:+.3f}",
                "Conclusion": verdict,
            }
        )

    # Print H2 Report
    print("\n=== H2: Human Reviewers vs. Bot & AI-Agent Authors ===")
    print(
        f"H2a Spearman rho (num_human_reviewers): "
        f"All (human_inline_total) = {rho_all_h:+.3f} (p = {_fmt_p(p_all_h)}) | "
        f"All (total_inline_with_ai) = {rho_all_ai:+.3f} (p = {_fmt_p(p_all_ai)}) | "
        f"Human-Owned = {rho_hum_h:+.3f} (p = {_fmt_p(p_hum_h)}) | "
        f"Uncontested (No Neg Vote) = {rho_noneg_h:+.3f} (p = {_fmt_p(p_noneg_h)})\n"
    )
    print("--- H2a Human Reviewer Participation: Mann-Whitney U & Cliff's Delta ---")
    print(tabulate(rev_rows, headers="keys", tablefmt="github", disable_numparse=True))

    print("\n--- H2a Human Reviewer Count Gradient ---")
    print(tabulate(rev_bin_rows, headers="keys", tablefmt="github"))

    print(
        f"\n--- H2b Patch Owner Actor Categories (3-Way Profile) ---\n"
        f"Kruskal-Wallis H across [Human, AI Agent, CI Bot]: "
        f"human_inline_total H = {kw_h_stat:.2f} (p = {_fmt_p(kw_h_p)}) | "
        f"total_inline_with_ai H = {kw_ai_stat:.2f} (p = {_fmt_p(kw_ai_p)})\n"
    )
    print(tabulate(owner_profile_rows, headers="keys", tablefmt="github"))

    print("\n--- H2b Pairwise Owner Comparisons (Human Inline vs. With-AI Inline + Paradox Metrics) ---")
    print(tabulate(owner_pair_rows, headers="keys", tablefmt="github", disable_numparse=True))

    print("\n--- H2 Sensitivity Check 1: Distribution Shift (human_inline_total vs. total_inline_with_ai) ---")
    print(tabulate(sens_summary_rows, headers="keys", tablefmt="github"))

    print("\n--- H2 Sensitivity Check 2: Effect-Size Stability (human_inline_total vs. total_inline_with_ai) ---")
    print(tabulate(effect_sens_rows, headers="keys", tablefmt="github", disable_numparse=True))
    return rows


def analyze_h3_size_and_iterations(df: pd.DataFrame) -> list[dict[str, Any]]:
    """H3: Patch Size & Iterative Revisions.

    Evaluates:
      - Collinearity check between `churn` and `files_changed` (All vs. Human-Owned)
      - Spearman rank correlations for `num_patchsets`, `churn`, `files_changed` across:
          * All closed patches (N = 4,202) — `human_inline_total` and `total_inline_with_ai`
          * Human-authored patches only (`owner_is_human_total == True`, n = 3,491)
          * Human-authored non-backports (primary development patches)
          * Uncontested human-authored patches (`has_negative_human_vote_ever == False`)
      - Mann-Whitney U + Cliff's delta group comparisons (large vs. small churn; multi-patchset vs. 1 PS)
      - Stratified gradients across `num_patchsets` bins and `churn` LOC bins (All vs. Human-Owned)
    """
    rows: list[dict[str, Any]] = []

    human_mask = df["owner_is_human_total"].astype(bool)
    human_df = df.loc[human_mask]
    human_primary_df = df.loc[human_mask & (~df["is_backport"].astype(bool))]
    human_noneg_df = df.loc[human_mask & (~df["has_negative_human_vote_ever"].astype(bool))]

    # Collinearity check: churn <-> files_changed
    rho_col_all, p_col_all = spearmanr(df["churn"], df["files_changed"])
    rho_col_hum, p_col_hum = spearmanr(human_df["churn"], human_df["files_changed"])
    rho_ps_churn_all, _ = spearmanr(df["num_patchsets"], df["churn"])
    rho_ps_churn_hum, _ = spearmanr(human_df["num_patchsets"], human_df["churn"])

    # Table 1: Spearman correlation summary across subsets & outcome metrics
    spearman_rows = []
    predictors = [
        ("num_patchsets", "Patch Sets (Revisions)"),
        ("churn", "Patch Churn (LOC; primary size)"),
        ("files_changed", "Files Changed (collinear w/ churn)"),
    ]
    subsets = [
        (f"All Patches (n={len(df):,}) [Human]", df, "human_inline_total"),
        (f"All Patches (n={len(df):,}) [+AI]", df, "total_inline_with_ai"),
        (f"Human-Owned (n={len(human_df):,}) [Human]", human_df, "human_inline_total"),
        (f"Human Non-Backport (n={len(human_primary_df):,}) [Human]", human_primary_df, "human_inline_total"),
        (f"Human No-Neg-Vote (n={len(human_noneg_df):,}) [Human]", human_noneg_df, "human_inline_total"),
    ]
    for col, label in predictors:
        row: dict[str, Any] = {"Metric": label}
        for sub_lbl, sub_df, target_col in subsets:
            r, p = spearmanr(sub_df[col], sub_df[target_col])
            row[sub_lbl] = f"{r:+.3f} (p={_fmt_p(p)})"
        spearman_rows.append(row)

    # Table 2: Mann-Whitney U & Cliff's delta group comparisons (All vs. Human-Owned)
    mwu_rows: list[dict[str, Any]] = [
        # Patch sets (All vs. Human-Owned vs. Uncontested Human)
        compare_two_groups(
            "H3a Patch Sets (All: 2+ vs 1)",
            "2+ Patch Sets",
            "1 Patch Set",
            df.loc[df["num_patchsets"] >= 2, "human_inline_total"],
            df.loc[df["num_patchsets"] == 1, "human_inline_total"],
        ),
        compare_two_groups(
            "H3a Patch Sets (Human: 2+ vs 1)",
            "2+ Patch Sets",
            "1 Patch Set",
            human_df.loc[human_df["num_patchsets"] >= 2, "human_inline_total"],
            human_df.loc[human_df["num_patchsets"] == 1, "human_inline_total"],
        ),
        compare_two_groups(
            "H3a Patch Sets (All: 5+ vs 1-4)",
            "5+ Patch Sets",
            "1-4 Patch Sets",
            df.loc[df["num_patchsets"] >= 5, "human_inline_total"],
            df.loc[df["num_patchsets"] <= 4, "human_inline_total"],
        ),
        compare_two_groups(
            "H3a Patch Sets (Human No-Neg: 2+ vs 1)",
            "2+ Patch Sets",
            "1 Patch Set",
            human_noneg_df.loc[human_noneg_df["num_patchsets"] >= 2, "human_inline_total"],
            human_noneg_df.loc[human_noneg_df["num_patchsets"] == 1, "human_inline_total"],
        ),
        # Churn (All vs. Human-Owned vs. Human Non-Backport vs. With AI)
        compare_two_groups(
            "H3b Churn >100 vs <=100 (All, Human)",
            "Churn >100 LOC",
            "Churn <=100 LOC",
            df.loc[df["churn"] > 100, "human_inline_total"],
            df.loc[df["churn"] <= 100, "human_inline_total"],
        ),
        compare_two_groups(
            "H3b Churn >100 vs <=100 (All, +AI)",
            "Churn >100 LOC",
            "Churn <=100 LOC",
            df.loc[df["churn"] > 100, "total_inline_with_ai"],
            df.loc[df["churn"] <= 100, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H3b Churn >100 vs <=100 (Human-Owned)",
            "Churn >100 LOC",
            "Churn <=100 LOC",
            human_df.loc[human_df["churn"] > 100, "human_inline_total"],
            human_df.loc[human_df["churn"] <= 100, "human_inline_total"],
        ),
        compare_two_groups(
            "H3b Churn >100 vs <=100 (Human No-Neg)",
            "Churn >100 LOC",
            "Churn <=100 LOC",
            human_noneg_df.loc[human_noneg_df["churn"] > 100, "human_inline_total"],
            human_noneg_df.loc[human_noneg_df["churn"] <= 100, "human_inline_total"],
        ),
    ]
    rows.extend(mwu_rows)

    # Table 3: Patch-set revision bin gradient (All vs. Human-Owned)
    ps_bins = [
        ("1 patch set", lambda d: d["num_patchsets"] == 1),
        ("2 patch sets", lambda d: d["num_patchsets"] == 2),
        ("3-4 patch sets", lambda d: d["num_patchsets"].between(3, 4)),
        ("5-9 patch sets", lambda d: d["num_patchsets"].between(5, 9)),
        ("10+ patch sets", lambda d: d["num_patchsets"] >= 10),
    ]
    ps_grad_rows = []
    for lbl, fn in ps_bins:
        sa = df.loc[fn(df), "human_inline_total"]
        sh = human_df.loc[fn(human_df), "human_inline_total"]
        ps_grad_rows.append(
            {
                "Patch Sets Bin": lbl,
                "All n (%)": f"{len(sa):,} ({100*len(sa)/len(df):.1f}%)",
                "All Med (IQR)": f"{sa.median():.1f} ({sa.quantile(0.25):.0f}-{sa.quantile(0.75):.0f})",
                "All Mean": f"{sa.mean():.2f}",
                "All % >=5": f"{100*(sa>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
                "Human-Owned n": f"{len(sh):,}",
                "Human Med (IQR)": f"{sh.median():.1f} ({sh.quantile(0.25):.0f}-{sh.quantile(0.75):.0f})",
                "Human Mean": f"{sh.mean():.2f}",
                "Human % >=5": f"{100*(sh>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
            }
        )

    # Table 4: Churn LOC bin gradient (All vs. Human-Owned)
    churn_bins = [
        ("0-10 LOC", lambda d: d["churn"] <= 10),
        ("11-50 LOC", lambda d: d["churn"].between(11, 50)),
        ("51-200 LOC", lambda d: d["churn"].between(51, 200)),
        ("201-1,000 LOC", lambda d: d["churn"].between(201, 1000)),
        (">1,000 LOC", lambda d: d["churn"] > 1000),
    ]
    churn_grad_rows = []
    for lbl, fn in churn_bins:
        sub_all = df.loc[fn(df)]
        sub_hum = human_df.loc[fn(human_df)]
        sa = sub_all["human_inline_total"]
        sh = sub_hum["human_inline_total"]
        ai_share = 100.0 * (sub_all["owner_actor_category"] == "ai_agent").mean()
        churn_grad_rows.append(
            {
                "Churn Bin": lbl,
                "All n (%)": f"{len(sa):,} ({100*len(sa)/len(df):.1f}%)",
                "% AI-Owned": f"{ai_share:.1f}%",
                "All Med (IQR)": f"{sa.median():.1f} ({sa.quantile(0.25):.0f}-{sa.quantile(0.75):.0f})",
                "All Mean": f"{sa.mean():.2f}",
                "All % >=5": f"{100*(sa>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
                "Human-Owned n": f"{len(sh):,}",
                "Human Med (IQR)": f"{sh.median():.1f} ({sh.quantile(0.25):.0f}-{sh.quantile(0.75):.0f})",
                "Human Mean": f"{sh.mean():.2f}",
                "Human % >=5": f"{100*(sh>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
            }
        )

    # Print H3 Report
    print("\n=== H3: Patch Size & Iterative Revisions ===")
    print(
        f"Collinearity check (churn <-> files_changed): "
        f"All rho = {rho_col_all:+.3f} (p = {_fmt_p(p_col_all)}) | "
        f"Human-Owned rho = {rho_col_hum:+.3f} (p = {_fmt_p(p_col_hum)}) [both >= 0.70 -> treat churn as primary size metric]\n"
        f"Cross-link (num_patchsets <-> churn): "
        f"All rho = {rho_ps_churn_all:+.3f} | Human-Owned rho = {rho_ps_churn_hum:+.3f}\n"
    )
    print("--- H3 Spearman Rank Correlations: All Patches vs. Human-Authored Subsets ---")
    print(tabulate(spearman_rows, headers="keys", tablefmt="github"))

    print("\n--- H3 Group Comparisons: Mann-Whitney U & Cliff's Delta ---")
    print(tabulate(mwu_rows, headers="keys", tablefmt="github", disable_numparse=True))

    print("\n--- H3a Patch-Set Revision Gradient (All Patches vs. Human-Owned) ---")
    print(tabulate(ps_grad_rows, headers="keys", tablefmt="github"))

    print("\n--- H3b Patch Churn (LOC) Gradient (All Patches vs. Human-Owned) ---")
    print(tabulate(churn_grad_rows, headers="keys", tablefmt="github"))
    return rows


def analyze_h4_context_rechecks_and_outcome(df: pd.DataFrame) -> list[dict[str, Any]]:
    """H4: Change Context, CI Friction / Rechecks & Review Outcome.

    Evaluates:
      - H4a: Primary development vs. Backports (`is_backport`) — All, +AI, Human-Owned, Human Uncontested
      - H4b: CI Friction & Repeated Rechecks (Maipradit et al., ASE 2023) — `total_recheck_count` and
             `has_build_or_ci_file` vs. human inline comments and review duration
      - H4c: Review Outcome (`MERGED` vs. `ABANDONED`) — testing the intuitive belief that abandoned
             changes attract heavier debate (counter-intuitive / refuted check across All, Human-Owned, +AI)
    """
    rows: list[dict[str, Any]] = []

    human_mask = df["owner_is_human_total"].astype(bool)
    human_df = df.loc[human_mask]
    human_primary_df = df.loc[human_mask & (~df["is_backport"].astype(bool))]
    human_noneg_df = df.loc[human_mask & (~df["has_negative_human_vote_ever"].astype(bool))]

    bp_all = df["is_backport"].astype(bool)
    bp_hum = human_df["is_backport"].astype(bool)
    bp_hnn = human_noneg_df["is_backport"].astype(bool)

    rec_all = df["total_recheck_count"] >= 1
    rec_hum = human_df["total_recheck_count"] >= 1
    ci_file_all = df["has_build_or_ci_file"].astype(bool)
    ci_file_hum = human_df["has_build_or_ci_file"].astype(bool)

    merged_all = df["merged"].astype(bool)
    merged_hum = human_df["merged"].astype(bool)
    merged_hp = human_primary_df["merged"].astype(bool)

    # H4a: Primary vs. Backport
    h4a_rows = [
        compare_two_groups(
            "H4a Primary vs Backport (All, Human)",
            "Primary Branch",
            "Backport",
            df.loc[~bp_all, "human_inline_total"],
            df.loc[bp_all, "human_inline_total"],
        ),
        compare_two_groups(
            "H4a Primary vs Backport (All, +AI)",
            "Primary Branch",
            "Backport",
            df.loc[~bp_all, "total_inline_with_ai"],
            df.loc[bp_all, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H4a Primary vs Backport (Human-Owned)",
            "Primary Branch",
            "Backport",
            human_df.loc[~bp_hum, "human_inline_total"],
            human_df.loc[bp_hum, "human_inline_total"],
        ),
        compare_two_groups(
            "H4a Primary vs Backport (Human No-Neg)",
            "Primary Branch",
            "Backport",
            human_noneg_df.loc[~bp_hnn, "human_inline_total"],
            human_noneg_df.loc[bp_hnn, "human_inline_total"],
        ),
    ]
    rows.extend(h4a_rows)

    # H4b: CI Friction & Repeated Rechecks (Maipradit et al., ASE 2023)
    rho_rec_c_all, p_rec_c_all = spearmanr(df["total_recheck_count"], df["human_inline_total"])
    rho_rec_c_hum, p_rec_c_hum = spearmanr(human_df["total_recheck_count"], human_df["human_inline_total"])
    rho_rec_d_all, p_rec_d_all = spearmanr(df["total_recheck_count"], df["review_duration_hours"])
    rho_rec_d_hum, p_rec_d_hum = spearmanr(human_df["total_recheck_count"], human_df["review_duration_hours"])

    h4b_rows = [
        compare_two_groups(
            "H4b Recheck >=1 vs 0 (All, Comments)",
            "Has Recheck (>=1)",
            "No Recheck (0)",
            df.loc[rec_all, "human_inline_total"],
            df.loc[~rec_all, "human_inline_total"],
        ),
        compare_two_groups(
            "H4b Recheck >=1 vs 0 (Human, Comments)",
            "Has Recheck (>=1)",
            "No Recheck (0)",
            human_df.loc[rec_hum, "human_inline_total"],
            human_df.loc[~rec_hum, "human_inline_total"],
        ),
        compare_two_groups(
            "H4b Recheck >=1 vs 0 (All, Duration h)",
            "Has Recheck (>=1)",
            "No Recheck (0)",
            df.loc[rec_all, "review_duration_hours"],
            df.loc[~rec_all, "review_duration_hours"],
            high_threshold=None,
        ),
        compare_two_groups(
            "H4b Build/CI File (All, Comments)",
            "Touches CI/Build",
            "No CI/Build File",
            df.loc[ci_file_all, "human_inline_total"],
            df.loc[~ci_file_all, "human_inline_total"],
        ),
        compare_two_groups(
            "H4b Build/CI File (Human, Comments)",
            "Touches CI/Build",
            "No CI/Build File",
            human_df.loc[ci_file_hum, "human_inline_total"],
            human_df.loc[~ci_file_hum, "human_inline_total"],
        ),
    ]
    rows.extend(h4b_rows)

    recheck_bins = [
        ("0 rechecks", df["total_recheck_count"] == 0),
        ("1 recheck", df["total_recheck_count"] == 1),
        ("2-3 rechecks", df["total_recheck_count"].between(2, 3)),
        ("4+ rechecks", df["total_recheck_count"] >= 4),
    ]
    recheck_grad_rows = []
    for lbl, mask in recheck_bins:
        sub = df.loc[mask]
        sh = sub["human_inline_total"]
        recheck_grad_rows.append(
            {
                "Recheck Bin": lbl,
                "Patches (n)": f"{len(sub):,} ({100*len(sub)/len(df):.1f}%)",
                "Merge %": f"{100*sub['merged'].mean():.1f}%",
                "Med Dur (h)": f"{sub['review_duration_hours'].median():.1f}",
                "Med PS": f"{sub['num_patchsets'].median():.0f}",
                "Med Comments (IQR)": f"{sh.median():.1f} ({sh.quantile(0.25):.0f}-{sh.quantile(0.75):.0f})",
                "Mean": f"{sh.mean():.2f}",
                "% >=5": f"{100*(sh>=HIGH_COMMENT_THRESHOLD).mean():.1f}%",
            }
        )

    # H4c: Review Outcome (MERGED vs. ABANDONED — Counter-Intuitive / Refuted Check)
    h4c_rows = [
        compare_two_groups(
            "H4c Merged vs Abandoned (All, Human)",
            "MERGED",
            "ABANDONED",
            df.loc[merged_all, "human_inline_total"],
            df.loc[~merged_all, "human_inline_total"],
        ),
        compare_two_groups(
            "H4c Merged vs Abandoned (All, +AI)",
            "MERGED",
            "ABANDONED",
            df.loc[merged_all, "total_inline_with_ai"],
            df.loc[~merged_all, "total_inline_with_ai"],
        ),
        compare_two_groups(
            "H4c Merged vs Abandoned (Human-Owned)",
            "MERGED",
            "ABANDONED",
            human_df.loc[merged_hum, "human_inline_total"],
            human_df.loc[~merged_hum, "human_inline_total"],
        ),
        compare_two_groups(
            "H4c Merged vs Abandoned (Human Primary)",
            "MERGED",
            "ABANDONED",
            human_primary_df.loc[merged_hp, "human_inline_total"],
            human_primary_df.loc[~merged_hp, "human_inline_total"],
        ),
    ]
    rows.extend(h4c_rows)

    print("\n=== H4: Change Context, CI Friction / Rechecks & Review Outcome ===")
    print("--- H4a Target Branch / Change Maturity: Primary vs. Backport ---")
    print(tabulate(h4a_rows, headers="keys", tablefmt="github", disable_numparse=True))

    print(
        f"\n--- H4b CI Friction & Repeated Rechecks (Maipradit et al., ASE 2023) ---\n"
        f"Spearman rho (total_recheck_count <-> human_inline_total): "
        f"All = {rho_rec_c_all:+.3f} (p = {_fmt_p(p_rec_c_all)}) | Human-Owned = {rho_rec_c_hum:+.3f} (p = {_fmt_p(p_rec_c_hum)})\n"
        f"Spearman rho (total_recheck_count <-> review_duration_hours): "
        f"All = {rho_rec_d_all:+.3f} (p = {_fmt_p(p_rec_d_all)}) | Human-Owned = {rho_rec_d_hum:+.3f} (p = {_fmt_p(p_rec_d_hum)})\n"
    )
    print(tabulate(h4b_rows, headers="keys", tablefmt="github", disable_numparse=True))

    print("\n--- H4b Recheck Count Gradient ---")
    print(tabulate(recheck_grad_rows, headers="keys", tablefmt="github"))

    print("\n--- H4c Review Outcome: MERGED vs. ABANDONED (Counter-Intuitive / Refuted Check) ---")
    print(tabulate(h4c_rows, headers="keys", tablefmt="github", disable_numparse=True))
    return rows


def print_master_holm_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run all 20 primary H1-H4 tests with Holm-Bonferroni FWER correction (alpha = 0.05)."""
    human_mask = df["owner_is_human_total"].astype(bool)
    human_df = df.loc[human_mask]
    ai_mask = df["owner_actor_category"] == "ai_agent"
    ci_mask = df["owner_actor_category"] == "ci_bot"
    neg_mask = df["has_negative_human_vote_ever"].astype(bool)
    div_mask = df["has_divergent_human_vote_ever"].astype(bool)
    bp_all = df["is_backport"].astype(bool)
    bp_hum = human_df["is_backport"].astype(bool)
    rec_all = df["total_recheck_count"] >= 1
    rec_hum = human_df["total_recheck_count"] >= 1
    ci_file_all = df["has_build_or_ci_file"].astype(bool)
    merged_all = df["merged"].astype(bool)

    specs: list[tuple[str, str, str, float, str, str]] = []

    def add_mwu(hid: str, desc: str, x: pd.Series, y: pd.Series) -> None:
        d, mag, _, p = cliffs_delta(x.dropna(), y.dropna())
        specs.append((hid, desc, "MWU / Cliff's d", p, f"d = {d:+.3f}", mag))

    def add_rho(hid: str, desc: str, x: pd.Series, y: pd.Series) -> None:
        r, p = spearmanr(x, y)
        specs.append((hid, desc, "Spearman rho", float(p), f"rho = {r:+.3f}", _rho_magnitude(float(r))))

    # H1: Reviewer Pushback & Divergent Votes
    add_mwu("H1a", "Neg Vote Ever vs. None (All, Human)", df.loc[neg_mask, "human_inline_total"], df.loc[~neg_mask, "human_inline_total"])
    add_mwu("H1b", "Divergent (+ & -) vs. Non-Div (All, Human)", df.loc[div_mask, "human_inline_total"], df.loc[~div_mask, "human_inline_total"])

    # H2: Human Reviewers vs. Bot & AI-Agent Authors (+ Sensitivity)
    add_rho("H2a", "Human Reviewers <-> Comments (All, Human)", df["num_human_reviewers"], df["human_inline_total"])
    add_mwu("H2a", "2+ vs. 0-1 Human Reviewers (All, Human)", df.loc[df["num_human_reviewers"] >= 2, "human_inline_total"], df.loc[df["num_human_reviewers"] <= 1, "human_inline_total"])
    add_mwu("H2b", "Human vs. AI Agent Owner (Human Inline)", df.loc[human_mask, "human_inline_total"], df.loc[ai_mask, "human_inline_total"])
    add_mwu("H2b*", "Human vs. AI Agent Owner (+AI Sensitivity)", df.loc[human_mask, "total_inline_with_ai"], df.loc[ai_mask, "total_inline_with_ai"])
    add_mwu("H2b", "Human vs. CI Bot Owner (Human Inline)", df.loc[human_mask, "human_inline_total"], df.loc[ci_mask, "human_inline_total"])
    add_mwu("H2b", "AI vs. Human Owner: Patch Churn (LOC)", df.loc[ai_mask, "churn"], df.loc[human_mask, "churn"])
    add_mwu("H2b", "AI vs. Human Owner: Review Duration (h)", df.loc[ai_mask, "review_duration_hours"], df.loc[human_mask, "review_duration_hours"])

    # H3: Patch Size & Iterative Revisions
    add_rho("H3a", "Patch Sets <-> Comments (All, Human)", df["num_patchsets"], df["human_inline_total"])
    add_mwu("H3a", "2+ vs. 1 Patch Set (Human-Owned, Human)", human_df.loc[human_df["num_patchsets"] >= 2, "human_inline_total"], human_df.loc[human_df["num_patchsets"] == 1, "human_inline_total"])
    add_rho("H3b", "Patch Churn <-> Comments (All, Human)", df["churn"], df["human_inline_total"])
    add_rho("H3b", "Patch Churn <-> Comments (Human-Owned)", human_df["churn"], human_df["human_inline_total"])
    add_mwu("H3b", "Churn >100 vs. <=100 LOC (Human-Owned)", human_df.loc[human_df["churn"] > 100, "human_inline_total"], human_df.loc[human_df["churn"] <= 100, "human_inline_total"])

    # H4: Change Context, CI Rechecks & Review Outcome
    add_mwu("H4a", "Primary vs. Backport (All, Human)", df.loc[~bp_all, "human_inline_total"], df.loc[bp_all, "human_inline_total"])
    add_mwu("H4a", "Primary vs. Backport (Human-Owned)", human_df.loc[~bp_hum, "human_inline_total"], human_df.loc[bp_hum, "human_inline_total"])
    add_mwu("H4b", "Recheck >=1 vs. 0 (Human-Owned, Comments)", human_df.loc[rec_hum, "human_inline_total"], human_df.loc[~rec_hum, "human_inline_total"])
    add_mwu("H4b", "Recheck >=1 vs. 0 (All, Duration h)", df.loc[rec_all, "review_duration_hours"], df.loc[~rec_all, "review_duration_hours"])
    add_mwu("H4b", "Touches CI/Build File vs. None (All, Human)", df.loc[ci_file_all, "human_inline_total"], df.loc[~ci_file_all, "human_inline_total"])
    add_mwu("H4c", "MERGED vs. ABANDONED (All, Human)", df.loc[merged_all, "human_inline_total"], df.loc[~merged_all, "human_inline_total"])

    raw_ps = [s[3] for s in specs]
    adj_ps = holm_bonferroni(raw_ps)

    master_rows: list[dict[str, Any]] = []
    for (hid, desc, test_type, p_raw, eff, mag), p_adj in zip(specs, adj_ps):
        sig = "Yes" if p_adj < 0.05 else "No"
        if sig == "No":
            practical = "Not Sig."
        elif mag == "Negligible":
            practical = "Sig. / Negligible"
        else:
            practical = f"Supported ({mag})"
        master_rows.append(
            {
                "ID": hid,
                "Primary Test": desc,
                "Test": test_type,
                "Effect Size": eff,
                "Magnitude": mag,
                "Raw p": _fmt_p(p_raw),
                "Holm p_adj": _fmt_p(p_adj),
                "Sig (0.05)": sig,
                "Outcome": practical,
            }
        )

    n_sig = sum(1 for r in master_rows if r["Sig (0.05)"] == "Yes")
    print(f"\n=== Master H1-H4 Summary Table (Holm-Bonferroni FWER Correction, m = {len(master_rows)}, alpha = 0.05) ===")
    print(f"Significant after Holm-Bonferroni correction: {n_sig}/{len(master_rows)} tests (non-significant: {len(master_rows) - n_sig})\n")
    print(tabulate(master_rows, headers="keys", tablefmt="github", disable_numparse=True))
    return master_rows


def analyze_external_reviewer_sensitivity(df: pd.DataFrame) -> list[dict[str, Any]]:
    """4th sensitivity check: compare H1-H4 primary comment tests on human_inline_total vs. human_inline_reviewer.

    Excludes all author inline replies and self-notes (`human_inline_owner_replies`) to verify
    whether H1-H4 verdicts hold on external-reviewer-only inline comments (`human_inline_reviewer`).
    Applies Holm-Bonferroni FWER correction (alpha = 0.05) across all m = 16 comment tests.
    """
    primary_col = "human_inline_total"
    ext_col = "human_inline_reviewer"
    missing = [c for c in (primary_col, ext_col, "human_inline_owner_replies") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) for external-reviewer sensitivity: {missing}")

    neg_all = df["has_negative_human_vote_ever"].astype(bool)
    div_all = df["has_divergent_human_vote_ever"].astype(bool)
    human_owner = df["owner_is_human_total"].astype(bool)
    ai_owner = df["owner_actor_category"] == "ai_agent"
    ci_owner = df["owner_actor_category"] == "ci_bot"
    human_df = df.loc[human_owner]
    bp_all = df["is_backport"].astype(bool)
    bp_hum = human_df["is_backport"].astype(bool)
    rec_hum = human_df["total_recheck_count"] >= 1
    ci_file_all = df["has_build_or_ci_file"].astype(bool)
    merged_all = df["merged"].astype(bool)

    # Tuple layout: (hid, desc, test_type, v1, eff1, mag1, v2, eff2, mag2, p_raw2, shift)
    specs: list[tuple[str, str, str, float, str, str, float, str, str, float, float]] = []

    def add_mwu(hid: str, desc: str, frame_a: pd.DataFrame, frame_b: pd.DataFrame) -> None:
        d1, m1, _, _ = cliffs_delta(frame_a[primary_col], frame_b[primary_col])
        d2, m2, _, p2 = cliffs_delta(frame_a[ext_col], frame_b[ext_col])
        specs.append((hid, desc, "MWU / Cliff's d", d1, f"d = {d1:+.3f}", m1, d2, f"d = {d2:+.3f}", m2, p2, d2 - d1))

    def add_rho(hid: str, desc: str, frame: pd.DataFrame, x_col: str) -> None:
        r1, _ = spearmanr(frame[x_col], frame[primary_col], nan_policy="omit")
        r2, p2 = spearmanr(frame[x_col], frame[ext_col], nan_policy="omit")
        r1_f, r2_f, p2_f = float(r1), float(r2), float(p2)
        eff1, mag1 = ("rho = n/a", "N/A") if np.isnan(r1_f) else (f"rho = {r1_f:+.3f}", _rho_magnitude(r1_f))
        eff2, mag2 = ("rho = n/a", "N/A") if np.isnan(r2_f) else (f"rho = {r2_f:+.3f}", _rho_magnitude(r2_f))
        shift = float("nan") if (np.isnan(r1_f) or np.isnan(r2_f)) else (r2_f - r1_f)
        specs.append((hid, desc, "Spearman rho", r1_f, eff1, mag1, r2_f, eff2, mag2, p2_f, shift))

    # H1
    add_mwu("H1a", "Neg Vote Ever vs. None (All)", df.loc[neg_all], df.loc[~neg_all])
    add_mwu("H1b", "Divergent (+ & -) vs. Non-Div (All)", df.loc[div_all], df.loc[~div_all])
    # H2
    add_rho("H2a", "Human Reviewers <-> Comments (All)", df, "num_human_reviewers")
    add_mwu("H2a", "2+ vs. 0-1 Human Reviewers (All)", df.loc[df["num_human_reviewers"] >= 2], df.loc[df["num_human_reviewers"] <= 1])
    add_mwu("H2b", "Human vs. AI Agent Owner", df.loc[human_owner], df.loc[ai_owner])
    add_mwu("H2b", "Human vs. CI Bot Owner", df.loc[human_owner], df.loc[ci_owner])
    # H3
    add_rho("H3a", "Patch Sets <-> Comments (All)", df, "num_patchsets")
    add_mwu("H3a", "2+ vs. 1 Patch Set (Human-Owned)", human_df.loc[human_df["num_patchsets"] >= 2], human_df.loc[human_df["num_patchsets"] == 1])
    add_rho("H3b", "Patch Churn <-> Comments (All)", df, "churn")
    add_rho("H3b", "Patch Churn <-> Comments (Human-Owned)", human_df, "churn")
    add_mwu("H3b", "Churn >100 vs. <=100 LOC (Human-Owned)", human_df.loc[human_df["churn"] > 100], human_df.loc[human_df["churn"] <= 100])
    # H4
    add_mwu("H4a", "Primary vs. Backport (All)", df.loc[~bp_all], df.loc[bp_all])
    add_mwu("H4a", "Primary vs. Backport (Human-Owned)", human_df.loc[~bp_hum], human_df.loc[bp_hum])
    add_mwu("H4b", "Recheck >=1 vs. 0 (Human-Owned)", human_df.loc[rec_hum], human_df.loc[~rec_hum])
    add_mwu("H4b", "Touches CI/Build File vs. None (All)", df.loc[ci_file_all], df.loc[~ci_file_all])
    add_mwu("H4c", "MERGED vs. ABANDONED (All)", df.loc[merged_all], df.loc[~merged_all])

    # Apply Holm-Bonferroni across finite p-values only; keep NaN for undefined constant-series correlations
    finite_idx = [idx for idx, s in enumerate(specs) if np.isfinite(s[9])]
    finite_adj = holm_bonferroni([specs[idx][9] for idx in finite_idx])
    adj_ps = [float("nan")] * len(specs)
    for idx, p_adj in zip(finite_idx, finite_adj):
        adj_ps[idx] = p_adj

    rows: list[dict[str, Any]] = []
    for (hid, desc, test_type, v1, eff1, mag1, v2, eff2, mag2, p_raw2, shift), p_adj2 in zip(specs, adj_ps):
        sig2 = "Yes" if (np.isfinite(p_adj2) and p_adj2 < 0.05) else "No"
        if sig2 == "No":
            outcome = "Not Sig."
        elif mag2 == "Negligible":
            outcome = "Sig. / Negligible"
        else:
            outcome = f"Supported ({mag2})"
        if "N/A" in (mag1, mag2):
            band_note = "N/A"
        elif (v1 * v2 < 0) and (mag1 != "Negligible" or mag2 != "Negligible"):
            band_note = f"Sign flip ({mag1} -> {mag2})"
        elif mag1 == mag2:
            band_note = f"Unchanged ({mag2})"
        else:
            band_note = f"Band step ({mag1} -> {mag2})"
        if np.isnan(shift):
            shift_str = "n/a"
        else:
            clean_shift = 0.0 if abs(shift) < 0.0005 else shift
            shift_str = f"{clean_shift:+.3f}"
        rows.append(
            {
                "ID": hid,
                "Test": desc,
                "Metric": test_type,
                "Primary (Total)": f"{eff1} ({mag1})",
                "Ext-Rev Only": f"{eff2} ({mag2})",
                "Shift": shift_str,
                "Raw p (Ext-Rev)": _fmt_p(p_raw2),
                "Holm p_adj": _fmt_p(p_adj2),
                "Sig (0.05)": sig2,
                "Outcome": outcome,
                "Stability": band_note,
            }
        )

    ext_sum = int(df[ext_col].sum())
    own_sum = int(df["human_inline_owner_replies"].sum())
    tot_sum = int(df[primary_col].sum())
    ext_pct = (100.0 * ext_sum / tot_sum) if tot_sum > 0 else 0.0
    n_sig = sum(1 for r in rows if r["Sig (0.05)"] == "Yes")
    print(
        f"\n=== 4th Sensitivity Check: External-Reviewer Inline Comments Only "
        f"(human_inline_reviewer, m = {len(rows)}, alpha = 0.05) ==="
    )
    print(
        f"Scope: {ext_sum:,} external-reviewer comments ({ext_pct:.1f}% of {tot_sum:,} total; "
        f"excluded {own_sum:,} author replies/self-notes) | "
        f"Zero-comment: {100.0 * (df[ext_col] == 0).mean():.1f}% | "
        f"Significant after Holm-Bonferroni: {n_sig}/{len(rows)}\n"
    )
    print(tabulate(rows, headers="keys", tablefmt="github", disable_numparse=True))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hypothesis tests for OpenDev Nov 2026 study.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--hypothesis",
        choices=["all", "h1", "h2", "h3", "h4", "master", "sensitivity"],
        default="all",
        help="Which hypothesis block to run (default: all).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df):,} patches from {args.data}")
    if args.hypothesis in ("all", "h1"):
        analyze_h1_pushback_and_divergence(df)
    if args.hypothesis in ("all", "h2"):
        analyze_h2_reviewers_and_actors(df)
    if args.hypothesis in ("all", "h3"):
        analyze_h3_size_and_iterations(df)
    if args.hypothesis in ("all", "h4"):
        analyze_h4_context_rechecks_and_outcome(df)
    if args.hypothesis in ("all", "master"):
        print_master_holm_summary(df)
    if args.hypothesis in ("all", "sensitivity"):
        analyze_external_reviewer_sensitivity(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
