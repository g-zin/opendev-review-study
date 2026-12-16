"""Generate approved REBELs Lab charts and verified summary statistics from data/patches_clean.csv.

Figure numbers are synced 1-to-1 in strict order of appearance:
- Figure 1 : figures/fig1_raw_vs_cleaned.png
- Figure 2 : figures/fig2_comment_distribution.png
- Figure 3 : figures/fig3_group_comparison.png
- Figure 4 : figures/fig4_relationship.png
- Figure 5 : figures/fig5_spearman_corr.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

try:
    from src.stats_utils import cliffs_delta_full, format_p_value
except ImportError:
    from stats_utils import cliffs_delta_full, format_p_value

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "patches_clean.csv"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

# REBELs Lab restrained, colorblind-safe palette
BLUE = "#3B7EA1"
DARK_BLUE = "#1F3B4D"
SOFT_BLUE = "#5C80BC"
CORAL = "#E07A5F"
TEAL = "#2A9D8F"
SLATE = "#6C757D"
LIGHT_GRAY = "#ADB5BD"
RED = "#D62828"

_FIG1_REQUIRED_COLS = (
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
)

_FIG3_REQUIRED_COLS = (
    "human_inline_total",
    "has_negative_human_vote_ever",
    "owner_is_human_total",
    "owner_actor_category",
    "is_backport",
    "status",
)

_FIG4_REQUIRED_COLS = (
    "human_inline_total",
    "num_human_reviewers",
    "num_patchsets",
    "churn",
)

_FIG5_FEATURE_MAP = {
    "human_inline_total": "Human Comments",
    "num_human_reviewers": "Human Reviewers",
    "num_patchsets": "Patch Sets",
    "review_duration_hours": "Duration (h)",
    "has_negative_human_vote_ever": "Neg Vote Ever",
    "churn": "Churn (LOC)",
    "files_changed": "Files Changed",
    "total_recheck_count": "Rechecks",
    "subject_len": "Subject Len",
    "is_backport": "Backport",
    "has_build_or_ci_file": "CI/Build File",
}

_SENSITIVITY_REQUIRED_COLS = (
    "human_inline_total",
    "human_ai_assisted_inline",
    "total_inline_with_ai",
)


def _apply_rebels_axes_style(ax: plt.Axes) -> None:
    """Apply clean REBELs Lab thin dark borders and subtle light-gray gridlines."""
    ax.grid(True, color="#E0E0E0", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(0.9)


def _require_valid_df(df: pd.DataFrame, required_cols: Sequence[str], caller: str) -> None:
    """Validate that df is a non-empty DataFrame containing all required columns."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{caller}: expected a pandas DataFrame.")
    if df.empty:
        raise ValueError(f"{caller}: input DataFrame is empty.")
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{caller}: missing required columns: {missing}")


def _validate_non_negative(series: pd.Series, col_name: str, caller: str) -> None:
    """Ensure all non-null values in a numeric series are >= 0."""
    vals = pd.to_numeric(series.dropna(), errors="raise")
    if (vals < 0).any():
        raise ValueError(f"{caller}: column '{col_name}' contains negative values.")


def _validate_positive(series: pd.Series, col_name: str, caller: str) -> None:
    """Ensure all non-null values in a numeric series are > 0."""
    vals = pd.to_numeric(series.dropna(), errors="raise")
    if (vals <= 0).any():
        raise ValueError(f"{caller}: column '{col_name}' must contain strictly positive values (> 0).")


def _format_p_value(p_val: float) -> str:
    """Format a p-value safely, returning 'p = n/a' for NaN."""
    return format_p_value(p_val, with_prefix=True, sci_digits=1)


def cliffs_delta(x: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> tuple[float, str, float]:
    """Return (cliffs_delta, lowercase_magnitude_label, two_sided_mwu_p) via shared stats_utils."""
    delta, mag, _u_stat, p_val = cliffs_delta_full(x, y)
    return delta, mag.lower(), p_val


def compute_fig1_breakdown(df: pd.DataFrame) -> dict[str, Any]:
    """Compute validated raw message and /comments inline breakdowns for Figure 1."""
    _require_valid_df(df, _FIG1_REQUIRED_COLS, "compute_fig1_breakdown")
    for col in _FIG1_REQUIRED_COLS:
        _validate_non_negative(df[col], col, "compute_fig1_breakdown")

    raw_msgs_total = int(df["total_raw_messages"].sum())
    m_human = int(df["human_review_msgs"].sum())
    m_ai = int(df["ai_agent_review_msgs"].sum())
    m_recheck = int(df["pure_recheck_msgs"].sum())
    m_ci = int(df["ci_bot_msgs"].sum())
    m_sys = raw_msgs_total - (m_human + m_ai + m_recheck + m_ci)
    if m_sys < 0:
        raise ValueError(
            "compute_fig1_breakdown: component message counts exceed total_raw_messages."
        )

    raw_inl_total = int(df["total_raw_inline_comments"].sum())
    i_human = int(df["human_inline_total"].sum())
    i_ai = int(df["ai_agent_inline_total"].sum())
    i_recheck = int(df["pure_trigger_inline_count"].sum())
    i_ci = int(df["ci_bot_inline_total"].sum())
    if i_human + i_ai + i_recheck + i_ci > raw_inl_total:
        raise ValueError(
            "compute_fig1_breakdown: component inline comment counts exceed total_raw_inline_comments."
        )

    left_items = [
        ("CI / Build Bots (ci_bot)", m_ci, SLATE),
        ("Gerrit System Events", m_sys, LIGHT_GRAY),
        ("Human Messages\n(votes & replies)", m_human, BLUE),
        ("Autonomous AI Agents", m_ai, TEAL),
        ("Pure Recheck / Triggers", m_recheck, CORAL),
    ]
    right_items = [
        ("Human Inline Comments\n(kept for analysis)", i_human, BLUE),
        ("Pure Recheck / Triggers\n(mostly /PATCHSET_LEVEL)", i_recheck, CORAL),
        ("Autonomous AI Agents\n(kept separately)", i_ai, TEAL),
        ("CI Bots (Zuul Inline)", i_ci, SLATE),
    ]

    automated_non_review = m_ci + m_sys + m_recheck
    automated_non_review_pct = (
        100.0 * automated_non_review / raw_msgs_total if raw_msgs_total > 0 else 0.0
    )

    return {
        "n_patches": int(len(df)),
        "total_raw_activity": raw_msgs_total + raw_inl_total,
        "raw_msgs_total": raw_msgs_total,
        "m_ci": m_ci,
        "m_sys": m_sys,
        "m_human": m_human,
        "m_ai": m_ai,
        "m_recheck": m_recheck,
        "automated_non_review_msgs": automated_non_review,
        "automated_non_review_pct": float(automated_non_review_pct),
        "raw_inl_total": raw_inl_total,
        "i_human": i_human,
        "i_recheck": i_recheck,
        "i_ai": i_ai,
        "i_ci": i_ci,
        "left_items": left_items,
        "right_items": right_items,
    }


def compute_distribution_stats(counts: pd.Series, high_threshold: int = 5) -> dict[str, Any]:
    """Compute validated distribution summary statistics for human inline comment counts."""
    if not isinstance(counts, pd.Series):
        counts = pd.Series(counts)
    s = pd.to_numeric(counts.dropna(), errors="raise")
    if s.empty:
        raise ValueError("compute_distribution_stats: counts series is empty after dropping NaNs.")
    if (s < 0).any():
        raise ValueError("compute_distribution_stats: counts must be non-negative.")
    if high_threshold < 0:
        raise ValueError("compute_distribution_stats: high_threshold must be non-negative.")

    n = int(len(s))
    zero_count = int((s == 0).sum())
    zero_pct = float(100.0 * (s == 0).mean())

    min_val = float(s.min())
    max_val = float(s.max())
    q1 = float(s.quantile(0.25))
    median = float(s.median())
    q3 = float(s.quantile(0.75))
    iqr = float(q3 - q1)
    p90 = float(s.quantile(0.90))
    p95 = float(s.quantile(0.95))
    p99 = float(s.quantile(0.99))
    mean = float(s.mean())

    std_raw = float(s.std(ddof=1)) if n > 1 else 0.0
    std = 0.0 if np.isnan(std_raw) else std_raw

    nunique = int(s.nunique())
    if n > 2 and nunique >= 2:
        skew_raw = float(s.skew())
        skew = 0.0 if np.isnan(skew_raw) else skew_raw
    else:
        skew = 0.0

    high_mask = s >= high_threshold
    high_count = int(high_mask.sum())
    high_pct = float(100.0 * high_mask.mean())
    total_comments = float(s.sum())
    high_comment_sum = float(s[high_mask].sum())
    high_comment_share_pct = (
        float(100.0 * high_comment_sum / total_comments) if total_comments > 0 else 0.0
    )

    overflow_30_count = int((s >= 30).sum())
    overflow_30_pct = float(100.0 * (s >= 30).mean())

    max_int = int(round(max_val)) if float(max_val).is_integer() else int(np.ceil(max_val))
    raw_ticks = sorted({t for t in (0, 1, 4, 9, 29, 99) if t < max_int} | {max_int})

    return {
        "n": n,
        "zero_count": zero_count,
        "zero_pct": zero_pct,
        "min": int(min_val) if min_val.is_integer() else min_val,
        "max": int(max_val) if max_val.is_integer() else max_val,
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "p90": p90,
        "p95": p95,
        "p99": p99,
        "mean": mean,
        "std": std,
        "skew": skew,
        "high_threshold": int(high_threshold),
        "high_count": high_count,
        "high_pct": high_pct,
        "total_comments": int(total_comments) if total_comments.is_integer() else total_comments,
        "high_comment_sum": int(high_comment_sum) if high_comment_sum.is_integer() else high_comment_sum,
        "high_comment_share_pct": high_comment_share_pct,
        "overflow_30_count": overflow_30_count,
        "overflow_30_pct": overflow_30_pct,
        "nunique": nunique,
        "raw_ticks": raw_ticks,
    }


def _build_fig3_panels(
    df: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame, list[str], list[str]]]:
    """Construct the four comparison subsets for Figure 3."""
    _require_valid_df(df, _FIG3_REQUIRED_COLS, "compute_group_comparisons")
    _validate_non_negative(df["human_inline_total"], "human_inline_total", "compute_group_comparisons")

    owner_human = df["owner_is_human_total"].fillna(False).astype(bool)
    owner_ai = df["owner_actor_category"] == "ai_agent"
    neg_vote = df["has_negative_human_vote_ever"].fillna(False).astype(bool)
    backport = df["is_backport"].fillna(False).astype(bool)

    return [
        (
            "(a) Negative Reviewer Vote Ever",
            df.assign(grp=np.where(neg_vote, "Negative Vote Ever", "No Negative Vote")),
            ["Negative Vote Ever", "No Negative Vote"],
            [CORAL, BLUE],
        ),
        (
            "(b) Patch Author: Human vs. AI Agent",
            df[owner_human | owner_ai].assign(
                grp=np.where(owner_human[owner_human | owner_ai], "Human Author", "AI Agent Author")
            ),
            ["Human Author", "AI Agent Author"],
            [BLUE, TEAL],
        ),
        (
            "(c) Target Branch: Primary vs. Backport",
            df.assign(grp=np.where(backport, "Backport / Stable", "Primary (master/main)")),
            ["Primary (master/main)", "Backport / Stable"],
            [BLUE, SLATE],
        ),
        (
            "(d) Final Review Outcome",
            df.assign(grp=df["status"]),
            ["MERGED", "ABANDONED"],
            [TEAL, CORAL],
        ),
    ]


def compute_group_comparisons(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute non-parametric Mann-Whitney U and Cliff's delta stats across Figure 3 panels."""
    panels = _build_fig3_panels(df)
    results: list[dict[str, Any]] = []

    for title, sub_df, order, _palette in panels:
        sub = sub_df.dropna(subset=["human_inline_total"]).copy()
        g_a = pd.to_numeric(sub.loc[sub["grp"] == order[0], "human_inline_total"], errors="raise")
        g_b = pd.to_numeric(sub.loc[sub["grp"] == order[1], "human_inline_total"], errors="raise")
        if g_a.empty or g_b.empty:
            raise ValueError(
                f"compute_group_comparisons: panel '{title}' has an empty group "
                f"(n_a={len(g_a)}, n_b={len(g_b)})."
            )

        delta, mag, p_val = cliffs_delta(g_a, g_b)
        results.append(
            {
                "title": title,
                "group_a": order[0],
                "group_b": order[1],
                "n_a": int(len(g_a)),
                "n_b": int(len(g_b)),
                "q1_a": float(g_a.quantile(0.25)),
                "q1_b": float(g_b.quantile(0.25)),
                "median_a": float(g_a.median()),
                "median_b": float(g_b.median()),
                "q3_a": float(g_a.quantile(0.75)),
                "q3_b": float(g_b.quantile(0.75)),
                "mean_a": float(g_a.mean()),
                "mean_b": float(g_b.mean()),
                "pct_high_a": float(100.0 * (g_a >= 5).mean()),
                "pct_high_b": float(100.0 * (g_b >= 5).mean()),
                "delta": float(delta),
                "magnitude": mag,
                "p_value": float(p_val),
                "p_text": _format_p_value(p_val),
            }
        )

    return results


def _fig4_specs() -> list[tuple[str, str, str, bool, float]]:
    return [
        (
            "num_human_reviewers",
            "(a) Human Reviewers",
            "Number of Human Reviewers (visual cap at P99.5)",
            False,
            0.18,
        ),
        (
            "num_patchsets",
            "(b) Patch Sets (Revisions)",
            r"$\log_{10}(\text{Patch Sets})$",
            True,
            0.025,
        ),
        (
            "churn",
            "(c) Patch Churn (LOC)",
            r"$\log_{10}(\text{Churn} + 1)$",
            True,
            0.0,
        ),
    ]


def compute_relationship_stats(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute validated Spearman rank correlations for Figure 4 bivariate panels."""
    _require_valid_df(df, _FIG4_REQUIRED_COLS, "compute_relationship_stats")
    _validate_non_negative(df["human_inline_total"], "human_inline_total", "compute_relationship_stats")
    _validate_non_negative(df["num_human_reviewers"], "num_human_reviewers", "compute_relationship_stats")
    _validate_non_negative(df["churn"], "churn", "compute_relationship_stats")
    _validate_positive(df["num_patchsets"], "num_patchsets", "compute_relationship_stats")

    y_col = "human_inline_total"
    results: list[dict[str, Any]] = []

    for x_col, title, xlabel, use_log_x, jitter in _fig4_specs():
        sub = df[[x_col, y_col]].dropna()
        if sub.empty:
            raise ValueError(
                f"compute_relationship_stats: no non-null rows for '{x_col}' vs '{y_col}'."
            )

        if len(sub) < 2 or sub[x_col].nunique() < 2 or sub[y_col].nunique() < 2:
            rho, p_val = float("nan"), float("nan")
        else:
            rho_raw, p_raw = spearmanr(sub[x_col], sub[y_col])
            rho = float(rho_raw)
            p_val = float(p_raw)

        results.append(
            {
                "x_col": x_col,
                "y_col": y_col,
                "title": title,
                "xlabel": xlabel,
                "use_log_x": use_log_x,
                "jitter": jitter,
                "n": int(len(sub)),
                "rho": rho,
                "p_value": p_val,
                "p_text": _format_p_value(p_val),
            }
        )

    return results


def _prepare_spearman_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare the 12-feature DataFrame for Spearman collinearity screening."""
    required_cols = tuple(_FIG5_FEATURE_MAP.keys()) + ("owner_actor_category",)
    _require_valid_df(df, required_cols, "compute_spearman_matrix")

    for col in (
        "human_inline_total",
        "num_human_reviewers",
        "churn",
        "files_changed",
        "review_duration_hours",
        "total_recheck_count",
        "subject_len",
    ):
        _validate_non_negative(df[col], col, "compute_spearman_matrix")
    _validate_positive(df["num_patchsets"], "num_patchsets", "compute_spearman_matrix")

    sub = df[list(_FIG5_FEATURE_MAP.keys())].copy()
    sub["AI Agent Owner"] = np.where(
        df["owner_actor_category"].notna(),
        df["owner_actor_category"] == "ai_agent",
        np.nan,
    )
    sub = sub.dropna().copy()
    if len(sub) < 2:
        raise ValueError(
            "compute_spearman_matrix: requires at least 2 complete rows after dropping NaNs."
        )

    for bcol in ("has_negative_human_vote_ever", "is_backport", "has_build_or_ci_file", "AI Agent Owner"):
        sub[bcol] = sub[bcol].astype(bool).astype(int)

    return sub.rename(columns=_FIG5_FEATURE_MAP)


def compute_spearman_matrix(
    df: pd.DataFrame,
    threshold: float = 0.70,
) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    """Compute the 12x12 Spearman rank correlation matrix and pairs with |rho| >= threshold."""
    sub = _prepare_spearman_frame(df)
    corr = sub.corr(method="spearman")

    collinear_pairs: list[tuple[str, str, float]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if not np.isnan(val) and abs(val) >= threshold:
                collinear_pairs.append((cols[i], cols[j], val))

    return corr, collinear_pairs


def compute_sensitivity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sensitivity comparison across Pure Human, HUMAN TOTAL, and Human + AI Agents."""
    _require_valid_df(df, _SENSITIVITY_REQUIRED_COLS, "compute_sensitivity_summary")
    for col in _SENSITIVITY_REQUIRED_COLS:
        _validate_non_negative(df[col], col, "compute_sensitivity_summary")

    human_total = pd.to_numeric(df["human_inline_total"], errors="raise")
    human_ai_assisted = pd.to_numeric(df["human_ai_assisted_inline"], errors="raise")
    with_ai = pd.to_numeric(df["total_inline_with_ai"], errors="raise")
    pure_human = human_total - human_ai_assisted

    if (pure_human < 0).any():
        raise ValueError(
            "compute_sensitivity_summary: human_ai_assisted_inline exceeds human_inline_total."
        )

    definitions = [
        ("Pure Human (excl. human_ai_assisted & ai_agent)", pure_human),
        ("HUMAN TOTAL (human + human_ai_assisted — Primary Metric)", human_total),
        ("Human + Autonomous AI Agents (total_inline_with_ai)", with_ai),
    ]

    rows: list[dict[str, Any]] = []
    for label, series in definitions:
        s = series.dropna()
        if s.empty:
            raise ValueError(f"compute_sensitivity_summary: series for '{label}' is empty.")
        pos = s[s > 0]
        median_ge1 = float(pos.median()) if not pos.empty else 0.0
        rows.append(
            {
                "Definition": label,
                "Total Inline": int(s.sum()),
                "% Patches >= 1": round(100.0 * float((s > 0).mean()), 2),
                "% Patches >= 5": round(100.0 * float((s >= 5).mean()), 2),
                "Median (>= 1)": median_ge1,
                "Mean (all)": round(float(s.mean()), 2),
            }
        )

    return pd.DataFrame(rows)


def plot_fig1_raw_vs_cleaned(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 1: Dual horizontal bar breakdown of raw Gerrit messages vs. /comments."""
    breakdown = compute_fig1_breakdown(df)
    raw_msgs_total = breakdown["raw_msgs_total"]
    raw_inl_total = breakdown["raw_inl_total"]
    left_items = breakdown["left_items"]
    right_items = breakdown["right_items"]

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3))

    def _draw_hbar(
        ax: plt.Axes,
        items: list[tuple[str, int, str]],
        total: int,
        title: str,
        xlabel: str,
        x_pad_mult: float,
    ) -> None:
        labels = [x[0] for x in items]
        vals = [x[1] for x in items]
        colors = [x[2] for x in items]
        y_pos = np.arange(len(items))

        ax.barh(y_pos, vals, height=0.58, color=colors, edgecolor="#222222", linewidth=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()

        max_v = max(vals) if vals else 0
        if max_v <= 0:
            offset = 0.025
            ax.set_xlim(0, 1.0)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
        else:
            offset = max_v * 0.025
            ax.set_xlim(0, max_v * x_pad_mult)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

        for y, v in zip(y_pos, vals):
            pct = (100.0 * v / total) if total > 0 else 0.0
            ax.text(v + offset, y, f"{v:,} ({pct:.1f}%)", va="center", ha="left", fontsize=9.2, color="#111111")

        ax.set_xlabel(xlabel)
        ax.set_title(title)
        _apply_rebels_axes_style(ax)
        ax.grid(False, axis="y")

    _draw_hbar(
        axes[0],
        left_items,
        raw_msgs_total,
        title=f"(a) Raw Gerrit Change-Log Messages (N = {raw_msgs_total:,})",
        xlabel="Number of Messages",
        x_pad_mult=1.38,
    )
    _draw_hbar(
        axes[1],
        right_items,
        raw_inl_total,
        title=f"(b) Raw Gerrit /comments Endpoint (N = {raw_inl_total:,})",
        xlabel="Number of Inline Comments",
        x_pad_mult=1.48,
    )

    out_path = out_dir / "fig1_raw_vs_cleaned.png"
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 1] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def plot_fig2_comment_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 2: Dual-panel distribution of substantive human inline comments."""
    _require_valid_df(df, ("human_inline_total",), "plot_fig2_comment_distribution")
    high_threshold = 5
    cap_x = 30
    stats = compute_distribution_stats(df["human_inline_total"], high_threshold=high_threshold)

    counts = pd.to_numeric(df["human_inline_total"].dropna(), errors="raise")
    median_val = stats["median"]
    mean_val = stats["mean"]
    p90_val = stats["p90"]
    pct_zero = stats["zero_pct"]
    pct_high = stats["high_pct"]

    print(
        f"  N={stats['n']:,} | Zero={stats['zero_count']:,} ({pct_zero:.1f}%) | "
        f"Q1={stats['q1']:.0f}, Med={median_val:.0f}, Mean={mean_val:.2f}, "
        f"Std={stats['std']:.2f}, Skew={stats['skew']:.2f}, "
        f"Q3={stats['q3']:.0f}, IQR={stats['iqr']:.0f}, "
        f"P90={p90_val:.1f}, P95={stats['p95']:.1f}, Max={int(round(stats['max']))} | "
        f">={high_threshold}: {stats['high_count']:,} ({pct_high:.1f}%) -> "
        f"{stats['high_comment_share_pct']:.1f}% of all comments"
    )

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel (a): Linear proportion histogram with 30+ overflow bin
    plot_vals = counts.clip(upper=cap_x)
    sns.histplot(
        plot_vals,
        stat="proportion",
        discrete=True,
        color=BLUE,
        edgecolor=DARK_BLUE,
        alpha=0.85,
        ax=axes[0],
    )
    axes[0].axvline(
        median_val, color=RED, linestyle="--", linewidth=1.5,
        label=f"Median ({median_val:.0f})",
    )
    axes[0].axvline(
        mean_val, color=TEAL, linestyle=":", linewidth=1.6,
        label=f"Mean ({mean_val:.2f})",
    )
    axes[0].axvline(
        high_threshold, color=CORAL, linestyle="-.", linewidth=1.5,
        label=rf"High threshold $\geq$ {high_threshold} ({pct_high:.1f}%)",
    )
    axes[0].axvline(
        p90_val, color=SLATE, linestyle="--", linewidth=1.2,
        label=f"P90 ({p90_val:.1f})",
    )

    xticks = [0, 5, 10, 15, 20, 25, cap_x]
    axes[0].set_xticks(xticks)
    axes[0].set_xticklabels([str(x) if x < cap_x else f"{cap_x}+" for x in xticks])
    axes[0].set_xlim(-0.8, cap_x + 0.8)
    axes[0].set_xlabel("Human Substantive Inline Comments per Change (count; capped at 30+)")
    axes[0].set_ylabel("Proportion of Changes")
    axes[0].set_title(f"(a) Linear Distribution (N = {stats['n']:,}, {pct_zero:.1f}% zero)")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.8, loc="upper right")

    # Panel (b): Log-transformed distribution log10(comments + 1)
    log_vals = np.log10(counts + 1)
    sns.histplot(
        log_vals,
        bins=25,
        stat="proportion",
        kde=stats["nunique"] >= 2,
        color=SOFT_BLUE,
        edgecolor="#222222",
        alpha=0.75,
        ax=axes[1],
    )
    axes[1].axvline(
        np.log10(high_threshold + 1), color=CORAL, linestyle="-.", linewidth=1.5,
        label=rf"$\geq$ {high_threshold} comments ($\log_{{10}}$={np.log10(high_threshold + 1):.2f})",
    )
    axes[1].axvline(
        np.log10(p90_val + 1), color=SLATE, linestyle="--", linewidth=1.2,
        label=rf"P90 = {p90_val:.1f} ($\log_{{10}}$={np.log10(p90_val + 1):.2f})",
    )
    raw_ticks = stats["raw_ticks"]
    axes[1].set_xticks([np.log10(t + 1) for t in raw_ticks])
    axes[1].set_xticklabels([f"{np.log10(t + 1):.1f}\n({t})" for t in raw_ticks], fontsize=8.5)
    axes[1].set_xlabel(r"$\log_{10}(\text{Comments} + 1)$  [raw count in parentheses]")
    axes[1].set_ylabel("Proportion of Changes")
    axes[1].set_title(f"(b) Log-Transformed Distribution (max = {int(round(stats['max']))})")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.8, loc="upper right")

    for ax in axes:
        _apply_rebels_axes_style(ax)

    out_path = out_dir / "fig2_comment_distribution.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 2] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def plot_fig3_group_comparison(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 3: 2x2 horizontal log-scale violin+box comparisons."""
    panels = _build_fig3_panels(df)
    stats_list = compute_group_comparisons(df)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.2))

    for ax, (title, sub_df, order, palette), stat in zip(axes.flat, panels, stats_list):
        sub = sub_df.dropna(subset=["human_inline_total"]).copy()
        sub["plot_x"] = pd.to_numeric(sub["human_inline_total"], errors="raise") + 1.0

        delta = stat["delta"]
        mag = stat["magnitude"]
        p_txt = stat["p_text"]

        print(
            f"  {title}: {order[0]} (n={stat['n_a']:,}, med={stat['median_a']:.1f}, "
            f"mean={stat['mean_a']:.2f}, >=5={stat['pct_high_a']:.1f}%) "
            f"vs {order[1]} (n={stat['n_b']:,}, med={stat['median_b']:.1f}, "
            f"mean={stat['mean_b']:.2f}, >=5={stat['pct_high_b']:.1f}%) | "
            f"MWU {p_txt} | Cliff's d = {delta:+.3f} ({mag})"
        )

        sns.violinplot(
            data=sub, y="grp", x="plot_x", hue="grp", order=order, hue_order=order,
            palette=dict(zip(order, palette)), inner=None, cut=0, alpha=0.35, linewidth=0.8,
            log_scale=True, legend=False, ax=ax,
        )
        sns.boxplot(
            data=sub, y="grp", x="plot_x", order=order,
            width=0.25, showfliers=False, log_scale=True,
            boxprops={"facecolor": "white", "edgecolor": "#222222", "zorder": 3},
            medianprops={"color": RED, "linewidth": 1.8, "zorder": 4},
            whiskerprops={"color": "#222222"}, capprops={"color": "#222222"},
            ax=ax,
        )

        max_plot_x = float(sub["plot_x"].max())
        ax.set_yticks([0, 1])
        ax.set_yticklabels([f"{order[0]}\n(n={stat['n_a']:,})", f"{order[1]}\n(n={stat['n_b']:,})"])
        ax.set_xlim(0.75, max(700.0, max_plot_x * 1.3))
        ax.set_xticks([1, 2, 6, 11, 51, 201])
        ax.set_xticklabels(["0", "1", "5", "10", "50", "200"])
        ax.set_xlabel("Human Substantive Inline Comments (log scale, x + 1)")
        ax.set_ylabel("")
        ax.set_title(title)
        ax.text(
            0.97, 0.06,
            rf"MWU {p_txt}" + "\n" + rf"Cliff's $\delta$ = {delta:+.3f} ({mag})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#888888", "alpha": 0.92},
        )
        _apply_rebels_axes_style(ax)

    out_path = out_dir / "fig3_group_comparison.png"
    fig.tight_layout(w_pad=2.0, h_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 3] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def plot_fig4_relationship(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 4: 1x3 bivariate scatter + 95% CI trend & Spearman's rho."""
    stats_list = compute_relationship_stats(df)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    rng = np.random.default_rng(42)

    for ax, stat in zip(axes, stats_list):
        x_col = stat["x_col"]
        y_col = stat["y_col"]
        title = stat["title"]
        xlabel = stat["xlabel"]
        use_log_x = stat["use_log_x"]
        jitter = stat["jitter"]
        rho = stat["rho"]
        p_txt = stat["p_text"]

        rho_chart = "n/a" if np.isnan(rho) else f"{rho:+.2f}"
        rho_full = "n/a" if np.isnan(rho) else f"{rho:+.4f}"
        print(f"  {title:30s} | N={stat['n']:,} | Spearman rho = {rho_full} (chart: {rho_chart}, {p_txt})")

        sub = df[[x_col, y_col]].dropna()
        if use_log_x:
            x_plot = np.log10(sub[x_col] + (0.0 if x_col == "num_patchsets" else 1.0))
        else:
            x_plot = sub[x_col].clip(upper=sub[x_col].quantile(0.995))

        y_plot = np.log10(sub[y_col] + 1.0)
        x_vals = np.asarray(x_plot, dtype=float)
        y_vals = np.asarray(y_plot, dtype=float)
        x_jittered = x_vals + rng.uniform(-jitter, jitter, size=len(x_vals)) if jitter > 0 else x_vals

        ax.scatter(
            x_jittered,
            y_vals,
            alpha=0.22,
            s=16,
            color=BLUE,
            edgecolors="none",
        )
        sns.regplot(
            x=x_vals,
            y=y_vals,
            scatter=False,
            seed=42,
            line_kws={"color": RED, "linewidth": 1.8},
            ax=ax,
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\log_{10}(\text{Human Comments} + 1)$" if ax is axes[0] else "")
        ax.set_title(title)
        ax.text(
            0.04, 0.94,
            rf"Spearman's $\rho$ = {rho_chart}" + f"\n({p_txt})",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#888888", "alpha": 0.92},
        )
        _apply_rebels_axes_style(ax)

    out_path = out_dir / "fig4_relationship.png"
    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 4] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def plot_fig5_spearman_corr(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 5: Lower-triangle Spearman rank correlation heatmap."""
    sub = _prepare_spearman_frame(df)
    corr, collinear_pairs = compute_spearman_matrix(df, threshold=0.70)

    for col_a, col_b, val in collinear_pairs:
        print(f"  Collinear (|rho| >= 0.70): {col_a} <-> {col_b}: rho = {val:+.3f}")

    sns.set_theme(style="white", context="paper", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        linecolor="#E0E0E0",
        cbar_kws={"label": r"Spearman's $\rho$", "shrink": 0.82},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(f"Spearman Rank Correlations Among Studied Metrics (N = {len(sub):,})")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)

    out_path = out_dir / "fig5_spearman_corr.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 5] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate approved REBELs Lab charts.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df):,} patches from {args.data}")
    plot_fig1_raw_vs_cleaned(df, args.out_dir)
    plot_fig2_comment_distribution(df, args.out_dir)
    plot_fig3_group_comparison(df, args.out_dir)
    plot_fig4_relationship(df, args.out_dir)
    plot_fig5_spearman_corr(df, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
