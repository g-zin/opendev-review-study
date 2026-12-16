"""Tests for data conservation counts and reproducible C1-C6 case-study extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src import case_studies

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_CSV = REPO_ROOT / "data" / "patches_clean.csv"
REGISTRY_CSV = REPO_ROOT / "data" / "account_registry_nov2026.csv"
CLEAN_JSON_GZ = REPO_ROOT / "data" / "opendev_nov2026_clean.json.gz"


def test_conservation_counts_exact() -> None:
    """Verify exact November 2026 conservation totals across patches_clean.csv and account_registry."""
    df = pd.read_csv(PATCHES_CSV)
    reg = pd.read_csv(REGISTRY_CSV)

    assert len(df) == 4_202
    assert int((df["status"] == "MERGED").sum()) == 3_554
    assert int((df["status"] == "ABANDONED").sum()) == 648
    assert df["change_number"].nunique() == 4_202

    assert int(df["total_raw_messages"].sum()) == 64_633
    assert int(df["total_raw_inline_comments"].sum()) == 17_436
    assert int(df["human_inline_total"].sum()) == 13_906
    assert int(df["ai_agent_inline_total"].sum()) == 868
    assert int(df["total_inline_with_ai"].sum()) == 14_774

    assert len(reg) == 795
    bucket_counts = reg["bucket"].value_counts().to_dict()
    assert bucket_counts == {"human": 709, "ci_bot": 78, "human_ai_assisted": 5, "ai_agent": 3}


def test_case_studies_extract_all_six_in_hypothesis_order() -> None:
    """extract_all_cases returns C1-C6 ordered H1 -> H4 with verified metrics and verbatim quotes."""
    profiles = case_studies.extract_all_cases(CLEAN_JSON_GZ, PATCHES_CSV)
    assert [(p["case_id"], p["change_number"]) for p in profiles] == [
        ("C1", 1008081),
        ("C2", 994248),
        ("C3", 1002555),
        ("C4", 992210),
        ("C5", 1012810),
        ("C6", 1015205),
    ]

    by_id = {p["case_id"]: p for p in profiles}

    # C1 (#1008081): top divergent spec merge
    assert by_id["C1"]["human_inline_total"] == 393
    assert by_id["C1"]["status"] == "MERGED"
    assert len(by_id["C1"]["quotes"]) == 3

    # C2 (#994248): negative-only abandoned
    assert by_id["C2"]["human_inline_total"] == 64
    assert by_id["C2"]["status"] == "ABANDONED"
    assert by_id["C2"]["has_negative_human_vote_ever"] is True
    assert by_id["C2"]["has_divergent_human_vote_ever"] is False

    # C3 (#1002555): agent-to-agent offloading (exact 5x Archon Code-Review-1 on PS1-PS5)
    assert by_id["C3"]["human_inline_total"] == 0
    assert by_id["C3"]["ai_agent_inline_total"] == 10
    archon_neg_votes = [
        v for v in by_id["C3"]["vote_timeline"]
        if v["author"] == "Archon Spren" and "Code-Review-1" in v["event"]
    ]
    assert len(archon_neg_votes) == 5

    # C4 (#992210): hybrid human + LLM; C4-Q2 must anchor to Joan Gilabert (human)
    assert by_id["C4"]["human_inline_total"] == 22
    assert by_id["C4"]["ai_agent_inline_total"] == 16
    assert by_id["C4"]["quotes"][1]["author"] == "Joan Gilabert"
    assert by_id["C4"]["quotes"][1]["actor_category"] == "human"

    # C5 (#1012810): 0 external reviewer inline, 11 author inline incl. PS21 'reacheck' typo
    assert by_id["C5"]["human_inline_reviewer"] == 0
    assert by_id["C5"]["human_inline_owner_replies"] == 11
    assert by_id["C5"]["total_recheck_count"] == 20
    assert by_id["C5"]["quotes"][0]["text"] == "reacheck"
    assert by_id["C5"]["quotes"][0]["patch_set"] == 21

    # C6 (#1015205): clean zero-comment stable/2026.2 backport baseline
    assert by_id["C6"]["human_inline_total"] == 0
    assert by_id["C6"]["is_backport"] is True
    assert by_id["C6"]["num_patchsets"] == 1
    assert by_id["C6"]["churn"] == 196


def test_case_studies_invalid_filter_raises() -> None:
    """Filtering for a non-portfolio change ID raises ValueError cleanly."""
    with pytest.raises(ValueError):
        case_studies.extract_all_cases(CLEAN_JSON_GZ, PATCHES_CSV, case_filter={-999})
