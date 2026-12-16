"""Clean and classify the raw OpenDev November 2026 Gerrit dataset.

Loads `data/opendev_nov2026_raw.json.gz`, runs the 4-layer rule-based actor/message filter
from `account_rules.py`, separates code-file inline comments from `/PATCHSET_LEVEL`
and `/COMMIT_MSG`, exports:
  - `data/account_registry_nov2026.csv` (with message-level `msgs_as_*` and `inline_as_*` columns)
  - `data/opendev_nov2026_clean.json.gz`
  - `data/patches_clean.csv` (flat, pandas-ready per-patch table derived from the clean dataset)
and prints the compact 5-row Layer 4 summary table.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

from tabulate import tabulate

# Support both `python src/clean_data.py` and `python -m src.clean_data`
if __package__:
    from .account_rules import classify_dataset, parse_gerrit_ts
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from account_rules import classify_dataset, parse_gerrit_ts

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = REPO_ROOT / "data" / "opendev_nov2026_raw.json.gz"
DEFAULT_CLEAN_OUTPUT_PATH = REPO_ROOT / "data" / "opendev_nov2026_clean.json.gz"
DEFAULT_REGISTRY_CSV_PATH = REPO_ROOT / "data" / "account_registry_nov2026.csv"
DEFAULT_PATCHES_CSV_PATH = REPO_ROOT / "data" / "patches_clean.csv"

HISTORICAL_CR_VOTE_RE = re.compile(r"Code-Review([+-][12])\b")

BUILD_OR_CI_FILE_RE = re.compile(
    r"(?:^|/)(?:"
    r"\.?zuul\.ya?ml|zuul\.d/.*|"
    r"\.github/workflows/.*|\.gitlab-ci\.ya?ml|\.travis\.ya?ml|Jenkinsfile(?:\.[^/]+)?|"
    r"tox\.ini|noxfile\.py|setup\.py|setup\.cfg|pyproject\.toml|"
    r"(?:test-|doc-)?requirements\.txt|(?:lower|upper)-constraints\.txt|bindep\.txt|"
    r"Makefile|CMakeLists\.txt|Dockerfile(?:\.[^/]+)?|Containerfile(?:\.[^/]+)?|"
    r"build\.gradle(?:\.kts)?|pom\.xml|package\.json|Cargo\.toml|go\.mod|"
    r"charmcraft\.yaml|rockcraft\.yaml|debian/(?:rules|control)|"
    r"[^/]+\.spec"
    r")$",
    re.IGNORECASE,
)

REGISTRY_COLUMNS = [
    "account_id",
    "username",
    "name",
    "display_name",
    "email",
    "status",
    "bucket",
    "bucket_reason",
    "is_dual_use_ci",
    "owned_changes",
    "messages",
    "msgs_as_human",
    "msgs_as_human_ai_assisted",
    "msgs_as_ai_agent",
    "msgs_as_ci_bot",
    "inline_comments",
    "inline_as_human",
    "inline_as_human_ai_assisted",
    "inline_as_ai_agent",
    "inline_as_ci_bot",
    "ci_tagged_msgs",
    "ci_buildlog_msgs",
    "ai_assisted_msgs",
    "ai_assisted_inline",
    "active_utc_hours",
    "distinct_projects",
    "median_latency_sec",
    "layer1_flags",
    "layer2_flags",
    "layer3_flags",
]

PATCH_COLUMNS = [
    "change_number",
    "project",
    "org",
    "branch",
    "is_stable_branch",
    "is_backport",
    "is_revert",
    "status",
    "merged",
    "owner_id",
    "owner_username",
    "owner_name",
    "owner_actor_category",
    "owner_is_human_total",
    "created_utc",
    "closed_utc",
    "updated_utc",
    "review_duration_hours",
    "first_human_review_hours",
    "first_ai_agent_review_hours",
    "subject_len",
    "insertions",
    "deletions",
    "churn",
    "files_changed",
    "has_build_or_ci_file",
    "num_patchsets",
    "was_wip",
    "total_raw_messages",
    "human_review_msgs",
    "human_ai_assisted_msgs",
    "ai_agent_review_msgs",
    "ci_bot_msgs",
    "pure_recheck_msgs",
    "pure_trigger_inline_count",
    "total_recheck_count",
    "num_human_reviewers",
    "num_ai_agent_reviewers",
    "has_ai_agent_review",
    "has_human_ai_assisted_review",
    "max_code_review_vote",
    "min_code_review_vote",
    "has_negative_human_vote_ever",
    "has_divergent_human_vote_ever",
    "total_raw_inline_comments",
    "human_inline_total",
    "human_inline_code",
    "human_inline_patchset",
    "human_inline_commit_msg",
    "human_inline_other",
    "human_inline_reviewer",
    "human_inline_owner_replies",
    "human_ai_assisted_inline",
    "ai_agent_inline_total",
    "ai_agent_inline_code",
    "ai_agent_inline_patchset",
    "ai_agent_inline_commit_msg",
    "ci_bot_inline_total",
    "total_inline_with_ai",
    "unresolved_comment_count",
    "human_inline_median_len",
    "ai_agent_inline_median_len",
]


def load_changes_gz(path: Path) -> list[dict[str, Any]]:
    """Load changes list from a raw or clean gzipped JSON dataset."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "changes" in data:
        return data["changes"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected JSON root type in {path}: {type(data).__name__}")


def load_account_buckets_from_csv(path: Path) -> dict[int, str]:
    """Load account_id -> bucket mapping from an existing account_registry_nov2026.csv."""
    buckets: dict[int, str] = {}
    if not path.exists():
        return buckets
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("account_id"):
                buckets[int(row["account_id"])] = row.get("bucket") or "human"
    return buckets


def _extract_close_dt(change: dict[str, Any]) -> datetime | None:
    """Return authoritative UTC close datetime (submitted for MERGED, last abandon tag for ABANDONED)."""
    if change.get("status") == "MERGED":
        return parse_gerrit_ts(change.get("submitted"))
    abandon_dts = [
        dt
        for m in change.get("messages") or []
        if m.get("tag") == "autogenerated:gerrit:abandon"
        and (dt := parse_gerrit_ts(m.get("date"))) is not None
    ]
    return max(abandon_dts) if abandon_dts else parse_gerrit_ts(change.get("updated"))


def _hours_between(start: datetime | None, end: datetime | None) -> float | None:
    """Return non-negative elapsed hours rounded to 4 decimals, or None if unavailable."""
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start).total_seconds() / 3600.0), 4)


def _is_build_or_ci_path(file_path: str) -> bool:
    """Return True if a changed file path is a CI, build, or packaging config file."""
    if file_path.startswith("/"):
        return False
    return bool(BUILD_OR_CI_FILE_RE.search(file_path))


def build_patch_rows(
    annotated_changes: list[dict[str, Any]],
    account_buckets: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Build flat, pandas-ready per-patch feature rows from annotated clean changes."""
    buckets_by_id = account_buckets or {}
    proj_cid_counts = Counter((c.get("project"), c.get("change_id")) for c in annotated_changes)
    rows: list[dict[str, Any]] = []

    for c in annotated_changes:
        proj = c.get("project") or ""
        branch = c.get("branch") or ""
        status = c.get("status") or ""
        owner = c.get("owner") or {}
        owner_id = owner.get("_account_id")
        owner_cat = c.get("owner_actor_category") or "human"

        created_dt = parse_gerrit_ts(c.get("created"))
        closed_dt = _extract_close_dt(c)
        updated_dt = parse_gerrit_ts(c.get("updated"))

        insertions = int(c.get("insertions") or 0)
        deletions = int(c.get("deletions") or 0)
        cur_rev = (c.get("revisions") or {}).get(c.get("current_revision") or "", {})
        rev_files = cur_rev.get("files") or {}
        code_paths = [fp for fp in rev_files if not fp.startswith("/")]
        files_changed = len(code_paths)
        has_build_or_ci_file = any(_is_build_or_ci_path(fp) for fp in code_paths)
        num_patchsets = int(c.get("current_revision_number") or len(c.get("revisions") or {}) or 0)

        subject_len = len((c.get("subject") or "").strip())

        # Messages aggregation
        all_msgs = c.get("messages") or []
        total_raw_messages = len(all_msgs)
        human_review_msgs = 0
        human_ai_assisted_msgs = 0
        ai_agent_review_msgs = 0
        ci_bot_msgs = 0
        pure_recheck_msgs = 0
        was_wip = bool(c.get("work_in_progress"))

        human_reviewer_ids: set[int] = set()
        ai_agent_reviewer_ids: set[int] = set()
        first_human_dt: datetime | None = None
        first_ai_dt: datetime | None = None
        has_human_ai_assisted_review = False
        historical_human_reviewer_cr_votes: list[int] = []

        for m in all_msgs:
            tag = m.get("tag") or ""
            if tag in ("autogenerated:gerrit:newWipPatchSet", "autogenerated:gerrit:setWorkInProgress"):
                was_wip = True
            if m.get("is_gerrit_system"):
                continue
            if m.get("is_pure_recheck"):
                pure_recheck_msgs += 1
                continue

            cat = m.get("actor_category") or "human"
            aid = (m.get("author") or {}).get("_account_id")
            is_reviewer = aid is not None and (owner_id is None or int(aid) != int(owner_id))
            mdt = parse_gerrit_ts(m.get("date"))
            is_pre_close = mdt is not None and (closed_dt is None or mdt <= closed_dt)

            if cat in ("human", "human_ai_assisted"):
                human_review_msgs += 1
                if m.get("is_ai_assisted"):
                    human_ai_assisted_msgs += 1
                    if is_reviewer:
                        has_human_ai_assisted_review = True
                if is_reviewer:
                    # Parse historical non-owner human Code-Review votes from Gerrit message header line 1
                    raw_text = m.get("message") or ""
                    first_line = raw_text.splitlines()[0] if raw_text else ""
                    for v_str in HISTORICAL_CR_VOTE_RE.findall(first_line):
                        historical_human_reviewer_cr_votes.append(int(v_str))

                    human_reviewer_ids.add(int(aid))
                    if is_pre_close and (first_human_dt is None or mdt < first_human_dt):
                        first_human_dt = mdt
            elif cat == "ai_agent":
                ai_agent_review_msgs += 1
                if is_reviewer:
                    ai_agent_reviewer_ids.add(int(aid))
                    if is_pre_close and (first_ai_dt is None or mdt < first_ai_dt):
                        first_ai_dt = mdt
            elif cat == "ci_bot":
                ci_bot_msgs += 1

        # Inline comments aggregation (reads `inline_comments` once so nothing is double-counted)
        total_raw_inline_comments = 0
        pure_trigger_inline_count = 0
        human_inline_total = 0
        human_inline_code = 0
        human_inline_patchset = 0
        human_inline_commit_msg = 0
        human_inline_other = 0
        human_inline_reviewer = 0
        human_inline_owner_replies = 0
        human_ai_assisted_inline = 0
        ai_agent_inline_total = 0
        ai_agent_inline_code = 0
        ai_agent_inline_patchset = 0
        ai_agent_inline_commit_msg = 0
        ci_bot_inline_total = 0
        human_inline_lens: list[int] = []
        ai_agent_inline_lens: list[int] = []

        for clist in (c.get("inline_comments") or {}).values():
            if not isinstance(clist, list):
                continue
            for cm in clist:
                total_raw_inline_comments += 1
                if cm.get("is_pure_recheck"):
                    pure_trigger_inline_count += 1
                    continue

                cat = cm.get("actor_category") or "human"
                target = cm.get("comment_target") or "code_file"
                aid = (cm.get("author") or {}).get("_account_id")
                is_owner = aid is not None and owner_id is not None and int(aid) == int(owner_id)
                is_reviewer = aid is not None and not is_owner
                cdt = parse_gerrit_ts(cm.get("updated"))
                is_pre_close = cdt is not None and (closed_dt is None or cdt <= closed_dt)
                clen = len((cm.get("message") or "").strip())

                if cat in ("human", "human_ai_assisted"):
                    human_inline_total += 1
                    human_inline_lens.append(clen)
                    if target == "code_file":
                        human_inline_code += 1
                    elif target == "patchset_level":
                        human_inline_patchset += 1
                    elif target == "commit_msg":
                        human_inline_commit_msg += 1
                    else:
                        human_inline_other += 1
                    if is_owner:
                        human_inline_owner_replies += 1
                    elif is_reviewer:
                        human_inline_reviewer += 1
                        human_reviewer_ids.add(int(aid))
                        if is_pre_close and (first_human_dt is None or cdt < first_human_dt):
                            first_human_dt = cdt
                    if cm.get("is_ai_assisted"):
                        human_ai_assisted_inline += 1
                        if is_reviewer:
                            has_human_ai_assisted_review = True
                elif cat == "ai_agent":
                    ai_agent_inline_total += 1
                    ai_agent_inline_lens.append(clen)
                    if target == "code_file":
                        ai_agent_inline_code += 1
                    elif target == "patchset_level":
                        ai_agent_inline_patchset += 1
                    elif target == "commit_msg":
                        ai_agent_inline_commit_msg += 1
                    if is_reviewer:
                        ai_agent_reviewer_ids.add(int(aid))
                        if is_pre_close and (first_ai_dt is None or cdt < first_ai_dt):
                            first_ai_dt = cdt
                elif cat == "ci_bot":
                    ci_bot_inline_total += 1

        # Current Code-Review votes filtered strictly to human (`human` + `human_ai_assisted`) voters
        human_current_cr_votes: list[int] = []
        human_current_reviewer_cr_votes: list[int] = []
        for v in ((c.get("labels") or {}).get("Code-Review") or {}).get("all") or []:
            val = v.get("value")
            vid = v.get("_account_id")
            if val in (None, 0):
                continue
            v_bucket = buckets_by_id.get(int(vid), "human") if vid is not None else "human"
            if v_bucket in ("human", "human_ai_assisted"):
                human_current_cr_votes.append(int(val))
                if vid is not None and (owner_id is None or int(vid) != int(owner_id)):
                    human_current_reviewer_cr_votes.append(int(val))

        # Historical + current non-owner human reviewer votes (excludes author self-votes)
        all_human_reviewer_cr_votes = historical_human_reviewer_cr_votes + human_current_reviewer_cr_votes
        has_negative_human_vote_ever = any(v < 0 for v in all_human_reviewer_cr_votes)
        has_positive_human_vote_ever = any(v > 0 for v in all_human_reviewer_cr_votes)
        has_divergent_human_vote_ever = has_negative_human_vote_ever and has_positive_human_vote_ever

        is_primary_branch = branch in ("master", "main")
        is_backport = bool(
            c.get("cherry_pick_of_change")
            or branch.startswith(("stable/", "unmaintained/"))
            or (not is_primary_branch and proj_cid_counts[(proj, c.get("change_id"))] > 1)
        )

        rows.append(
            {
                "change_number": int(c["_number"]),
                "project": proj,
                "org": proj.split("/", 1)[0] if "/" in proj else proj,
                "branch": branch,
                "is_stable_branch": branch.startswith(("stable/", "unmaintained/")),
                "is_backport": is_backport,
                "is_revert": bool(c.get("revert_of")),
                "status": status,
                "merged": 1 if status == "MERGED" else 0,
                "owner_id": int(owner_id) if owner_id is not None else "",
                "owner_username": owner.get("username") or "",
                "owner_name": owner.get("name") or "",
                "owner_actor_category": owner_cat,
                "owner_is_human_total": owner_cat in ("human", "human_ai_assisted"),
                "created_utc": created_dt.isoformat() if created_dt else "",
                "closed_utc": closed_dt.isoformat() if closed_dt else "",
                "updated_utc": updated_dt.isoformat() if updated_dt else "",
                "review_duration_hours": _hours_between(created_dt, closed_dt) if created_dt and closed_dt else "",
                "first_human_review_hours": _hours_between(created_dt, first_human_dt) if first_human_dt else "",
                "first_ai_agent_review_hours": _hours_between(created_dt, first_ai_dt) if first_ai_dt else "",
                "subject_len": subject_len,
                "insertions": insertions,
                "deletions": deletions,
                "churn": insertions + deletions,
                "files_changed": files_changed,
                "has_build_or_ci_file": has_build_or_ci_file,
                "num_patchsets": num_patchsets,
                "was_wip": was_wip,
                "total_raw_messages": total_raw_messages,
                "human_review_msgs": human_review_msgs,
                "human_ai_assisted_msgs": human_ai_assisted_msgs,
                "ai_agent_review_msgs": ai_agent_review_msgs,
                "ci_bot_msgs": ci_bot_msgs,
                "pure_recheck_msgs": pure_recheck_msgs,
                "pure_trigger_inline_count": pure_trigger_inline_count,
                "total_recheck_count": pure_recheck_msgs + pure_trigger_inline_count,
                "num_human_reviewers": len(human_reviewer_ids),
                "num_ai_agent_reviewers": len(ai_agent_reviewer_ids),
                "has_ai_agent_review": len(ai_agent_reviewer_ids) > 0,
                "has_human_ai_assisted_review": has_human_ai_assisted_review,
                "max_code_review_vote": max(human_current_cr_votes) if human_current_cr_votes else "",
                "min_code_review_vote": min(human_current_cr_votes) if human_current_cr_votes else "",
                "has_negative_human_vote_ever": has_negative_human_vote_ever,
                "has_divergent_human_vote_ever": has_divergent_human_vote_ever,
                "total_raw_inline_comments": total_raw_inline_comments,
                "human_inline_total": human_inline_total,
                "human_inline_code": human_inline_code,
                "human_inline_patchset": human_inline_patchset,
                "human_inline_commit_msg": human_inline_commit_msg,
                "human_inline_other": human_inline_other,
                "human_inline_reviewer": human_inline_reviewer,
                "human_inline_owner_replies": human_inline_owner_replies,
                "human_ai_assisted_inline": human_ai_assisted_inline,
                "ai_agent_inline_total": ai_agent_inline_total,
                "ai_agent_inline_code": ai_agent_inline_code,
                "ai_agent_inline_patchset": ai_agent_inline_patchset,
                "ai_agent_inline_commit_msg": ai_agent_inline_commit_msg,
                "ci_bot_inline_total": ci_bot_inline_total,
                "total_inline_with_ai": human_inline_total + ai_agent_inline_total,
                "unresolved_comment_count": int(c.get("unresolved_comment_count") or 0),
                "human_inline_median_len": round(median(human_inline_lens), 1) if human_inline_lens else "",
                "ai_agent_inline_median_len": round(median(ai_agent_inline_lens), 1) if ai_agent_inline_lens else "",
            }
        )

    return rows


def export_patches_csv(
    annotated_changes: list[dict[str, Any]],
    account_buckets: dict[int, str],
    patches_csv_path: Path = DEFAULT_PATCHES_CSV_PATH,
) -> tuple[int, int]:
    """Atomically export the flat per-patch CSV and return (row_count, file_size_bytes)."""
    rows = build_patch_rows(annotated_changes, account_buckets=account_buckets)
    patches_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = patches_csv_path.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PATCH_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, patches_csv_path)
    return len(rows), patches_csv_path.stat().st_size


def export_cleaned_outputs(
    profiles: dict[int, dict[str, Any]],
    result: dict[str, Any],
    clean_output_path: Path = DEFAULT_CLEAN_OUTPUT_PATH,
    registry_csv_path: Path = DEFAULT_REGISTRY_CSV_PATH,
    patches_csv_path: Path = DEFAULT_PATCHES_CSV_PATH,
) -> tuple[int, int, int, int]:
    """Atomically write the account registry CSV, clean gzipped JSON, and flat patches CSV."""
    registry_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = registry_csv_path.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        for p in sorted(
            profiles.values(),
            key=lambda x: (x["bucket"], -(x["messages"] + x["inline_comments"])),
        ):
            writer.writerow(
                {
                    "account_id": p["_account_id"],
                    "username": p["username"],
                    "name": p["name"],
                    "display_name": p["display_name"],
                    "email": p["email"],
                    "status": p["status"],
                    "bucket": p["bucket"],
                    "bucket_reason": p["bucket_reason"],
                    "is_dual_use_ci": p["is_dual_use_ci"],
                    "owned_changes": p["owned_changes"],
                    "messages": p["messages"],
                    "msgs_as_human": p["msgs_as_human"],
                    "msgs_as_human_ai_assisted": p["msgs_as_human_ai_assisted"],
                    "msgs_as_ai_agent": p["msgs_as_ai_agent"],
                    "msgs_as_ci_bot": p["msgs_as_ci_bot"],
                    "inline_comments": p["inline_comments"],
                    "inline_as_human": p["inline_as_human"],
                    "inline_as_human_ai_assisted": p["inline_as_human_ai_assisted"],
                    "inline_as_ai_agent": p["inline_as_ai_agent"],
                    "inline_as_ci_bot": p["inline_as_ci_bot"],
                    "ci_tagged_msgs": p["ci_tagged_msgs"],
                    "ci_buildlog_msgs": p["ci_buildlog_msgs"],
                    "ai_assisted_msgs": p["ai_assisted_msgs"],
                    "ai_assisted_inline": p["ai_assisted_inline"],
                    "active_utc_hours": p["active_utc_hours"],
                    "distinct_projects": p["distinct_projects"],
                    "median_latency_sec": p["median_latency_sec"] if p["median_latency_sec"] is not None else "",
                    "layer1_flags": ";".join(p["layer1_flags"]),
                    "layer2_flags": ";".join(p["layer2_flags"]),
                    "layer3_flags": ";".join(p["layer3_flags"]),
                }
            )
    os.replace(tmp_csv, registry_csv_path)

    clean_output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = clean_output_path.with_suffix(clean_output_path.suffix + ".tmp")
    payload = {
        "metadata": {
            "cleaned_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_changes": len(result["annotated_changes"]),
            "total_accounts": len(profiles),
            "account_buckets": dict(Counter(p["bucket"] for p in profiles.values())),
            "owner_buckets": dict(result["owner_bucket_counts"]),
            "message_buckets": dict(result["msg_bucket_counts"]),
            "review_message_buckets": dict(result["msg_review_bucket_counts"]),
            "inline_buckets": dict(result["inline_bucket_counts"]),
            "substantive_inline_buckets": dict(result["inline_substantive_bucket_counts"]),
            "inline_targets": dict(result["inline_target_counts"]),
            "code_inline_substantive_buckets": dict(result["code_inline_substantive_counts"]),
            "patchset_inline_substantive_buckets": dict(result["patchset_inline_substantive_counts"]),
            "dual_use_filtered_ci_messages": result["dual_use_filtered_msgs"],
            "gerrit_system_messages": result["gerrit_sys_msgs"],
            "pure_recheck_messages": result["pure_recheck_msgs"],
            "pure_trigger_inline_comments": result["pure_trigger_inline"],
        },
        "changes": result["annotated_changes"],
    }
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp_gz, clean_output_path)

    account_buckets = {aid: p["bucket"] for aid, p in profiles.items()}
    patch_rows, patches_bytes = export_patches_csv(
        result["annotated_changes"],
        account_buckets=account_buckets,
        patches_csv_path=patches_csv_path,
    )
    return registry_csv_path.stat().st_size, clean_output_path.stat().st_size, patch_rows, patches_bytes


def print_summary_table(profiles: dict[int, dict[str, Any]], result: dict[str, Any]) -> None:
    """Print the compact 5-row Layer 4 classification summary table."""
    acct_buckets = Counter(p["bucket"] for p in profiles.values())
    dual_use_count = sum(
        1 for p in profiles.values()
        if p["bucket"] in ("human", "human_ai_assisted") and p["is_dual_use_ci"]
    )

    def _row(label: str, keys: tuple[str, ...]) -> list[str]:
        return [
            label,
            f"{sum(acct_buckets[k] for k in keys):,}",
            f"{sum(result['owner_bucket_counts'][k] for k in keys):,}",
            f"{sum(result['msg_bucket_counts'][k] for k in keys):,}",
            f"{sum(result['msg_review_bucket_counts'][k] for k in keys):,}",
            f"{sum(result['inline_bucket_counts'][k] for k in keys):,}",
            f"{sum(result['inline_substantive_bucket_counts'][k] for k in keys):,}",
            f"{sum(result['code_inline_substantive_counts'][k] for k in keys):,}",
            f"{sum(result['patchset_inline_substantive_counts'][k] for k in keys):,}",
        ]

    rows = [
        _row("human", ("human",)),
        _row("human_ai_assisted", ("human_ai_assisted",)),
        _row("ai_agent", ("ai_agent",)),
        _row("ci_bot", ("ci_bot",)),
        _row("HUMAN TOTAL", ("human", "human_ai_assisted")),
    ]
    print(
        tabulate(
            rows,
            headers=[
                "Bucket",
                "Accounts",
                "Owned PRs",
                "All Msgs",
                "Review Msgs*",
                "All Inline",
                "Subst. Inline*",
                "Code-File*",
                "/PATCHSET*",
            ],
            tablefmt="github",
        )
    )
    targets = result["inline_target_counts"]
    print(
        f"\n*Excludes {result['gerrit_sys_msgs']:,} Gerrit system msgs, "
        f"{result['pure_recheck_msgs']:,} pure recheck/trigger msgs, and "
        f"{result['pure_trigger_inline']:,} pure trigger inline comments."
    )
    print(
        f"Inline targets (all): code_file={targets['code_file']:,}, "
        f"patchset_level={targets['patchset_level']:,}, "
        f"commit_msg={targets['commit_msg']:,}, "
        f"other={targets['other_special']:,} | "
        f"Dual-use human accounts ({dual_use_count}): "
        f"{result['dual_use_filtered_msgs']:,} CI msgs filtered to ci_bot."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and classify OpenDev Nov 2026 Gerrit data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--clean-output", type=Path, default=DEFAULT_CLEAN_OUTPUT_PATH)
    parser.add_argument("--registry-csv", type=Path, default=DEFAULT_REGISTRY_CSV_PATH)
    parser.add_argument("--patches-csv", type=Path, default=DEFAULT_PATCHES_CSV_PATH)
    parser.add_argument(
        "--patches-only",
        action="store_true",
        help="Build data/patches_clean.csv directly from an existing opendev_nov2026_clean.json.gz.",
    )
    parser.add_argument("--no-export", action="store_true", help="Skip writing output files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.patches_only:
        clean_changes = load_changes_gz(args.clean_output)
        account_buckets = load_account_buckets_from_csv(args.registry_csv)
        n_rows, csv_bytes = export_patches_csv(
            clean_changes,
            account_buckets=account_buckets,
            patches_csv_path=args.patches_csv,
        )
        print(f"Exported patches  : {args.patches_csv} ({n_rows:,} rows, {csv_bytes:,} bytes)")
        return 0

    changes = load_changes_gz(args.input)
    print(f"Loaded {len(changes):,} changes from {args.input}\n")

    profiles, result = classify_dataset(changes)
    print_summary_table(profiles, result)

    if not args.no_export:
        csv_bytes, gz_bytes, patch_rows, patches_bytes = export_cleaned_outputs(
            profiles=profiles,
            result=result,
            clean_output_path=args.clean_output,
            registry_csv_path=args.registry_csv,
            patches_csv_path=args.patches_csv,
        )
        print(f"\nExported registry : {args.registry_csv} ({csv_bytes:,} bytes)")
        print(f"Exported dataset  : {args.clean_output} ({gz_bytes:,} bytes / {gz_bytes / (1024 * 1024):.2f} MB)")
        print(f"Exported patches  : {args.patches_csv} ({patch_rows:,} rows, {patches_bytes:,} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
