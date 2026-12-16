"""Reproducible case-study extractor for C1-C6 from cleaned November 2026 OpenDev data.

Extracts exact quantitative profiles, per-patchset comment counts, vote trajectories,
and verbatim inline quotes directly from data/opendev_nov2026_clean.json.gz and
data/patches_clean.csv for the six hypothesis-ordered case studies (H1 -> H4):
  - C1 (#1008081): H1 Divergent Merge (openstack/nova-specs)
  - C2 (#994248) : H1 Negative-Only Abandoned (starlingx/test)
  - C3 (#1002555): H2b Agent-to-Agent Offloading (wandertracks/wandertracks)
  - C4 (#992210) : H2b Hybrid Human + LLM & H3a Iteration (openstack/cyborg-tempest-plugin)
  - C5 (#1012810): H4b CI-Recheck Friction & H3 Nuance (airship/promenade)
  - C6 (#1015205): H4a Clean Zero-Comment Backport Baseline (openstack/ironic)
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
from tabulate import tabulate

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLEAN_JSON = REPO_ROOT / "data" / "opendev_nov2026_clean.json.gz"
DEFAULT_PATCHES_CSV = REPO_ROOT / "data" / "patches_clean.csv"

# Hypothesis-ordered portfolio (H1 -> H2 -> H3 -> H4) synced with report/case_study_appendix.md
CASE_PORTFOLIO: tuple[dict[str, Any], ...] = (
    {
        "case_id": "C1",
        "change_number": 1008081,
        "stratum": "H1 (S1)",
        "focus": "H1 Divergent Merge",
        "quote_anchors": (
            (1, "/PATCHSET_LEVEL", "not quite final form yet"),
            (1, "specs/2027.1/approved/cross-cell-live-migration.rst", "being pragmatic here"),
            (7, "specs/2027.1/approved/cross-cell-live-migration.rst", "mildly prefer"),
        ),
    },
    {
        "case_id": "C2",
        "change_number": 994248,
        "stratum": "H1 (S1)",
        "focus": "H1 Negative-Only Abandoned",
        "quote_anchors": (
            (8, "keywords/k8s/calico/calico_test_setup.py", "No globals"),
            (12, "testcases/cloud_platform/regression/networking/calico/test_calico_connectivity.py", "shouldn't be need inside a test case"),
        ),
    },
    {
        "case_id": "C3",
        "change_number": 1002555,
        "stratum": "H2 (S2)",
        "focus": "H2b Agent-to-Agent Offloading",
        "quote_anchors": (
            (1, "doc/plans/peer-presence.md", "presence_secret"),
            (5, "doc/plans/peer-presence.md", "fail closed for an offline advertiser"),
        ),
    },
    {
        "case_id": "C4",
        "change_number": 992210,
        "stratum": "H2/H3 (S2)",
        "focus": "H2b Hybrid LLM & H3a Iteration",
        "quote_anchors": (
            (6, "cyborg_tempest_plugin/tests/scenario/test_placement_integration.py", "without stripping the 0x prefix"),
            (15, "cyborg_tempest_plugin/tests/scenario/test_placement_test_devices.py", "I don't think this is accurate"),
        ),
    },
    {
        "case_id": "C5",
        "change_number": 1012810,
        "stratum": "H4b (S3)",
        "focus": "H4b CI Friction & H3 Nuance",
        "quote_anchors": (
            (21, "/PATCHSET_LEVEL", "reacheck"),
            (51, "charts/kubeadm/overrides/reference/ssh-orchestration-ca.yaml", "override for day1 in gate"),
            (50, "tools/zuul/playbooks/kubeadm-ssh-5nodes-deploy.yaml", "reorganize: make .ssh related 3 steps first"),
        ),
    },
    {
        "case_id": "C6",
        "change_number": 1015205,
        "stratum": "H4a (S4)",
        "focus": "H4a Clean Backport Baseline",
        "quote_anchors": (),
    },
)


def _iter_inline_comments(change: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return a flat list of (file_path, comment_dict) from a cleaned Gerrit change object."""
    items: list[tuple[str, dict[str, Any]]] = []
    for key in ("inline_comments", "comments_clean", "comments"):
        raw_ic = change.get(key)
        if not raw_ic:
            continue
        if isinstance(raw_ic, dict):
            for fpath, clist in raw_ic.items():
                for cm in clist:
                    items.append((fpath, cm))
        elif isinstance(raw_ic, list):
            for cm in raw_ic:
                items.append((str(cm.get("file", cm.get("path", "?"))), cm))
        break
    return items


def load_clean_changes_index(json_gz_path: Path, target_ids: set[int]) -> dict[int, dict[str, Any]]:
    """Load target change objects by _number from data/opendev_nov2026_clean.json.gz."""
    with gzip.open(json_gz_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    changes = payload["changes"] if isinstance(payload, dict) and "changes" in payload else payload
    index = {int(ch["_number"]): ch for ch in changes if int(ch["_number"]) in target_ids}
    missing = sorted(target_ids - set(index.keys()))
    if missing:
        raise ValueError(f"Missing target case IDs in {json_gz_path}: {missing}")
    return index


def extract_case_profile(
    spec: dict[str, Any],
    change: dict[str, Any],
    patch_row: pd.Series,
) -> dict[str, Any]:
    """Extract verified metrics, per-PS counts, vote timeline, and anchored verbatim quotes."""
    cid = int(spec["change_number"])
    inlines = _iter_inline_comments(change)

    ps_human: Counter[int] = Counter()
    ps_ai: Counter[int] = Counter()
    kept_comments: list[dict[str, Any]] = []

    for fpath, cm in inlines:
        if cm.get("is_pure_recheck"):
            continue
        cat = str(cm.get("actor_category", ""))
        ps = int(cm.get("patch_set", 0) or 0)
        if cat in ("human", "human_ai_assisted"):
            ps_human[ps] += 1
        elif cat == "ai_agent":
            ps_ai[ps] += 1
        else:
            continue

        kept_comments.append(
            {
                "patch_set": ps,
                "file": fpath,
                "line": cm.get("line"),
                "author": (cm.get("author") or {}).get("name", "?"),
                "actor_category": cat,
                "message": " ".join(str(cm.get("message") or "").strip().split()),
            }
        )

    # Extract key vote/abandon timeline events from non-CI messages
    vote_tokens = ("Code-Review-2", "Code-Review-1", "Code-Review+1", "Code-Review+2", "Workflow+1", "Workflow-1", "Abandoned")
    vote_timeline: list[dict[str, Any]] = []
    for msg in change.get("messages", []):
        cat = str(msg.get("actor_category", ""))
        if cat not in ("human", "human_ai_assisted", "ai_agent"):
            continue
        txt = str(msg.get("message") or "").strip()
        if any(tok in txt for tok in vote_tokens):
            vote_timeline.append(
                {
                    "patch_set": int(msg.get("_revision_number", 0) or 0),
                    "date": str(msg.get("date", ""))[:19],
                    "author": (msg.get("author") or {}).get("name", "?"),
                    "actor_category": cat,
                    "event": txt.splitlines()[0],
                }
            )

    # Match anchored verbatim quotes directly from the cleaned JSON
    quotes: list[dict[str, Any]] = []
    for q_idx, (q_ps, q_path, q_substr) in enumerate(spec.get("quote_anchors", ()), start=1):
        match = next(
            (
                cm
                for cm in kept_comments
                if cm["patch_set"] == q_ps and cm["file"] == q_path and q_substr.lower() in cm["message"].lower()
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"Case {spec['case_id']} (#{cid}): anchored quote not found (PS{q_ps}, {q_path}, {q_substr!r})"
            )
        quotes.append(
            {
                "quote_id": f"{spec['case_id']}-Q{q_idx}",
                "patch_set": match["patch_set"],
                "location": f"{match['file']}:{match['line']}" if match["line"] else match["file"],
                "author": match["author"],
                "actor_category": match["actor_category"],
                "text": match["message"],
            }
        )

    return {
        "case_id": spec["case_id"],
        "change_number": cid,
        "stratum": spec["stratum"],
        "focus": spec["focus"],
        "project": str(patch_row["project"]),
        "branch": str(patch_row["branch"]),
        "status": str(patch_row["status"]),
        "url": f"https://review.opendev.org/c/{patch_row['project']}/+/{cid}",
        "subject": str(change.get("subject", "")),
        "owner": f"{patch_row['owner_name']} ({patch_row['owner_username']}, {patch_row['owner_actor_category']})",
        "total_raw_messages": int(patch_row["total_raw_messages"]),
        "human_inline_total": int(patch_row["human_inline_total"]),
        "human_inline_reviewer": int(patch_row["human_inline_reviewer"]),
        "human_inline_owner_replies": int(patch_row["human_inline_owner_replies"]),
        "ai_agent_inline_total": int(patch_row["ai_agent_inline_total"]),
        "human_review_msgs": int(patch_row["human_review_msgs"]),
        "ci_bot_msgs": int(patch_row["ci_bot_msgs"]),
        "total_recheck_count": int(patch_row["total_recheck_count"]),
        "num_patchsets": int(patch_row["num_patchsets"]),
        "num_human_reviewers": int(patch_row["num_human_reviewers"]),
        "insertions": int(patch_row["insertions"]),
        "deletions": int(patch_row["deletions"]),
        "churn": int(patch_row["churn"]),
        "files_changed": int(patch_row["files_changed"]),
        "review_duration_hours": round(float(patch_row["review_duration_hours"]), 1),
        "created_date": str(patch_row["created_utc"])[:10],
        "closed_date": str(patch_row["closed_utc"])[:10],
        "has_negative_human_vote_ever": bool(patch_row["has_negative_human_vote_ever"]),
        "has_divergent_human_vote_ever": bool(patch_row["has_divergent_human_vote_ever"]),
        "is_backport": bool(patch_row["is_backport"]),
        "has_build_or_ci_file": bool(patch_row["has_build_or_ci_file"]),
        "human_inline_by_ps": dict(sorted(ps_human.items())),
        "ai_inline_by_ps": dict(sorted(ps_ai.items())),
        "vote_timeline": vote_timeline,
        "quotes": quotes,
    }


def extract_all_cases(
    json_gz_path: Path = DEFAULT_CLEAN_JSON,
    patches_csv_path: Path = DEFAULT_PATCHES_CSV,
    case_filter: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Extract verified profiles for all (or filtered) portfolio cases."""
    specs = [s for s in CASE_PORTFOLIO if case_filter is None or int(s["change_number"]) in case_filter]
    if not specs:
        raise ValueError(f"No portfolio cases matched filter: {case_filter}")

    target_ids = {int(s["change_number"]) for s in specs}
    changes_idx = load_clean_changes_index(json_gz_path, target_ids)
    df = pd.read_csv(patches_csv_path).set_index("change_number")

    profiles: list[dict[str, Any]] = []
    for spec in specs:
        cid = int(spec["change_number"])
        if cid not in df.index:
            raise ValueError(f"Case #{cid} not found in {patches_csv_path}")
        row = df.loc[cid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        profiles.append(extract_case_profile(spec, changes_idx[cid], row))
    return profiles


def print_case_report(profiles: list[dict[str, Any]]) -> None:
    """Print the hypothesis-ordered master summary table plus per-case timelines and verbatim quotes."""
    summary_rows = [
        {
            "Case": p["case_id"],
            "Stratum": p["stratum"],
            "Change #": p["change_number"],
            "Project": p["project"],
            "Status": p["status"],
            "Human (Rev/Own)": f"{p['human_inline_total']} ({p['human_inline_reviewer']}/{p['human_inline_owner_replies']})",
            "AI Inline": p["ai_agent_inline_total"],
            "CI (Rechecks)": f"{p['ci_bot_msgs']} ({p['total_recheck_count']})",
            "PS": p["num_patchsets"],
            "H-Revs": p["num_human_reviewers"],
            "Churn (Files)": f"{p['churn']:,} ({p['files_changed']})",
            "Dur (h)": f"{p['review_duration_hours']:.1f}",
        }
        for p in profiles
    ]

    print("\n=== OpenDev Nov 2026 Case Study Portfolio (Ordered by Hypothesis: H1 -> H4) ===")
    print(tabulate(summary_rows, headers="keys", tablefmt="github", disable_numparse=True))

    for p in profiles:
        print(f"\n--- {p['case_id']} #{p['change_number']} [{p['focus']}] | {p['project']} ({p['branch']}) | {p['status']} ---")
        print(f"URL: {p['url']} | Subject: {p['subject']}")
        print(f"Owner: {p['owner']} | Window: {p['created_date']} -> {p['closed_date']} ({p['review_duration_hours']}h)")
        print(f"Human Inline by PS: {p['human_inline_by_ps']} | AI Inline by PS: {p['ai_inline_by_ps']}")
        print(f"Vote Events ({len(p['vote_timeline'])}): " + " -> ".join(
            f"PS{v['patch_set']} {v['author']}: {v['event']}" for v in p["vote_timeline"][:8]
        ) + (" ..." if len(p["vote_timeline"]) > 8 else ""))
        for q in p["quotes"]:
            excerpt = q["text"][:220] + ("..." if len(q["text"]) > 220 else "")
            print(f"  [{q['quote_id']}] PS{q['patch_set']} {q['location']} ({q['author']}, {q['actor_category']}): \"{excerpt}\"")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract verified C1-C6 case-study metrics and verbatim quotes.")
    parser.add_argument("--json", type=Path, default=DEFAULT_CLEAN_JSON, help="Path to opendev_nov2026_clean.json.gz")
    parser.add_argument("--csv", type=Path, default=DEFAULT_PATCHES_CSV, help="Path to patches_clean.csv")
    parser.add_argument("--case", type=int, nargs="*", default=None, help="Optional change number(s) to filter")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to export extracted JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    case_filter = set(args.case) if args.case else None
    profiles = extract_all_cases(args.json, args.csv, case_filter=case_filter)
    print_case_report(profiles)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nExported JSON summary to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
