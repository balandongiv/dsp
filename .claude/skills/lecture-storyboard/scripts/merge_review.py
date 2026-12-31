"""Merge the reviewer's proposals into draft.json, with the manager's decisions.

  merge_review.py <part> [--dry-run]

Reads   storyboard/astra_review/topic_*.json   entries {"slide", "verdict", "wording", "animation", "case", "new_row"}
        storyboard/astra_review/decisions.json {"slide-id": {"decision", "reason", "fields": {}}} for proposals not taken as they are
Writes  storyboard/draft.json, after a copy to _work/draft_before_review_<time>.json. An Approved slide is never changed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from storyboard import load, part_folder  # noqa: E402

FIELDS = {"headline", "text", "labels", "remember", "visual", "animation", "controls", "talk", "data", "rationale"}


def merge(board: dict, proposals: list[dict], decisions: dict) -> list[str]:
    """Change the slides of the board in place and fill board['review']. Returns problems."""
    slides = {s["id"]: s for s in board["slides"]}
    known = {p["slide"] for p in proposals}
    problems = [f"decision for '{i}', which was not reviewed" for i in decisions if i not in known]
    rows = []
    for p in proposals:
        slide = slides.get(p["slide"])
        if slide is None:
            problems.append(f"{p['slide']}: not in the storyboard any more, skipped")
            continue
        own = decisions.get(p["slide"])
        change = own.get("fields", {}) if own else p.get("new_row") or {}
        unknown = set(change) - FIELDS
        if unknown:
            problems.append(f"{p['slide']}: fields {sorted(unknown)} ignored")
        change = {k: v for k, v in change.items() if k in FIELDS and v != slide.get(k)}
        if slide.get("status") == "Approved" and change:
            decision, reason = "Not applied", "The lecturer approved this slide."
        else:
            slide.update(change)
            decision = own["decision"] if own else "Accepted" if change else "Kept"
            reason = own["reason"] if own else "Applied: " + ", ".join(change) if change else ""
        remarks = (("Wording", "wording"), ("Animation", "animation"), ("Case", "case"))
        rows.append({"slide": p["slide"], "verdict": p["verdict"], "philosophy": "", "decision": decision, "reason": reason,
                     "feedback": " ".join(f"{name}: {p[key]}" for name, key in remarks if p.get(key))})
    board["review"] = rows
    return problems


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part")
    parser.add_argument("--dry-run", action="store_true", help="count and report, write nothing")
    args = parser.parse_args()
    work = part_folder(args.part) / "storyboard"
    review = work / "astra_review"
    board = load(work / "draft.json")
    before = json.dumps(board, ensure_ascii=False, indent=1)
    proposals = [p for f in sorted(review.glob("topic_*.json")) for p in load(f)]
    decisions = load(review / "decisions.json") if (review / "decisions.json").exists() else {}
    for problem in merge(board, proposals, decisions):
        print("note:", problem)
    print(dict(Counter(r["decision"] for r in board["review"])))
    if not args.dry_run:
        (work / "_work").mkdir(exist_ok=True)
        (work / "_work" / f"draft_before_review_{datetime.now():%Y-%m-%d_%H%M%S}.json").write_text(before, encoding="utf-8")
        (work / "draft.json").write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
        print("draft.json written; now run check and build")


if __name__ == "__main__":
    main()
