"""Check mom.json against the dialogue it was written from.

For every decision, action item and key figure it prints the cited turn ids and
the text of those turns, so an invented item can be seen (no citation, or a
citation that does not say it). It also reports unknown ids and empty lists.

Usage: python bench/verify_minutes.py --job <job_id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    args = parser.parse_args()
    job_dir = Path(args.data_dir) / "jobs" / args.job
    mom = json.loads((job_dir / "mom.json").read_text(encoding="utf-8"))
    dialogue = json.loads((job_dir / "dialogue.json").read_text(encoding="utf-8"))
    turns = {turn["turn_id"]: turn for turn in dialogue["turns"]}
    print(f"generated_by: {mom.get('generated_by')}")
    print(f"title: {mom.get('title')}")
    print(f"summary ({len(mom.get('executive_summary') or '')} chars): {mom.get('executive_summary')}")
    print(f"language_notes: {mom.get('language_notes')}")
    print(f"participants: {mom.get('participants')}")

    for label, key in (("decision", "decisions"), ("action", "action_items"), ("figure", "key_figures")):
        items = mom.get(key) or []
        print(f"\n{key}: {len(items)}")
        for index, item in enumerate(items, start=1):
            ids = item.get("turn_ids") or []
            print(f"  {label} {index}: {item.get('decision') or item.get('task') or item.get('label')}")
            print(f"    owner={item.get('owner')} deadline={item.get('deadline')} ids={ids}")
            unknown = [turn_id for turn_id in ids if turn_id not in turns]
            if unknown:
                print(f"    UNKNOWN turn ids: {unknown}")
            for turn_id in ids:
                turn = turns.get(turn_id)
                if turn:
                    text = turn.get("text_roman") or turn.get("text_native") or ""
                    print(f"    {turn_id} {turn['speaker_id']} {turn['start']:.1f}-{turn['end']:.1f}: {text[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
