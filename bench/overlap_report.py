"""WP3: check each overlap window against the transcribed dialogue.

There is no overlap ground truth for this clip, so this reports counts, not
accuracy:

* windows the diarizer found;
* windows where the dialogue holds turns of more than one speaker (both voices
  made it into the transcript);
* windows where separation ran but only one speaker is transcribed;
* windows where no turn overlaps the window at all.

Usage: python bench/overlap_report.py --job <job_id>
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

    diar = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))
    dialogue = json.loads((job_dir / "dialogue.json").read_text(encoding="utf-8"))
    windows = diar.get("overlaps", [])
    turns = dialogue.get("turns", [])
    print(f"job {args.job}: {len(windows)} overlap windows, {len(turns)} dialogue turns")
    print(f"speakers: {dialogue.get('speakers')}, overlap_turns: {dialogue.get('overlap_turns')}")

    both = single = none = 0
    for index, window in enumerate(windows, start=1):
        start, end = float(window["start"]), float(window["end"])
        inside = [
            turn
            for turn in turns
            if min(end, float(turn["end"])) - max(start, float(turn["start"])) > 0.05
        ]
        speakers = sorted({turn["speaker_id"] for turn in inside})
        flagged = sum(1 for turn in inside if turn.get("simultaneous"))
        if len(speakers) >= 2:
            both += 1
        elif speakers:
            single += 1
        else:
            none += 1
        print(
            f"  W{index:02d} {start:7.2f}-{end:7.2f} ({end - start:5.2f}s) "
            f"diarizer_speakers={window.get('speaker_ids')} "
            f"transcribed_speakers={speakers} turns={len(inside)} "
            f"simultaneous={flagged}"
        )
        for turn in inside[:4]:
            text = turn.get("text_roman") or turn.get("text_native") or ""
            print(f"       {turn['speaker_id']} {turn['start']:7.2f}-{turn['end']:7.2f} {text[:60]}")
    total = len(windows) or 1
    print(
        f"summary: {both}/{total} windows have two speakers transcribed, "
        f"{single} have one, {none} have none"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
