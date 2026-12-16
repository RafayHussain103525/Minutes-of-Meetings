"""Count reference-phrase hits in the three language texts of language_report.md.

Uses the same fuzzy matcher as bench/score.py so the number in RUN_LOG matches
the yardstick. Run from audio-intelligence/ with the project .venv.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score import score_phrases  # noqa: E402

report = (ROOT / "data" / "bench" / "language_report.md").read_text(encoding="utf-8")
reference = json.loads(
    (ROOT / "eval" / "golden_dataset" / "ptt_2026-12-02.reference.json").read_text(encoding="utf-8")
)

blocks = re.findall(r"## (\w+) \(detected.*?\n\n```\n(.*?)\n```", report, re.S)
for language, text in blocks:
    scored = score_phrases(reference, [{"speaker_id": language, "segments": [{"text": text}]}])
    hits = [(item["id"], item["best_ratio"], item["found"]) for item in scored]
    found = sum(1 for _, _, ok in hits if ok)
    print(f"{language}: {found}/{len(hits)} phrases -> {hits}")
