"""Regenerate minutes for a job with a chosen model, into a copy of the job dir.

Host-side helper: it talks to Ollama on 127.0.0.1 directly, so a model swap can
be measured without rebuilding a container.

    python bench/regen_with_model.py --job 2695... --model qwen2.5:14b
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import Settings  # noqa: E402
from src.stages.llm_postprocess import regenerate_minutes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", default="auto")
    parser.add_argument("--out", default=None, help="copy of the job dir to write into")
    args = parser.parse_args()

    source = ROOT / "data" / "jobs" / args.job
    if not (source / "dialogue.json").is_file():
        print(f"no dialogue.json in {source}")
        return 2
    target = Path(args.out) if args.out else ROOT / "data" / "regen" / args.job
    if target.resolve() != source.resolve():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)

    settings = Settings(
        data_dir=ROOT / "data",
        models_root=ROOT / "models",
        llm={
            "backend": "ollama",
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "model": args.model,
            "output_language": args.language,
        },
    )
    started = time.perf_counter()
    mom, metrics, warnings = regenerate_minutes(target, settings)
    elapsed = round(time.perf_counter() - started, 1)

    print(f"model={args.model} elapsed_s={elapsed}")
    print(f"metrics={json.dumps(metrics, indent=0)}")
    print(f"warnings={warnings}")
    print(f"generated_by={mom.generated_by}")
    print(f"language_notes={mom.language_notes}")
    print(f"summary={mom.executive_summary}")
    print(f"decisions={len(mom.decisions)} actions={len(mom.action_items)} figures={len(mom.key_figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
