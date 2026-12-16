"""In-process Qwen3-32B on ``onnxruntime-genai`` (no server, no GGUF).

``AI_LLM__BACKEND=ort_genai`` loads an INT4 CPU folder (default
``<models_root>/onnx/qwen3-32b-int4-cpu``) and generates with the same
``chat_json`` contract as the HTTP client, so Stage 7 does not branch.

Memory: a 32B INT4 model is roughly 17-19 GB of weights plus a KV cache. On a
32 GB box that fits only because Stages 2-6 have already released every audio
model (``src.pipeline.vram``). The class is a context manager so the model can be
dropped as soon as the two passes finish.
"""

from __future__ import annotations

import gc
import json
from types import TracebackType
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from config.settings import LLMSettings
from src.llm.client import LLMError, extract_json
from src.utils.logging import get_logger

log = get_logger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
DEFAULT_MODEL_DIR = "qwen3-32b-int4-cpu"


class GenAIClient:
    """``chat_json`` over ONNX Runtime GenAI, 12 threads, INT4 weights."""

    def __init__(self, settings: LLMSettings) -> None:
        try:
            import onnxruntime_genai as og
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise LLMError(
                "onnxruntime-genai is not installed; pip install onnxruntime-genai "
                "or set AI_LLM__BACKEND=ollama"
            ) from exc
        import os
        from pathlib import Path

        self._og = og
        self.settings = settings
        models_root = Path(os.getenv("AI_MODELS_ROOT", "/app/models"))
        model_dir = settings.genai_model_dir or models_root / "onnx" / DEFAULT_MODEL_DIR
        if not Path(model_dir).is_dir():
            raise LLMError(
                f"onnxruntime-genai model folder not found: {model_dir}; "
                "export it with scripts/export_models_onnx.py --model qwen3-cpu"
            )
        self.model = og.Model(str(model_dir))
        self.tokenizer = og.Tokenizer(self.model)
        log.info("llm.genai_loaded", model_dir=str(model_dir), threads=settings.num_thread)

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        self.tokenizer = None
        self.model = None
        gc.collect()

    def __enter__(self) -> GenAIClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # -- public API ---------------------------------------------------------
    def chat_json(
        self,
        system: str,
        user: str,
        schema: type[SchemaT],
        *,
        think: bool | None = None,
    ) -> SchemaT:
        want_think = self.settings.think if think is None else bool(think)
        system_text = system if want_think else f"{system}\n\n/no_think"
        prompt_text = json.dumps(schema.model_json_schema())
        user_text = f"{user}\n\nReturn JSON that matches this schema exactly:\n{prompt_text}"
        last_error: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            message = user_text
            if last_error is not None:
                message = f"{user_text}\n\nYour previous reply failed validation: {last_error}"
            text = self._generate(system_text, message)
            try:
                return schema.model_validate(extract_json(text))
            except (ValidationError, LLMError) as exc:
                last_error = exc
                log.warning("llm.genai_schema_violation", attempt=attempt, error=str(exc))
        raise LLMError(
            f"onnxruntime-genai failed after {self.settings.max_retries} attempts: {last_error}"
        )

    def _generate(self, system: str, user: str) -> str:
        og = self._og
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            text = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        except Exception:  # noqa: BLE001 - template support varies by export
            text = f"{system}\n\n{user}\n"
        tokens = self.tokenizer.encode(text)
        params = og.GeneratorParams(self.model)
        params.set_search_options(
            max_length=len(tokens) + int(self.settings.max_tokens),
            temperature=float(self.settings.temperature),
            top_p=float(self.settings.top_p),
        )
        generator = og.Generator(self.model, params)
        output: list[int] = []
        try:
            generator.append_tokens(tokens)
            while not generator.is_done():
                generator.generate_next_token()
                output.extend(generator.get_next_tokens())
        finally:
            del generator
        return self.tokenizer.decode(output)


__all__ = ["DEFAULT_MODEL_DIR", "GenAIClient"]
