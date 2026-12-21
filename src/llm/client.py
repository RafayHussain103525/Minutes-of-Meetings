"""HTTP client for a local OpenAI-compatible LLM (vLLM or Ollama).

Structured output is enforced by JSON schema, not by prompt-wishing: vLLM gets
``response_format={"type": "json_schema"}`` (or ``guided_json``), Ollama gets the
schema in ``format``. Validation failures trigger one repair round trip with the
validator error attached, then a typed error.
"""

from __future__ import annotations

import json
import re
import socket
import time
from types import TracebackType
from typing import Any, TypeVar
from urllib.parse import urlparse, urlunparse

import httpx
from pydantic import BaseModel, ValidationError

from config.settings import LLMSettings
from src.utils.logging import get_logger

log = get_logger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")


class LLMError(RuntimeError):
    """The local model returned something unusable."""


class LLMUnavailableError(LLMError):
    """The server is down / unreachable / returned 5xx."""


def ipv4_base_url(url: str) -> str:
    """Rewrite a host name to its first IPv4 address.

    ``host.docker.internal`` also has an IPv6 address the container cannot
    route. httpx tries the addresses in order and reports the *last* error, so
    a plain "connection refused" on IPv4 was hidden behind "[Errno 101]
    Network is unreachable" from the IPv6 attempt. Resolving IPv4 first makes
    the error message name the real problem. An IP literal or an unresolvable
    name is returned unchanged: the real error must stay visible.
    """
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        return url
    try:
        socket.inet_aton(host)
        return url  # already an IPv4 literal
    except OSError:
        pass
    try:
        infos = socket.getaddrinfo(host, None, family=socket.AF_INET, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return url
    if not infos:
        return url
    address = infos[0][4][0]
    netloc = address if parsed.port is None else f"{address}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=netloc))

def extract_json(text: str) -> Any:
    """Parse a JSON object out of a chat completion, tolerating prose fences."""
    if not text or not text.strip():
        raise LLMError("empty response from local model")
    candidate = _FENCE.sub("", text.strip())
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(candidate)):
            char = candidate[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(candidate[start : index + 1])
                    except json.JSONDecodeError:
                        break
        start = candidate.find("{", start + 1)
    raise LLMError(f"no JSON object in model response: {text[:400]!r}")


class LLMClient:
    def __init__(self, settings: LLMSettings, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._owns_client = http_client is None
        # Qwen3-32B on 12 CPU cores generates at roughly 2-5 tok/s. A 60 s
        # read timeout turned a working CPU run into "llm_used=0" every time;
        # 900 s is the configured budget for one long JSON answer.
        timeout = max(settings.timeout_seconds, settings.request_timeout_s)
        self._base_timeout = timeout
        self.base_url = settings.base_url.rstrip("/")
        self._client = http_client or httpx.Client(
            base_url=ipv4_base_url(self.base_url),
            timeout=httpx.Timeout(timeout, connect=10.0),
        )
        # Generation rate, measured per call: Ollama reports eval_count and
        # eval_duration. Sizing chunks and the timeout from real tokens/s is
        # the only way to know whether 4096 tokens fits in 900 s on this CPU.
        self.stats: dict[str, float] = {"calls": 0.0, "tokens": 0.0, "generation_s": 0.0}

    @property
    def tokens_per_second(self) -> float:
        seconds = self.stats["generation_s"]
        return round(self.stats["tokens"] / seconds, 2) if seconds > 0 else 0.0

    def _url(self, suffix: str) -> str:
        """Absolute URL under ``base_url`` without losing a ``/v1`` prefix."""
        return f"{self.base_url.rstrip('/')}/{suffix.lstrip('/')}"

    def probe(self) -> dict[str, Any]:
        """Report precisely whether the server is up and the model is pulled."""
        requested = self.settings.model
        if self.settings.provider == "ollama":
            url = self._url("/api/tags")
        else:
            url = self._url("/models")
        try:
            response = self._client.get(url, timeout=10.0)
        except httpx.TransportError as exc:
            return {
                "status": "server_unreachable",
                "requested": requested,
                "base_url": self.base_url,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if response.status_code >= 400:
            return {
                "status": "server_error",
                "requested": requested,
                "code": response.status_code,
                "error": response.text[:200],
            }
        try:
            body = response.json()
            if self.settings.provider == "ollama":
                items = body.get("models", [])
            else:
                # OpenAI-compatible servers list models under "data".
                items = body.get("data", body.get("models", []))
        except (ValueError, AttributeError):
            return {"status": "server_error", "requested": requested, "error": f"non-JSON {url}"}
        if self.settings.provider == "ollama":
            available = [str(item.get("name")) for item in items]
            found = requested in available or f"{requested}:latest" in available
        else:
            # llama-server lists one entry, e.g. "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M".
            available = [
                str(item.get("id") or item.get("name") or "")
                for item in items
                if isinstance(item, dict)
            ]
            # llama-server reports the full GGUF path (Windows backslashes too).
            # llama-server reports the full GGUF path (Windows backslashes too)
            # and sometimes the ".gguf" suffix on the id.
            found = any(
                name == requested
                or name.replace("\\", "/").rsplit("/", 1)[-1]
                in (requested, f"{requested}.gguf")
                for name in available
            )
        return {
            "status": "ok" if found else "model_missing",
            "requested": requested,
            "available": available,
        }

    def unload(self) -> bool:
        """Ask Ollama to free the model (keep_alive 0) so ASR gets the RAM back."""
        if self.settings.provider != "ollama":
            return False
        try:
            self._client.post(
                self._url("/api/generate"),
                json={"model": self.settings.model, "keep_alive": 0},
                timeout=60.0,
            )
        except httpx.HTTPError as exc:
            log.warning("llm.unload_failed", error=str(exc))
            return False
        return True

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LLMClient:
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
        self, system: str, user: str, schema: type[SchemaT], *, think: bool | None = None
    ) -> SchemaT:
        last_error: Exception | None = None
        prompt = user
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                payload = self._payload(system, prompt, schema, think=think)
                data = self._post(payload)
                self._record_stats(data)
                content = self._content(data)
                parsed = extract_json(content)
                return schema.model_validate(parsed)
            except ValidationError as exc:
                last_error = exc
                log.warning(
                    "llm.schema_violation",
                    attempt=attempt,
                    errors=len(exc.errors()),
                    hint=exc.errors()[0].get("msg") if exc.errors() else None,
                )
                prompt = (
                    f"{user}\n\nYour previous reply failed schema validation. "
                    f"Fix these errors and return JSON only, nothing else:\n{exc}"
                )
            except (httpx.HTTPError, LLMError) as exc:
                last_error = exc
                log.warning("llm.request_failed", attempt=attempt, error=str(exc))
            time.sleep(self.settings.retry_backoff_s * attempt)
        raise LLMError(
            f"local LLM failed after {self.settings.max_retries} attempts: {last_error}"
        ) from last_error

    def _record_stats(self, data: dict[str, Any]) -> None:
        """Accumulate generation counters when the server reports them."""
        self.stats["calls"] += 1.0
        tokens = data.get("eval_count")
        duration_ns = data.get("eval_duration")
        if isinstance(tokens, (int, float)):
            self.stats["tokens"] += float(tokens)
        if isinstance(duration_ns, (int, float)) and duration_ns:
            self.stats["generation_s"] += float(duration_ns) / 1e9
            return
        # OpenAI-compatible servers (llama-server): usage + timings.
        timings = data.get("timings")
        if isinstance(timings, dict):
            predicted = timings.get("predicted_n")
            ms = timings.get("predicted_ms")
            if isinstance(predicted, (int, float)):
                self.stats["tokens"] += float(predicted)
            if isinstance(ms, (int, float)) and ms:
                self.stats["generation_s"] += float(ms) / 1000.0
                return
        usage = data.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), (int, float)):
            self.stats["tokens"] += float(usage["completion_tokens"])

    # -- transport ----------------------------------------------------------
    def _payload(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        think: bool | None = None,
    ) -> dict[str, Any]:
        schema_json = schema.model_json_schema()
        want_think = self.settings.think if think is None else bool(think)
        # Qwen3 honours /no_think in the system turn; Ollama also takes the
        # boolean. Both are sent so a model without one of them still behaves.
        system_text = system if want_think else f"{system}\n\n/no_think"
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user},
        ]
        if self.settings.provider == "ollama":
            return {
                "model": self.settings.model,
                "messages": messages,
                "stream": True,
                "think": want_think,
                "format": schema_json,
                "options": {
                    "temperature": self.settings.temperature,
                    "top_p": self.settings.top_p,
                    "num_predict": self.settings.max_tokens,
                    "num_thread": self.settings.num_thread,
                    "num_ctx": self.settings.num_ctx,
                },
            }

        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "max_tokens": self.settings.max_tokens,
            # Streaming makes the HTTP read timeout an idle timeout between
            # tokens instead of a hard cap on the whole answer. A 6-hour
            # meeting's minutes can generate for hours at 4 tok/s without
            # being cancelled mid-JSON.
            "stream": True,
        }
        mode = self.settings.structured_output_mode
        if mode == "json_schema":
            json_schema: dict[str, Any] = {
                "name": schema.__name__,
                "schema": schema_json,
            }
            # vLLM accepts strict; llama-server's converter does not need it.
            if self.settings.provider != "openai_compatible":
                json_schema["strict"] = True
            payload["response_format"] = {"type": "json_schema", "json_schema": json_schema}
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        else:  # vLLM's legacy guided decoding extension
            payload["guided_json"] = schema_json
        return payload

    def _request_timeout(self, payload: dict[str, Any]) -> httpx.Timeout:
        """Idle timeout sized for prompt prefill, not for total generation.

        With streaming, the read timeout only has to cover the wait before the
        next chunk arrives. The first chunk arrives after the prompt is
        prefilled: measured ~44 tok/s on this host, so assume a slow 80
        characters/s floor plus a margin. Once tokens flow, each one resets
        the clock, so generation length has no hard cap.
        """
        prompt_chars = sum(
            len(str(message.get("content") or ""))
            for message in payload.get("messages", [])
        )
        prefill = prompt_chars / 80.0 if prompt_chars else 0.0
        read = max(float(self._base_timeout), prefill + 300.0)
        return httpx.Timeout(read, connect=10.0, write=60.0, pool=10.0)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        path = "/api/chat" if self.settings.provider == "ollama" else "/chat/completions"
        url = self._url(path)
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key is not None:
            headers["Authorization"] = f"Bearer {self.settings.api_key.get_secret_value()}"
        timeout = self._request_timeout(payload)
        try:
            with self._client.stream(
                "POST", url, json=payload, headers=headers, timeout=timeout
            ) as response:
                if response.status_code >= 400:
                    body = self._read_body(response)
                    if response.status_code >= 500:
                        raise LLMUnavailableError(
                            f"local LLM returned {response.status_code}: {body[:300]}"
                        )
                    raise LLMError(
                        f"local LLM rejected the request ({response.status_code}): "
                        f"{body[:500]}"
                    )
                content_type = response.headers.get("content-type", "").lower()
                if "text/event-stream" in content_type:
                    return self._read_sse(response.iter_lines())
                if self.settings.provider == "ollama" and "ndjson" in content_type:
                    return self._read_ndjson(response.iter_lines())
                body = self._read_body(response)
                if body.lstrip().startswith("data:"):
                    return self._read_sse(body.splitlines())
                try:
                    return json.loads(body)
                except json.JSONDecodeError as exc:
                    raise LLMError("local LLM returned non-JSON body") from exc
        except httpx.TransportError as exc:
            raise LLMUnavailableError(
                f"cannot reach local LLM at {self.settings.base_url}: {exc}"
            ) from exc

    @staticmethod
    def _read_body(response: httpx.Response) -> str:
        raw = response.read()
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)

    @staticmethod
    def _merge_stream_stats(target: dict[str, Any], chunk: dict[str, Any]) -> None:
        for key in ("timings", "usage", "eval_count", "eval_duration"):
            if chunk.get(key) not in (None, {}, []):
                target[key] = chunk[key]

    def _read_sse(self, lines: Any) -> dict[str, Any]:
        """Accumulate OpenAI-style server-sent events into one completion."""
        parts: list[str] = []
        stats: dict[str, Any] = {}
        for raw_line in lines:
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8", errors="replace")
            line = str(raw_line).strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            self._merge_stream_stats(stats, chunk)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if piece is None:
                piece = (choice.get("message") or {}).get("content")
            if isinstance(piece, list):
                piece = "".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in piece
                )
            if piece:
                parts.append(str(piece))
        data: dict[str, Any] = {"choices": [{"message": {"content": "".join(parts)}}]}
        data.update(stats)
        return data

    def _read_ndjson(self, lines: Any) -> dict[str, Any]:
        """Accumulate Ollama's line-delimited JSON stream into one answer."""
        parts: list[str] = []
        stats: dict[str, Any] = {}
        for raw_line in lines:
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8", errors="replace")
            line = str(raw_line).strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            message = chunk.get("message") or {}
            piece = message.get("content")
            if piece:
                parts.append(str(piece))
            for key in ("eval_count", "eval_duration"):
                if chunk.get(key) is not None:
                    stats[key] = chunk[key]
        data: dict[str, Any] = {"message": {"content": "".join(parts)}}
        data.update(stats)
        return data

    def _content(self, data: dict[str, Any]) -> str:
        if self.settings.provider == "ollama":
            message = data.get("message") or {}
            return str(message.get("content") or "")
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected completion shape: {list(data)[:6]}") from exc
