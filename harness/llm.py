"""The only way a submission may call the model.

`chat()` and `embed()` talk to the local Ollama server with the fixed lab
settings and record every call in the trace. Calling Ollama (or any other
model) directly is against the rules: those calls would be missing from your
report.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import config, trace


class LLMError(RuntimeError):
    pass


def _post(path: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(
        config.OLLAMA_URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise LLMError(f"Ollama {path} failed: {exc.code} {exc.read()[:300]!r}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(
            f"Cannot reach Ollama at {config.OLLAMA_URL}. Is `ollama serve` running?"
        ) from exc


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall]
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    message: dict = field(repr=False)  # raw assistant message, to append to history


def chat(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    stop: list[str] | None = None,
    json_schema: dict | None = None,
    label: str | None = None,
) -> LLMResponse:
    """One call to the lab model.

    messages     OpenAI-style list: {"role": "system"|"user"|"assistant"|"tool", "content": ...}
    tools        Ollama/OpenAI tool schemas, for native tool calling.
    max_tokens   cap on generated tokens (at most config.MAX_TOKENS_CAP).
    json_schema  force the output to match a JSON schema (structured output).
    label        free text shown in your trace, e.g. "router" or "answer".
    """
    options: dict[str, Any] = {
        "temperature": temperature,
        "seed": config.SEED,
        "num_ctx": config.NUM_CTX,
        "num_predict": min(max_tokens, config.MAX_TOKENS_CAP),
    }
    if stop:
        options["stop"] = stop
    payload: dict[str, Any] = {
        "model": config.MODEL,
        "messages": messages,
        "stream": False,
        "think": False,  # Qwen3 thinking mode is off for everyone
        "options": options,
    }
    if tools:
        payload["tools"] = tools
    if json_schema:
        payload["format"] = json_schema

    t0 = time.perf_counter()
    data = _post("/api/chat", payload)
    seconds = time.perf_counter() - t0

    msg = data.get("message", {})
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        calls.append(ToolCall(fn.get("name", ""), args))

    resp = LLMResponse(
        content=msg.get("content", "") or "",
        tool_calls=calls,
        prompt_tokens=int(data.get("prompt_eval_count", 0)),
        completion_tokens=int(data.get("eval_count", 0)),
        seconds=seconds,
        message={k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")},
    )
    trace.record(
        {
            "type": "llm",
            "label": label,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "seconds": round(seconds, 4),
            "n_messages": len(messages),
            "n_tools": len(tools or []),
            "output": trace._short(resp.content or [c.__dict__ for c in calls]),
        }
    )
    return resp


def embed(texts: list[str] | str, *, label: str | None = None, batch_size: int = 64) -> np.ndarray:
    """Embed one or more texts with the lab embedding model.

    Returns a float32 array of shape (n, dim), L2-normalised, so a dot product
    is the cosine similarity. nomic-embed-text expects a task prefix:
    "search_query: ..." for questions and "search_document: ..." for passages.
    """
    if isinstance(texts, str):
        texts = [texts]
    out = []
    tokens = 0
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        data = _post(
            "/api/embed",
            {"model": config.EMBED_MODEL, "input": texts[i : i + batch_size], "truncate": True},
        )
        out.extend(data["embeddings"])
        tokens += int(data.get("prompt_eval_count", 0))
    seconds = time.perf_counter() - t0
    vecs = np.asarray(out, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    trace.record(
        {"type": "embed", "label": label, "n_texts": len(texts), "tokens": tokens, "seconds": round(seconds, 4)}
    )
    return vecs


def model_available(name: str) -> bool:
    req = urllib.request.Request(config.OLLAMA_URL + "/api/tags")
    with urllib.request.urlopen(req, timeout=10) as resp:
        tags = json.loads(resp.read())
    names = {m["name"] for m in tags.get("models", [])}
    return name in names or f"{name}:latest" in names
