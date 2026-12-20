"""Records what happens while a question is answered.

The runner opens one trace per question. Every LLM call, embedding call and
tool call made through the harness is appended to it, with its time and token
counts. Questions run one at a time, so a module-level trace is enough (and,
unlike a contextvar, it also works for tools a team runs in worker threads).
"""

from __future__ import annotations

import functools
import threading
import time
from typing import Any, Callable

_lock = threading.Lock()
_active: "Trace | None" = None
# Events recorded while no question is running (e.g. during setup).
_setup_events: list[dict] = []


def _short(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + f"... [{len(text)} chars]"


class Trace:
    def __init__(self, qid: str):
        self.qid = qid
        self.events: list[dict] = []
        self.start = time.perf_counter()

    def add(self, event: dict) -> None:
        event["t_end"] = round(time.perf_counter() - self.start, 4)
        with _lock:
            self.events.append(event)


def begin(qid: str) -> Trace:
    global _active
    _active = Trace(qid)
    return _active


def end() -> "Trace | None":
    global _active
    trace, _active = _active, None
    return trace


def record(event: dict) -> None:
    trace = _active
    if trace is not None:
        trace.add(event)
    else:
        with _lock:
            _setup_events.append(event)


def setup_events() -> list[dict]:
    return list(_setup_events)


def tool(fn: Callable | None = None, *, name: str | None = None):
    """Decorator that logs a tool call: name, arguments, time and output size.

    Use it on every function your model can call (or that you call as a step
    of your pipeline), so your report shows where the time goes.

        @tool
        def search_docs(query: str, k: int = 5) -> str: ...
    """

    def wrap(f: Callable) -> Callable:
        tool_name = name or f.__name__

        @functools.wraps(f)
        def inner(*args, **kwargs):
            t0 = time.perf_counter()
            error = None
            out = None
            try:
                out = f(*args, **kwargs)
                return out
            except Exception as exc:  # recorded, then re-raised
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                record(
                    {
                        "type": "tool",
                        "name": tool_name,
                        "args": _short({"args": args, "kwargs": kwargs}),
                        "seconds": round(time.perf_counter() - t0, 4),
                        "output_chars": len(out) if isinstance(out, str) else len(repr(out)),
                        "error": error,
                    }
                )

        return inner

    return wrap(fn) if fn is not None else wrap
