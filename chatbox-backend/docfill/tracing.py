"""Optional Langfuse tracing: which steps ran, how long they took and how many tokens they used.

Users upload contracts and receipts, so no text ever goes into a trace: no prompts, answers, quotes, search
queries, file names or error details. Pass only counts and names that are fixed in this code.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

logger = logging.getLogger(__name__)
_current: ContextVar = ContextVar("trace_step", default=None)


@lru_cache(maxsize=1)
def client():
    if os.getenv("LANGFUSE_TRACING_ENABLED", "true").lower() in {"false", "0", "no"}:
        return None
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import Langfuse
        # Azure sets CONTAINER_APP_NAME, which keeps real use apart from local tests.
        return Langfuse(environment="production" if os.getenv("CONTAINER_APP_NAME") else "local")
    except Exception:
        logger.warning("Tracing is off: Langfuse could not start")
        return None


class Step:
    """One step of a run. Tracing problems are swallowed: they must never stop a form from being filled."""

    def __init__(self, observation=None):
        self.observation = observation

    def _try(self, action: str, **details):
        if self.observation is None:
            return None
        try:
            return getattr(self.observation, action)(**details)
        except Exception:
            logger.debug("A trace step was lost")
            return None

    def child(self, name: str, kind: str = "span", **details) -> Step:
        return Step(self._try("start_observation", name=name, as_type=kind, **details))

    def update(self, **details) -> None:
        self._try("update", **details)

    def failed(self, exc: BaseException) -> None:
        self.update(level="ERROR", status_message=type(exc).__name__)  # the message could quote a file

    def end(self) -> None:
        self._try("end")


def start(name: str, **counts) -> Step:
    """The root step of one run. Does nothing when Langfuse is not configured."""
    found = client()
    return Step(found).child(name, "agent", metadata=counts) if found else Step()


@contextmanager
def step(name: str, kind: str = "span", parent: Step | None = None, **details):
    """A step inside `parent`, or inside the step that is open in this thread."""
    current = (parent or _current.get() or Step()).child(name, kind, **details)
    token = _current.set(current)
    try:
        yield current
    except Exception as exc:
        current.failed(exc)
        raise
    finally:
        _current.reset(token)
        current.end()
