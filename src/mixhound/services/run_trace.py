import asyncio
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import uuid4

from pydantic import TypeAdapter

from mixhound.models.domain import DiscoveryTrack, now_utc

log = logging.getLogger(__name__)
_PAYLOAD = TypeAdapter(dict[str, object])


@dataclass(frozen=True)
class TraceEvent:
    """One observed transition in a run."""

    run_id: str
    trace_id: str
    seq: int
    timestamp: str
    kind: str
    operation: str | None
    parent: str | None
    data: dict[str, object]


@dataclass
class RunTrace:
    """Assign event order and report gaps independently of run status."""

    run_id: str
    submit: Callable[[TraceEvent], bool]
    trace_id: str
    seq: int = 0
    lost: int = 0

    def record(self, kind: str, data: dict[str, object]) -> None:
        """Snapshot an event before handing it to the writer."""
        self.seq += 1
        operation, parent = _operation.get()
        try:
            event = TraceEvent(
                self.run_id,
                self.trace_id,
                self.seq,
                now_utc().isoformat(),
                kind,
                operation,
                parent,
                _PAYLOAD.dump_python(data, mode="json"),
            )
            if self.submit(event):
                return
        except ValueError, TypeError, OverflowError:
            log.warning("run_trace_capture_failed run_id=%s kind=%s", self.run_id, kind)
        if not self.lost:
            log.warning("run_trace_gap run_id=%s seq=%d", self.run_id, self.seq)
        self.lost += 1


_trace: ContextVar[RunTrace | None] = ContextVar("run_trace", default=None)
_operation: ContextVar[tuple[str | None, str | None]] = ContextVar(
    "run_trace_operation", default=(None, None)
)


@contextmanager
def trace_scope(trace: RunTrace | None) -> Iterator[None]:
    """Bind a run to this task and the tasks it creates."""
    token = _trace.set(trace)
    operation = _operation.set((None, None))
    try:
        yield
    finally:
        _operation.reset(operation)
        _trace.reset(token)


def trace_fields() -> dict[str, object]:
    """Return safe correlation fields for operational logs."""
    trace = _trace.get()
    if trace is None:
        return {}
    return {"run_id": trace.run_id, "trace_id": trace.trace_id, "operation_id": _operation.get()[0]}


def tracing_active() -> bool:
    """Whether the current task belongs to a captured run."""
    return _trace.get() is not None


def observe(kind: str, **data: object) -> None:
    """Record an observation when tracing is active."""
    if (trace := _trace.get()) is not None:
        trace.record(kind, data)


def observe_candidate(kind: str, track: DiscoveryTrack, **data: object) -> None:
    """Record a decision with the candidate's Mixhound identity."""
    observe(kind, candidate=track.id, artist=track.artist, title=track.title, **data)


@contextmanager
def operation(kind: str, **data: object) -> Iterator[None]:
    """Record operation boundaries, including exceptions and cancellation."""
    if _trace.get() is None:
        yield
        return
    token = _operation.set((uuid4().hex, _operation.get()[0]))
    start = time.monotonic()
    observe(f"{kind}.start", **data)
    try:
        yield
    except BaseException as error:
        observe(
            f"{kind}.end",
            duration=time.monotonic() - start,
            status="cancelled" if isinstance(error, asyncio.CancelledError) else "error",
            error=type(error).__name__,
            detail=str(error),
        )
        raise
    else:
        observe(f"{kind}.end", duration=time.monotonic() - start, status="ok")
    finally:
        _operation.reset(token)
