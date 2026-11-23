import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx

from mixhound.services.run_trace import TraceEvent

log = logging.getLogger(__name__)
_BATCH_SIZE = 100
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _time_ns(timestamp: str) -> str:
    delta = datetime.fromisoformat(timestamp) - _EPOCH
    return str(((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000)


def span_boundaries(start: TraceEvent, end: TraceEvent) -> dict[str, object]:
    """Map archive boundaries to their OTLP identity and times."""
    span: dict[str, object] = {
        "traceId": start.trace_id,
        "spanId": (start.operation or start.trace_id)[-16:],
        "kind": 1,
        "startTimeUnixNano": _time_ns(start.timestamp),
        "endTimeUnixNano": _time_ns(end.timestamp),
    }
    if start.operation is not None:
        span["parentSpanId"] = (start.parent or start.trace_id)[-16:]
    return span


def string_attributes(attributes: dict[str, str]) -> list[dict[str, object]]:
    """Encode string attributes as OTLP key/value pairs."""
    return [{"key": key, "value": {"stringValue": value}} for key, value in attributes.items()]


def _span(start: TraceEvent, end: TraceEvent) -> dict[str, object]:
    attributes = {"mixhound.run_id": start.run_id}
    for key in ("name", "label", "tool", "status", "error", "failure_code"):
        value = start.data.get(key) or end.data.get(key)
        if isinstance(value, str):
            attributes[key] = value
    return {
        **span_boundaries(start, end),
        "name": f"mixhound.{start.kind.removesuffix('.start').removesuffix('.queued')}",
        "attributes": string_attributes(attributes),
        "status": {"code": 2 if end.data.get("status") in {"error", "failed"} else 0},
    }


def _log_partial_success(response: httpx.Response) -> None:
    if not response.content:
        return
    try:
        result = response.json()
    except ValueError:
        return
    partial = result.get("partialSuccess") if isinstance(result, dict) else None
    if isinstance(partial, dict) and (
        partial.get("rejectedSpans") not in (0, "0", None) or partial.get("errorMessage")
    ):
        log.warning("run_trace_export_failed error=PartialSuccess")


class TraceExporter:
    """Export traces over a bounded OTLP HTTP queue."""

    def __init__(
        self, endpoint: str, client: httpx.AsyncClient, *, batch_size: int | None = None
    ) -> None:
        self.endpoint = endpoint
        self.client = client
        self.batch_size = _BATCH_SIZE if batch_size is None else batch_size
        self.starts: dict[tuple[str, str | None], TraceEvent] = {}
        self.queue: asyncio.Queue[dict[str, object] | None] = asyncio.Queue(maxsize=1024)
        self.dropped = 0

    def enqueue(self, span: dict[str, object]) -> None:
        """Queue a completed span without waiting for the destination."""
        try:
            self.queue.put_nowait(span)
        except asyncio.QueueFull:
            self.dropped += 1

    def observe(self, event: TraceEvent) -> None:
        """Pair operation boundaries without exporting their payloads."""
        key = event.run_id, event.operation
        if event.kind.endswith(".start") or event.kind == "run.queued":
            self.starts[key] = event
        elif event.kind.endswith(".end") or event.kind == "run.finished":
            if start := self.starts.pop(key, None):
                self.enqueue(_span(start, event))
            if event.kind == "run.finished":
                self.starts = {
                    entry: start for entry, start in self.starts.items() if entry[0] != event.run_id
                }

    async def _drain(self) -> None:
        while (span := await self.queue.get()) is not None:
            spans = [span]
            stop = False
            while len(spans) < self.batch_size and not self.queue.empty():
                next_span = self.queue.get_nowait()
                if next_span is None:
                    stop = True
                    break
                spans.append(next_span)
            try:
                response = await self.client.post(
                    self.endpoint,
                    json={
                        "resourceSpans": [
                            {
                                "resource": {
                                    "attributes": [
                                        {
                                            "key": "service.name",
                                            "value": {"stringValue": "mixhound"},
                                        }
                                    ]
                                },
                                "scopeSpans": [{"scope": {"name": "mixhound"}, "spans": spans}],
                            }
                        ]
                    },
                    timeout=2,
                )
                response.raise_for_status()
                _log_partial_success(response)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                log.warning("run_trace_export_failed error=%s", type(error).__name__)
            if stop:
                return

    @asynccontextmanager
    async def open(self) -> AsyncIterator[TraceExporter]:
        """Flush completed spans on graceful shutdown."""
        task = asyncio.create_task(self._drain())
        try:
            yield self
        finally:
            await self.queue.put(None)
            await task
            if self.dropped:
                log.warning("run_trace_export_dropped count=%d", self.dropped)
