import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime

import httpx

from mixhound.services.run_trace import TraceEvent

log = logging.getLogger(__name__)
_BATCH_SIZE = 100


def _time_ns(timestamp: str) -> str:
    return str(int(datetime.fromisoformat(timestamp).timestamp() * 1_000_000_000))


def _span(start: TraceEvent, end: TraceEvent) -> dict[str, object]:
    root = start.operation is None
    attributes = {"mixhound.run_id": start.run_id}
    for key in ("name", "label", "tool", "status", "error", "failure_code"):
        value = start.data.get(key) or end.data.get(key)
        if isinstance(value, str):
            attributes[key] = value
    span: dict[str, object] = {
        "traceId": start.trace_id,
        "spanId": (start.operation or start.trace_id)[-16:],
        "name": f"mixhound.{start.kind.removesuffix('.start').removesuffix('.queued')}",
        "kind": 1,
        "startTimeUnixNano": _time_ns(start.timestamp),
        "endTimeUnixNano": _time_ns(end.timestamp),
        "attributes": [
            {"key": key, "value": {"stringValue": value}} for key, value in attributes.items()
        ],
        "status": {"code": 2 if end.data.get("status") in {"error", "failed"} else 0},
    }
    if not root:
        span["parentSpanId"] = (start.parent or start.trace_id)[-16:]
    return span


class TraceExporter:
    """Export operation metadata over OTLP HTTP independently of local writes."""

    def __init__(self, endpoint: str, client: httpx.AsyncClient) -> None:
        self.endpoint = endpoint
        self.client = client
        self.starts: dict[tuple[str, str | None], TraceEvent] = {}
        self.queue: asyncio.Queue[dict[str, object] | None] = asyncio.Queue(maxsize=1024)
        self.dropped = 0

    def observe(self, event: TraceEvent) -> None:
        """Pair operation boundaries without exporting their payloads."""
        key = event.run_id, event.operation
        if event.kind.endswith(".start") or event.kind == "run.queued":
            self.starts[key] = event
        elif event.kind.endswith(".end") or event.kind == "run.finished":
            if start := self.starts.pop(key, None):
                try:
                    self.queue.put_nowait(_span(start, event))
                except asyncio.QueueFull:
                    self.dropped += 1
            if event.kind == "run.finished":
                self.starts = {
                    entry: start for entry, start in self.starts.items() if entry[0] != event.run_id
                }

    async def _drain(self) -> None:
        while (span := await self.queue.get()) is not None:
            spans = [span]
            stop = False
            while len(spans) < _BATCH_SIZE and not self.queue.empty():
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
            except (httpx.HTTPError, httpx.InvalidURL) as error:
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
