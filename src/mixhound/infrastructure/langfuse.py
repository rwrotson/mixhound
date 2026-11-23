import json
from dataclasses import dataclass, field

from mixhound.infrastructure.trace_export import TraceExporter, span_boundaries, string_attributes
from mixhound.services.run_trace import TraceEvent

_MAX_FIELD_BYTES = 16 * 1024
_OBSERVATION = "langfuse.observation."
_METADATA = f"{_OBSERVATION}metadata."
_TYPES = {"model": "generation", "agent": "agent", "tool": "tool"}
_RESULT_FIELDS = {"model.response": "response", "run.output": "run"}
_DECISIONS = {
    "candidate.score",
    "candidate.screen",
    "candidate.evidence_verdict",
    "candidate.disposition",
}


def _bounded_json(value: object) -> str:
    # ASCII escaping makes character offsets byte offsets, including in the final preview.
    body = json.dumps(value, separators=(",", ":"), allow_nan=False)
    if len(body) <= _MAX_FIELD_BYTES:
        return body
    preview = {"truncated": True, "original_bytes": len(body), "preview": ""}
    low, high = 0, _MAX_FIELD_BYTES
    while low < high:
        mid = (low + high + 1) // 2
        preview["preview"] = body[:mid]
        if len(json.dumps(preview, separators=(",", ":"))) <= _MAX_FIELD_BYTES:
            low = mid
        else:
            high = mid - 1
    preview["preview"] = body[:low]
    return json.dumps(preview, separators=(",", ":"))


def _object(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _call_id(value: object) -> str | None:
    # A redacted identifier can collide with another call.
    return value if isinstance(value, str) and value and "[redacted]" not in value else None


def _tool_calls(response: dict[str, object], model_span_id: str) -> dict[str, str]:
    parts = response.get("parts")
    if not isinstance(parts, list):
        return {}
    return {
        call_id: model_span_id
        for part in parts
        if isinstance(part, dict)
        and part.get("part_kind") == "tool-call"
        and (call_id := _call_id(part.get("tool_call_id"))) is not None
    }


def _usage_details(usage: dict[str, object]) -> dict[str, int]:
    def count(key: str) -> int:
        value = usage.get(key)
        return value if type(value) is int else 0

    input_tokens = count("input_tokens")
    output_tokens = count("output_tokens")
    cache_read = count("cache_read_tokens")
    cache_write = count("cache_write_tokens")
    # PydanticAI's input total includes cache reads and writes; Langfuse uses exclusive buckets.
    return {
        "input": max(input_tokens - cache_read - cache_write, 0),
        "output": output_tokens,
        "input_cached_tokens": cache_read,
        "input_cache_write_tokens": cache_write,
        "total": input_tokens + output_tokens,
    }


@dataclass
class _Observation:
    start: TraceEvent
    input: object = None
    output: object = None
    calls: dict[str, str] = field(default_factory=dict)
    generation: str | None = None

    def capture(self, event: TraceEvent) -> None:
        if event.kind == "model.input":
            self.input = event.data
        elif event.kind == "tool.result":
            self.output = event.data
        elif field_name := _RESULT_FIELDS.get(event.kind):
            self.output = event.data.get(field_name)


def _start(event: TraceEvent, parent: _Observation | None) -> _Observation:
    observation = _Observation(event)
    if event.kind == "tool.start":
        observation.input = {
            key: event.data[key] for key in ("arguments", "validated") if key in event.data
        }
        if parent is not None and (call_id := _call_id(event.data.get("call_id"))):
            observation.generation = parent.calls.pop(call_id, None)
    return observation


def _model_attributes(
    attributes: dict[str, str], observation: _Observation, parent: _Observation | None
) -> str | None:
    start = observation.start
    response = _object(observation.output)
    model = (
        response.get("model_name")
        or _object(observation.input).get("model")
        or start.data.get("model")
    )
    if usage := _object(response.get("usage")):
        attributes[f"{_METADATA}provider_usage"] = _bounded_json(usage)
        if not usage.get("unmeasured_requests"):
            attributes[f"{_OBSERVATION}usage_details"] = _bounded_json(_usage_details(usage))
    if parent is not None:
        parent.calls = _tool_calls(response, (start.operation or start.trace_id)[-16:])
        if parent.calls:
            attributes[f"{_METADATA}tool_call_ids"] = _bounded_json(list(parent.calls))
    if isinstance(model, str):
        attributes[f"{_OBSERVATION}model.name"] = model
        return model
    return None


def _tool_attributes(
    attributes: dict[str, str], observation: _Observation, parent: _Observation | None
) -> None:
    if parent is not None and isinstance(agent := parent.start.data.get("label"), str):
        attributes[f"{_METADATA}agent"] = agent
    if isinstance(call_id := observation.start.data.get("call_id"), str):
        attributes[f"{_METADATA}tool_call_id"] = call_id
    if observation.generation is not None:
        attributes[f"{_METADATA}generation_id"] = observation.generation


class LangfuseTrace:
    """Translate cleaned archive events to complete Langfuse observations."""

    def __init__(self, exporter: TraceExporter) -> None:
        self.exporter = exporter
        self.runs: dict[str, dict[str | None, _Observation]] = {}

    def observe(self, event: TraceEvent) -> None:
        """Preserve archive ordering and correlate tool calls within their agent."""
        kind = event.kind
        if kind == "run.queued":
            self.runs[event.run_id] = {None: _Observation(event, input=event.data.get("input"))}
            return
        active = self.runs.get(event.run_id)
        if active is None:
            return
        if kind in _DECISIONS:
            self._decision(event, active[None].start)
            return

        if kind.endswith(".start"):
            active[event.operation] = _start(event, active.get(event.parent))
        elif kind == "run.finished":
            root = self.runs.pop(event.run_id)[None]
            self._complete(root, event, root.start, None)
        elif observation := active.get(event.operation):
            if kind.endswith(".end"):
                active.pop(event.operation)
                self._complete(observation, event, active[None].start, active.get(event.parent))
            else:
                observation.capture(event)

    def _complete(
        self,
        observation: _Observation,
        end: TraceEvent,
        root: TraceEvent,
        parent: _Observation | None,
    ) -> None:
        start = observation.start
        kind = start.kind.removesuffix(".start").removesuffix(".queued")
        attributes = _attributes(root, start, _TYPES.get(kind, "chain"))
        label = start.data.get("name") or start.data.get("label") or start.data.get("tool")
        output = observation.output

        if kind == "model":
            label = _model_attributes(attributes, observation, parent)
        elif kind == "tool":
            _tool_attributes(attributes, observation, parent)

        status = str(end.data.get("status", ""))
        attributes[f"{_METADATA}end_seq"] = str(end.seq)
        attributes[f"{_METADATA}status"] = status
        failed = status in {"error", "failed"}
        if failed or status == "cancelled":
            attributes[f"{_OBSERVATION}level"] = "ERROR" if failed else "WARNING"
            attributes[f"{_OBSERVATION}status_message"] = str(
                end.data.get("error") or end.data.get("failure_code") or status
            )
            if output is None:
                output = end.data
        if observation.input is not None:
            attributes[f"{_OBSERVATION}input"] = _bounded_json(observation.input)
        if output is not None:
            attributes[f"{_OBSERVATION}output"] = _bounded_json(output)
        self.exporter.enqueue(
            {
                **span_boundaries(start, end),
                "name": f"{kind} · {label}" if label else kind,
                "status": {"code": 2 if failed else 0},
                "attributes": string_attributes(attributes),
            }
        )

    def _decision(self, event: TraceEvent, root: TraceEvent) -> None:
        attributes = _attributes(root, event, "event")
        for key in ("candidate", "artist", "title"):
            if isinstance(value := event.data.get(key), str):
                attributes[f"{_METADATA}{key}"] = value
        attributes[f"{_OBSERVATION}output"] = _bounded_json(event.data)
        self.exporter.enqueue(
            {
                **span_boundaries(event, event),
                "spanId": f"{event.seq:016x}",
                "parentSpanId": (event.operation or event.trace_id)[-16:],
                "name": event.kind,
                "attributes": string_attributes(attributes),
            }
        )


def _attributes(root: TraceEvent, event: TraceEvent, kind: str) -> dict[str, str]:
    attributes = {
        "langfuse.trace.name": f"mixhound.discovery {event.run_id}",
        "langfuse.trace.metadata.mixhound_run_id": event.run_id,
        f"{_METADATA}mixhound_run_id": event.run_id,
        f"{_METADATA}seq": str(event.seq),
        f"{_OBSERVATION}type": kind,
    }
    for key, target in (("session_id", "langfuse.session.id"), ("release", "langfuse.release")):
        if isinstance(value := root.data.get(key), str):
            attributes[target] = value
    return attributes
