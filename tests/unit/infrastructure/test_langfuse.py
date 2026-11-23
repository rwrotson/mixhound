import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.usage import RequestUsage

from mixhound.infrastructure.langfuse import LangfuseTrace
from mixhound.infrastructure.storage.trace import TraceArchive, database_path
from mixhound.infrastructure.storage.trace_reader import TraceReader
from mixhound.infrastructure.trace_export import TraceExporter
from mixhound.models.domain import DiscoveryTrack
from mixhound.services.run_trace import observe, observe_candidate, operation, trace_scope

OBS = "langfuse.observation."
META = f"{OBS}metadata."


def _spans(request: httpx.Request) -> list[dict[str, object]]:
    return [
        span
        for resource in json.loads(request.content)["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]


def _attributes(span: dict[str, object]) -> dict[str, str]:
    items = span["attributes"]
    assert isinstance(items, list)
    return {item["key"]: item["value"]["stringValue"] for item in items}


def _nanos(timestamp: object) -> int:
    instant = datetime.fromisoformat(str(timestamp))
    return int(instant.timestamp()) * 10**9 + instant.microsecond * 1000


async def _record_discovery(candidate: DiscoveryTrack) -> None:
    gate = asyncio.Event()
    both_started = asyncio.Event()

    async def lookup(call_id: str) -> None:
        with operation(
            "tool",
            tool="lookup",
            call_id=call_id,
            arguments=json.dumps({"query": call_id, "api_key": "unconfigured-credential"}),
        ):
            if call_id == "one":
                await both_started.wait()
                observe("tool.result", result={"recording": "found"})
                gate.set()
            else:
                both_started.set()
                await gate.wait()
                raise ValueError("no recording")

    with operation("stage", name="research"):
        with operation("agent", label="researcher"):
            with operation("model", model="requested"):
                observe(
                    "model.input",
                    model="prepared",
                    messages=[ModelRequest(parts=[UserPromptPart("Find a recording")])],
                    instructions=["Search catalogs"],
                )
                observe(
                    "model.response",
                    response=ModelResponse(
                        model_name="actual",
                        usage=RequestUsage(
                            input_tokens=45,
                            output_tokens=12,
                            cache_read_tokens=10,
                            cache_write_tokens=3,
                            output_reasoning_tokens=5,
                        ),
                        parts=[
                            TextPart("Checking"),
                            ToolCallPart(
                                "lookup",
                                '{"query":"one","api_key":"unconfigured-credential"}',
                                tool_call_id="one",
                            ),
                            ToolCallPart("lookup", {"query": "two"}, tool_call_id="two"),
                            ToolCallPart("lookup", {}, tool_call_id="never"),
                        ],
                    ),
                )
            results = await asyncio.gather(lookup("one"), lookup("two"), return_exceptions=True)
            assert results[0] is None
            assert isinstance(results[1], ValueError)
            with (
                pytest.raises(asyncio.CancelledError),
                operation("tool", tool="lookup", call_id="unknown"),
            ):
                raise asyncio.CancelledError()
            with (
                operation("agent", label="other"),
                operation("tool", tool="lookup", call_id="never"),
            ):
                observe("tool.result", result=None)
            with (
                pytest.raises(RuntimeError, match="model offline"),
                operation("model", model="fallback"),
            ):
                raise RuntimeError("model offline")
        observe_candidate("candidate.score", candidate, score=81, audio=70)
        observe_candidate("candidate.screen", candidate, reason="Below target")
        observe_candidate(
            "candidate.evidence_verdict",
            candidate,
            verdict="unverified",
            gap="No match",
        )
        observe_candidate("candidate.disposition", candidate, action="lead", reason="No match")


@dataclass
class Timeline:
    run_id: UUID
    session_id: UUID
    trace_id: str
    candidate: DiscoveryTrack
    received: list[dict[str, object]]
    events: list[dict[str, object]]


@pytest.fixture
async def timeline(tmp_path: Path) -> Timeline:
    received: list[dict[str, object]] = []
    batches: list[int] = []

    def send(request: httpx.Request) -> httpx.Response:
        batch = _spans(request)
        batches.append(len(batch))
        received.extend(batch)
        return httpx.Response(200)

    run_id, session = uuid4(), uuid4()
    candidate = DiscoveryTrack(artist="Broadcast", title="Echo's Answer")
    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
        exporter = TraceExporter("http://localhost/api/public/otel/v1/traces", client, batch_size=2)
        recorder = LangfuseTrace(exporter)
        writer = TraceArchive(database_path(tmp_path), (), 90, recorder.observe)
        async with exporter.open(), writer.open():
            run = writer.new(str(run_id))
            with trace_scope(run):
                observe(
                    "run.queued", input={"references": ["seed"]}, session_id=session, release="rev"
                )
                observe("run.running", status="running")
                await _record_discovery(candidate)
                observe("run.output", run={"status": "completed"})
                observe("run.finished", status="completed")

    assert batches
    assert max(batches) <= 2
    assert not recorder.runs
    return Timeline(
        run_id,
        session,
        run.trace_id,
        candidate,
        received,
        list(TraceReader(tmp_path).events(run_id)),
    )


def test_timeline_hierarchy_and_times(timeline: Timeline) -> None:
    received = timeline.received
    by_seq = {int(_attributes(span)[f"{META}seq"]): span for span in received}
    by_kind = {event["kind"]: event for event in timeline.events}
    named = {str(span["name"]): span for span in received}
    root = named["run"]
    stage = named["stage · research"]
    agent = named["agent · researcher"]
    generation = named["model · actual"]
    assert len(received) == len(by_seq) == 14
    assert root["spanId"] == timeline.trace_id[-16:]
    assert "parentSpanId" not in root
    assert stage["parentSpanId"] == root["spanId"]
    assert agent["parentSpanId"] == stage["spanId"]
    assert generation["parentSpanId"] == agent["spanId"]
    assert root["startTimeUnixNano"] == str(_nanos(by_kind["run.queued"]["timestamp"]))
    assert root["endTimeUnixNano"] == str(_nanos(by_kind["run.finished"]["timestamp"]))
    for span in received:
        fields = _attributes(span)
        assert span["traceId"] == timeline.trace_id
        assert fields["langfuse.trace.metadata.mixhound_run_id"] == str(timeline.run_id)
        assert fields[f"{META}mixhound_run_id"] == str(timeline.run_id)
        assert fields["langfuse.trace.name"].endswith(str(timeline.run_id))
        assert fields["langfuse.session.id"] == str(timeline.session_id)
        assert fields["langfuse.release"] == "rev"
    assert _attributes(root)[f"{OBS}type"] == _attributes(stage)[f"{OBS}type"] == "chain"
    assert _attributes(agent)[f"{OBS}type"] == "agent"
    assert json.loads(_attributes(root)[f"{OBS}input"]) == {"references": ["seed"]}
    assert json.loads(_attributes(root)[f"{OBS}output"]) == {"status": "completed"}


def test_model_card(timeline: Timeline) -> None:
    generation = next(span for span in timeline.received if span["name"] == "model · actual")
    events = timeline.events
    model = _attributes(generation)
    assert model[f"{OBS}type"] == "generation"
    assert model[f"{OBS}model.name"] == "actual"
    prompt = json.loads(model[f"{OBS}input"])
    assert prompt["instructions"] == ["Search catalogs"]
    assert prompt["messages"][0]["parts"][0]["content"] == "Find a recording"
    response = json.loads(model[f"{OBS}output"])
    assert response["parts"][0]["content"] == "Checking"
    assert [part["tool_call_id"] for part in response["parts"][1:]] == ["one", "two", "never"]
    assert json.loads(response["parts"][1]["args"])["api_key"] == "[redacted]"
    assert json.loads(model[f"{OBS}usage_details"]) == {
        "input": 32,
        "output": 12,
        "total": 57,
        "input_cached_tokens": 10,
        "input_cache_write_tokens": 3,
    }
    assert json.loads(model[f"{META}provider_usage"])["output_reasoning_tokens"] == 5
    assert generation["spanId"] == str(events[int(model[f"{META}seq"]) - 1]["operation"])[-16:]


def test_parallel_tool_cards_and_errors(timeline: Timeline) -> None:
    named = {str(span["name"]): span for span in timeline.received}
    agent = named["agent · researcher"]
    generation = named["model · actual"]
    events = timeline.events
    tools = {
        _attributes(span)[f"{META}tool_call_id"]: span
        for span in timeline.received
        if _attributes(span)[f"{OBS}type"] == "tool"
    }
    one, two = tools["one"], tools["two"]
    assert one["spanId"] != two["spanId"]
    assert (
        str(one["startTimeUnixNano"])
        < str(two["startTimeUnixNano"])
        < str(one["endTimeUnixNano"])
        < str(two["endTimeUnixNano"])
    )
    for call_id, span in (("one", one), ("two", two)):
        fields = _attributes(span)
        assert span["parentSpanId"] == agent["spanId"]
        assert fields[f"{META}generation_id"] == generation["spanId"]
        assert fields[f"{META}agent"] == "researcher"
        assert json.loads(json.loads(fields[f"{OBS}input"])["arguments"]) == {
            "query": call_id,
            "api_key": "[redacted]",
        }
        end_event = events[int(fields[f"{META}end_seq"]) - 1]
        assert span["endTimeUnixNano"] == str(_nanos(end_event["timestamp"]))
    assert json.loads(_attributes(one)[f"{OBS}output"]) == {"result": {"recording": "found"}}
    assert json.loads(_attributes(two)[f"{OBS}output"])["detail"] == "no recording"
    assert two["status"] == {"code": 2}
    cancelled = _attributes(tools["unknown"])
    assert cancelled[f"{OBS}level"] == "WARNING"
    assert cancelled[f"{META}status"] == "cancelled"
    assert f"{META}generation_id" not in cancelled
    assert f"{META}generation_id" not in _attributes(tools["never"])
    assert json.loads(_attributes(tools["never"])[f"{OBS}output"]) == {"result": None}
    failed = _attributes(named["model · fallback"])
    assert failed[f"{OBS}level"] == "ERROR"
    assert json.loads(failed[f"{OBS}output"])["detail"] == "model offline"


def test_candidate_decisions(timeline: Timeline) -> None:
    named = {str(span["name"]): span for span in timeline.received}
    stage = named["stage · research"]
    candidate = timeline.candidate
    by_kind = {event["kind"]: event for event in timeline.events}
    decisions: dict[str, dict[str, object]] = {
        "candidate.score": {"score": 81, "audio": 70},
        "candidate.screen": {"reason": "Below target"},
        "candidate.evidence_verdict": {"verdict": "unverified", "gap": "No match"},
        "candidate.disposition": {"action": "lead", "reason": "No match"},
    }
    for name, decision in decisions.items():
        span = named[name]
        fields = _attributes(span)
        event = by_kind[name]
        assert span["parentSpanId"] == stage["spanId"]
        assert (
            span["startTimeUnixNano"] == span["endTimeUnixNano"] == str(_nanos(event["timestamp"]))
        )
        assert fields[f"{META}seq"] == str(event["seq"])
        assert fields[f"{OBS}type"] == "event"
        assert fields[f"{META}candidate"] == str(candidate.id)
        assert fields[f"{META}artist"] == candidate.artist
        assert fields[f"{META}title"] == candidate.title
        assert json.loads(fields[f"{OBS}output"]) == {
            **decision,
            "candidate": str(candidate.id),
            "artist": candidate.artist,
            "title": candidate.title,
        }


@pytest.mark.parametrize("error", ["", "ConnectError", "PartialSuccess"])
async def test_truncation_and_redaction_leave_a_complete_archive(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: str
) -> None:
    sent: list[dict[str, object]] = []
    secret = "configured-credential"
    text = '🎵\\" ' * 5000

    def send(request: httpx.Request) -> httpx.Response:
        sent.extend(_spans(request))
        if error == "ConnectError":
            raise httpx.ConnectError(f"error contains {secret} and private data")
        if error == "PartialSuccess":
            return httpx.Response(
                200, json={"partialSuccess": {"rejectedSpans": "1", "errorMessage": secret}}
            )
        return httpx.Response(200)

    run_id = uuid4()
    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
        exporter = TraceExporter("http://localhost/api/public/otel/v1/traces", client)
        writer = TraceArchive(
            database_path(tmp_path), (secret,), 90, LangfuseTrace(exporter).observe
        )
        async with exporter.open(), writer.open():
            with trace_scope(writer.new(str(run_id))):
                observe(
                    "run.queued", input={"password": "unknown-credential", "text": secret + text}
                )
                with operation("model"):
                    observe("model.input", messages=[text])
                    observe(
                        "model.response",
                        response=ModelResponse(
                            parts=[TextPart("Bearer unknown-bearer " + text)],
                            usage=RequestUsage(unmeasured_requests=1),
                        ),
                    )
                observe("run.finished", status="completed")

    assert secret not in str(sent)
    assert "unknown-credential" not in str(sent)
    assert "unknown-bearer" not in str(sent)
    generation, root = map(_attributes, sent)
    assert f"{OBS}usage_details" not in generation
    for field in (root[f"{OBS}input"], generation[f"{OBS}input"], generation[f"{OBS}output"]):
        assert len(field.encode()) <= 16 * 1024
        wrapper = json.loads(field)
        assert wrapper["truncated"] is True
        assert wrapper["original_bytes"] > 16 * 1024
        assert wrapper["preview"]
    expected = {"password": "[redacted]", "text": "[redacted]" + text}
    assert json.loads(root[f"{OBS}input"])["original_bytes"] == len(
        json.dumps(expected, separators=(",", ":")).encode()
    )
    reader = TraceReader(tmp_path)
    record = reader.run(run_id)
    assert record is not None
    assert record["status"] == "completed"
    assert not record["incomplete"]
    event = next(iter(reader.events(run_id)))
    assert event["redacted"]
    assert event["data"] == {"input": expected}
    if error:
        assert f"run_trace_export_failed error={error}" in caplog.text
    else:
        assert "run_trace_export_failed" not in caplog.text
    assert secret not in caplog.text
    assert "private data" not in caplog.text
