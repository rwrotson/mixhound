import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from mixhound.models.research import ResearchCandidate
from mixhound.services.agentic import AgenticWorkspace
from mixhound.services.ports import Cache, PageFetch, TrackCatalog, WebSearch
from mixhound.services.reading import PageText
from mixhound.services.research import AgentCall
from mixhound.services.run_state import RunState
from mixhound.services.strategies import STRATEGIES

SEARCH_TOOLS = ("search_web", "fetch_page")
# Per-call caps of the tools that are not bounded by the request limit alone.
MAX_DESCRIBED = 20


class Condenser(Protocol):
    """Condenses a long shortened page into quotes checked against it."""

    @property
    def threshold(self) -> int:
        """Page texts longer than this many characters are condensed."""
        ...

    async def condense(
        self, deps: ToolDeps, url: str, page: PageText, text: str, names: Sequence[str]
    ) -> str | None:
        """The condensed text of a page's shortened `text`; None keeps the text as it is."""
        ...


@dataclass(frozen=True)
class Toolbox:
    """The clients the agents' tools use; shared by every run."""

    fetch: PageFetch
    catalog: TrackCatalog
    search: WebSearch | None = None
    # Condenses long pages in researching calls; None leaves them shortened only.
    condenser: Condenser | None = None
    cache: Cache | None = None


@dataclass
class ToolDeps:
    """What one agent call's tools see: the run, the call's limits and its own counters."""

    state: RunState
    call: AgentCall
    toolbox: Toolbox
    started: float = field(default_factory=time.monotonic)
    # Candidate notes by recording key; their order numbers them from 1.
    notes: dict[str, ResearchCandidate] = field(default_factory=dict)
    reused_handles: set[str] = field(default_factory=set)
    calls: Counter[str] = field(default_factory=Counter)
    # Every executed tool call and the characters its result added to the history, by tool.
    tool_calls: Counter[str] = field(default_factory=Counter)
    tool_chars: Counter[str] = field(default_factory=Counter)
    failed_fetches: int = 0
    # Recordings describe_recording found in a catalog, as (artist, title, version); a research
    # cut off before it noted any candidate still offers them as unresearched leads.
    described: list[tuple[str, str, str | None]] = field(default_factory=list)
    # The orchestrator's seeding, verification and delegation; None for the other agents.
    workspace: AgenticWorkspace | None = None

    def cap(self, tool: str) -> int:
        """Return how often a tool may run in this call."""
        if tool in SEARCH_TOOLS:
            return 2 * self.call.requests
        if tool == "describe_recording":
            return MAX_DESCRIBED
        if tool == "lookup_reference":
            return len(self.workspace.references) if self.workspace else 0
        if tool == "delegate_research":
            return len(STRATEGIES)
        # record_candidate and verify_candidates count candidates.
        return self.call.candidates

    def room(self, tool: str) -> int:
        """Return how many more uses of a tool this call has left."""
        return max(self.cap(tool) - self.calls[tool], 0)

    def take(self, tool: str, count: int = 1) -> bool:
        """Count `count` uses of a tool; False when they exceed its cap."""
        if count > self.room(tool):
            return False
        self.calls[tool] += count
        return True

    def note(self, number: int) -> ResearchCandidate | None:
        """Return the candidate note with this number, counted from 1."""
        notes = list(self.notes.values())
        return notes[number - 1] if 1 <= number <= len(notes) else None

    def elapsed(self) -> float:
        """Seconds since the call started."""
        return time.monotonic() - self.started

    @property
    def searches(self) -> int:
        """Web searches and page fetches made so far."""
        return sum(self.calls[tool] for tool in SEARCH_TOOLS)

    def report(self) -> None:
        """Show the call's searches and noted candidates in the run's live progress."""
        self.state.listener(self.call.label)(self.searches, len(self.notes))
