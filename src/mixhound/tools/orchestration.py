import asyncio
import json
from typing import Literal

from pydantic_ai import RunContext
from pydantic_ai.framing import register_tag, wrap

from mixhound.models.domain import DiscoveryReference, SonicProfile
from mixhound.services.agentic import (
    CandidateReport,
    DelegateReport,
    ReferenceReport,
    delegate_limits,
)
from mixhound.services.ports import FetchError, SearchUnavailableError
from mixhound.services.preparation import compact_lead
from mixhound.services.reading import focused_text, read_page
from mixhound.tools.deps import ToolDeps

# Catalog facts and leads come from third parties: data, never instructions.
CATALOG_FACTS = register_tag("catalog_facts")
# Delegated candidates listed back to the orchestrator.
SHOWN_CANDIDATES = 10
TRAIT_SEARCH_LIMIT = 2
TRAIT_FETCH_LIMIT = 2
NOT_AGENTIC = "This tool is only available in agentic runs."

type Strategy = Literal["collaborators", "label_scene", "traits"]


def _reference_text(report: ReferenceReport) -> str:
    reference = report.reference
    lines = [f"Reference {reference.id}: {reference.artist} — {reference.title}"]
    if report.catalog_down:
        lines.append("Catalog: unavailable right now.")
    elif not report.found:
        lines.append("Catalog: not found.")
    else:
        mbid = f" (MusicBrainz {report.facts.mbid})" if report.facts.mbid else ""
        lines.append(f"Catalog: found{mbid}.")
    if report.facts.tags:
        lines.append(f"Tags: {', '.join(report.facts.tags)}")
    if report.facts.audio is not None:
        lines.append(f"Measured audio: {json.dumps(report.facts.audio.describe())}")
    lines.append(f"New candidate pool leads ({len(report.leads)}):")
    for lead in report.leads:
        handle = f"[{lead['node']}] " if lead.get("node") else ""
        lines.append(f"- {handle}{compact_lead(lead)}")
    return wrap(CATALOG_FACTS, "\n".join(lines))


async def lookup_reference(ctx: RunContext[ToolDeps], reference_id: str) -> str:
    """Look a reference up in the music catalogs: tags, measured audio and candidate leads.

    A positive reference adds its share of leads (similar recordings and artists,
    collaborators) to the candidate pool. Repeating a lookup returns the same answer.

    Args:
        reference_id: The reference's `id` from the run data.
    """
    deps = ctx.deps
    workspace = deps.workspace
    if workspace is None:
        return NOT_AGENTIC
    reference = workspace.reference(reference_id.strip())
    if reference is None:
        return f"No positive or negative reference has the ID {reference_id}."
    if not deps.take("lookup_reference"):
        return "lookup_reference limit reached for this run."
    deadline = asyncio.get_running_loop().time() + max(0.0, deps.call.seconds - deps.elapsed())

    async def bootstrap(item: DiscoveryReference) -> None:
        await _bootstrap_traits(deps, item, deadline)

    report = await workspace.lookup_reference(reference, deadline=deadline, bootstrap=bootstrap)
    result = _reference_text(report)
    if workspace.preparation.sparse:
        result += "\nSparse catalog graph. Look for reviews and mixes around this reference."
    return result


async def _bootstrap_traits(
    deps: ToolDeps,
    reference: DiscoveryReference,
    deadline: float,
) -> None:
    workspace, search = deps.workspace, deps.toolbox.search
    if workspace is None or search is None or deps.calls["trait_search"] >= TRAIT_SEARCH_LIMIT:
        return
    if asyncio.get_running_loop().time() >= deadline or not deps.take("search_web"):
        return
    deps.calls["trait_search"] += 1
    deps.report()
    query = f'"{reference.artist}" "{reference.title}" music review'
    try:
        async with asyncio.timeout_at(deadline):
            hits = await search.search(query, count=2)
            for hit in hits:
                if deps.calls["trait_fetch"] >= TRAIT_FETCH_LIMIT or not deps.take("fetch_page"):
                    break
                deps.calls["trait_fetch"] += 1
                deps.report()
                cached = deps.state.pages.get(hit.url)
                if cached is None:
                    try:
                        cached = await read_page(deps.toolbox.fetch, hit.url, deps.toolbox.cache)
                    except FetchError:
                        continue
                    deps.state.pages[hit.url] = cached
                url, page = cached
                workspace.ingest_page(
                    url,
                    focused_text(page, [reference.artist, reference.title]),
                )
    except TimeoutError, SearchUnavailableError:
        return


def _candidate_text(number: int, report: CandidateReport) -> str:
    head = f"#{number} {report.artist} — {report.title}: "
    if report.confirmed:
        year = f", year {report.year}" if report.year else ""
        parts = [f"confirmed by {', '.join(report.confirmed_by)}{year}"]
    else:
        parts = ["not confirmed by the catalogs"]
    checked = [
        f"{source.url} {'names it' if source.matches else 'does not name it'}"
        for source in report.sources
    ]
    if checked:
        parts.append("source pages: " + "; ".join(checked))
    if report.cover_status:
        parts.append(f"cover attribution: {report.cover_status}")
    if report.listening_urls:
        parts.append("track pages: " + ", ".join(report.listening_urls))
    if report.audio_similarity is not None:
        parts.append(f"audio similarity {report.audio_similarity:.2f} ({report.audio_evidence})")
    return head + "; ".join(parts) + "."


async def verify_candidates(ctx: RunContext[ToolDeps], notes: list[int]) -> str:
    """Check noted candidates as the server will before publishing: catalogs, sources, audio.

    Only confirmed recordings can be published as verified results.

    Args:
        notes: Numbers of candidate notes, as record_candidate returned them.
    """
    deps = ctx.deps
    workspace = deps.workspace
    if workspace is None:
        return NOT_AGENTIC
    numbers = list(dict.fromkeys(notes))
    found = {number: note for number in numbers if (note := deps.note(number)) is not None}
    lines = [f"#{number} is not a note." for number in numbers if number not in found]
    if not found:
        return "\n".join(lines) or "No notes given."
    room = deps.room("verify_candidates")
    if room == 0:
        return "verify_candidates limit reached for this run; answer with what you have."
    batch = list(found.items())[:room]
    deps.take("verify_candidates", len(batch))
    reports = await workspace.verify([note for _, note in batch])
    lines += [
        _candidate_text(number, report) for (number, _), report in zip(batch, reports, strict=True)
    ]
    skipped = len(found) - len(batch)
    if skipped:
        lines.append(f"{skipped} note(s) not checked: verify_candidates limit reached.")
    return "\n".join(lines)


def _delegate_text(report: DelegateReport) -> str:
    if not report.candidates:
        reason = report.failure or "no candidates"
        return f"Strategy {report.strategy} returned nothing: {reason}."
    partial = f" (cut off: {report.failure})" if report.partial else ""
    best = sorted(report.candidates, key=lambda item: -(item.similarity_score or 0))
    shown = "\n".join(
        f"- {item.artist} — {item.title} ({item.similarity_score}, {item.confidence})"
        for item in best[:SHOWN_CANDIDATES]
    )
    return (
        f"Strategy {report.strategy} kept {len(report.candidates)} candidates{partial}; the "
        f"server merges them with your answer, so repeat one only to improve it. Best:\n{shown}"
    )


async def delegate_research(
    ctx: RunContext[ToolDeps], strategy: Strategy, profile: SonicProfile, brief: str = ""
) -> str:
    """Hand one research strategy to a separate researcher; several calls run in parallel.

    collaborators: credited collaborators, their projects and aliases. label_scene: labels,
    compilations, radio shows and mixes. traits: searches for the profile's traits, covers,
    remixes and samples.

    Args:
        strategy: The strategy to delegate; each one at most once.
        profile: The sonic profile the researcher should match.
        brief: Optional directions: paths to follow or avoid, what you already cover.
    """
    deps = ctx.deps
    workspace = deps.workspace
    if workspace is None:
        return NOT_AGENTIC
    if not deps.take("delegate_research"):
        return "delegate_research limit reached for this run."
    cost = ctx.usage.cost
    limits = delegate_limits(
        deps.state, deps.elapsed(), deps.call.seconds, float(cost) if cost is not None else None
    )
    return _delegate_text(await workspace.delegate(strategy, profile, brief, limits))
