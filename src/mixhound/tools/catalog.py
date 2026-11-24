from pydantic_ai import RunContext

from mixhound.services.dossier import describe_recording as describe
from mixhound.services.exclusions import history_key
from mixhound.services.identity import recording_key
from mixhound.services.ports import CatalogUnavailableError
from mixhound.services.run_trace import observe
from mixhound.tools.deps import ToolDeps


async def describe_recording(
    ctx: RunContext[ToolDeps], artist: str, title: str, version: str | None = None
) -> str:
    """Look a recording up in the music catalogs: identity, tags, credits, texts, relations.

    Each fact names its source; a recording no catalog knows may not exist as named.

    Args:
        artist: The credited artist.
        title: The recording title without version words.
        version: A version qualifier such as "live" or "remix", if any.
    """
    deps = ctx.deps
    deps.state.check()
    if deps.state.exclusions.was_shown({history_key(artist, title, version)}):
        observe(
            "candidate.history",
            artist=artist,
            title=title,
            stage="describe_recording",
            reason="Previously shown recording",
        )
        return "Previously shown recording. Find a new recording."
    if not deps.take("describe_recording"):
        return "describe_recording limit reached for this run."
    deps.state.catalog_research_attempts.add(recording_key(artist, title, qualifier=version))
    try:
        recording = await deps.toolbox.catalog.candidate(artist, title, version=version)
    except CatalogUnavailableError:
        return "The music catalogs are unavailable right now."
    if recording is None:
        return f"No catalog knows {artist} — {title}."
    deps.described.append((artist, title, version))
    if deps.state.ingest_graph_recording is not None:
        deps.state.ingest_graph_recording(recording)
    return describe(recording)
