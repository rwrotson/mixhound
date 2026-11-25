import json
import math
from dataclasses import dataclass
from uuid import UUID

from mixhound.memory.context import RunHistory
from mixhound.models.domain import DiscoveryRun, DiscoveryRunInput, DiscoveryTrack, SonicProfile
from mixhound.services.budgets import DEPTH_BUDGETS, DepthBudget
from mixhound.services.exclusions import (
    Exclusions,
    artist_recordings,
    history_key,
    identifier_keys,
    identity_keys,
)
from mixhound.services.identity import canonical_name, normalize
from mixhound.services.preparation import Preparation, compact_lead

MAX_FEEDBACK_ITEMS = 40
# The prompt names only the first excluded artists; record_candidate refuses the rest.
MAX_PROMPT_EXCLUDED_ARTISTS = 20
PRIORITY_SCALE = "priority 1 (minor) to 5 (decisive); it is weight, never a rating"
# Researched candidates asked for per published result, so the server has a choice; the
# server trims the research answer to this many before its own checks.
TARGET_PER_RESULT = 3


def research_target(desired_count: int, max_candidates: int, shares: int = 1) -> int:
    """How many researched candidates one research call should return."""
    return max(1, min(max_candidates, math.ceil(TARGET_PER_RESULT * desired_count / shares)))


def excluded_artists(run: DiscoveryRun, history: list[DiscoveryTrack]) -> list[str]:
    """Every artist name the server will drop: explicit ones, references, then newest history.

    Exact names only, as the server checks them (`screening.exclusion_reason`).
    """
    settings = run.input.settings
    names = list(settings.excluded_artists)
    if settings.exclude_reference_artists:
        names += [reference.artist for reference in run.input.references]
    if settings.exclude_previously_proposed_artists:
        names += [track.artist for track in reversed(history)]
    unique: dict[str, str] = {}
    for name in names:
        unique.setdefault(normalize(canonical_name(name)), _clip(name, 120))
    return [name for key, name in unique.items() if key]


def _clip(value: str | None, limit: int = 500) -> str:
    return (value or "").strip()[:limit]


def _feedback_weight(item: dict[str, object]) -> int:
    weight = 0
    if item.get("excluded") or item.get("avoid_similar") or item.get("reason"):
        weight += 2
    marked = item.get("weight")
    if item.get("polarity") in ("positive", "negative") and isinstance(marked, int):
        weight += marked
    return weight


def _bounded_feedback(feedback: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep the most informative, most recent feedback with clipped free text."""
    ranked = sorted(
        enumerate(feedback),
        key=lambda pair: (_feedback_weight(pair[1]), pair[0]),
        reverse=True,
    )[:MAX_FEEDBACK_ITEMS]
    bounded = []
    for _, item in sorted(ranked, key=lambda pair: pair[0]):
        copy = {key: value for key, value in item.items() if key != "audio"}
        for name in ("artist", "title"):
            copy[name] = _clip(str(copy.get(name) or ""), 120)
        if isinstance(copy.get("reason"), str):
            copy["reason"] = _clip(str(copy["reason"]), 250)
        tags = copy.get("tags")
        if isinstance(tags, list):
            copy["tags"] = [_clip(str(tag), 40) for tag in tags[:10]]
        bounded.append(copy)
    return bounded


def exclusions_from_history(
    history: RunHistory, run_input: DiscoveryRunInput | None = None
) -> Exclusions:
    """Recordings and artists proposed by earlier runs in scope."""
    blocked_upgrades = {
        key for prior in history.runs for track in prior.results for key in identity_keys(track)
    }
    if run_input is not None:
        blocked_upgrades.update(_excluded_feedback(run_input.feedback))
    upgrades = {
        key
        for prior in history.runs
        for track in prior.unverified_leads
        for key in identity_keys(track)
    }
    urls: dict[str, set[str]] = {}
    for track in history.tracks:
        for key in identity_keys(track) & upgrades:
            known = urls.setdefault(key, set())
            known.update(source.url for source in track.sources)
            known.update(link.url for link in track.listening_links)
            known.update(path.source_url for path in track.discovery_paths if path.source_url)
    return Exclusions(
        prior_artist_recordings=artist_recordings(
            history.tracks, lambda track: {normalize(canonical_name(track.artist))}
        ),
        prior_keys=frozenset(
            history_key(track.artist, track.title, track.version_qualifier)
            for track in history.tracks
        ),
        prior_urls={key: frozenset(values) for key, values in urls.items()},
        upgrade_keys=frozenset(upgrades - blocked_upgrades),
        prior_identifiers=frozenset(
            key
            for track in history.tracks
            for key in identifier_keys(track.external_recording_id, track.isrc)
        ),
    )


def _excluded_feedback(feedback: list[dict[str, object]]) -> set[str]:
    keys = set()
    for item in feedback:
        artist, title = item.get("artist"), item.get("title")
        version = item.get("version_qualifier")
        if item.get("excluded") and isinstance(artist, str) and isinstance(title, str):
            keys.add(history_key(artist, title, version if isinstance(version, str) else None))
            external, isrc = item.get("external_recording_id"), item.get("isrc")
            keys.update(
                identifier_keys(
                    external if isinstance(external, str) else None,
                    isrc if isinstance(isrc, str) else None,
                )
            )
    return keys


def _previous_profile(previous: list[DiscoveryRun], session_id: UUID) -> SonicProfile | None:
    runs = [
        old for old in previous if old.session_id == session_id and old.sonic_profile is not None
    ]
    return max(runs, key=lambda old: old.created_at).sonic_profile if runs else None


def _references(run: DiscoveryRun, preparation: Preparation | None) -> list[dict[str, object]]:
    facts = preparation.facts if preparation else {}
    references = []
    for r in run.input.references:
        if r.polarity == "neutral":
            continue
        item: dict[str, object] = {
            "id": str(r.id),
            "artist": _clip(r.artist, 120),
            "title": _clip(r.title, 120),
            "polarity": r.polarity,
            "priority": r.priority,
            "note": _clip(r.note, 250),
            "album": r.album,
            "year": r.year,
            "url": r.url,
            "version": r.version_qualifier,
        }
        known = facts.get(r.id)
        if known and known.tags:
            item["catalog_tags"] = known.tags
        if known and known.audio:
            item["audio"] = known.audio.describe()
        references.append(item)
    return references


@dataclass(frozen=True)
class StrategyShare:
    """A delegated strategy's search path, profile, pool and budget."""

    name: str
    description: str
    profile: SonicProfile | None
    pool: list[dict[str, object]]
    budget: DepthBudget
    # How many parallel searches split the run's target.
    shares: int


def build_context(
    run: DiscoveryRun,
    history: RunHistory,
    preparation: Preparation | None = None,
    share: StrategyShare | None = None,
) -> tuple[str, Exclusions]:
    """Return a compact prompt and validator context derived from persisted history.

    Pass a strategy share to build the delegated researcher's prompt.
    """
    tracks = history.tracks
    exclusions = exclusions_from_history(history, run.input)
    excluded = excluded_artists(run, tracks)
    settings = run.input.settings
    budget = share.budget if share else DEPTH_BUDGETS[settings.depth]
    target = research_target(
        settings.desired_count,
        budget.candidates,
        share.shares if share else 1,
    )
    references = _references(run, preparation)
    profile = share.profile if share else _previous_profile(history.runs, run.session_id)
    pool = share.pool if share else preparation.pool if preparation else []
    payload: dict[str, object] = {
        "instructions": _clip(run.input.instructions, 2000),
        "references": references,
        "settings": {
            "desired_count": settings.desired_count,
            "max_per_artist": settings.max_per_artist,
            "year_from": settings.year_from,
            "year_to": settings.year_to,
            "excluded_artists": excluded[:MAX_PROMPT_EXCLUDED_ARTISTS],
            "excluded_artist_count": len(excluded),
        },
        "budget": {"target": target, "candidates": budget.candidates, "minutes": settings.minutes},
        "feedback": _bounded_feedback(run.input.feedback),
        "previous_profile": profile.model_dump(mode="json", exclude={"version"})
        if profile
        else None,
        "candidate_pool": [compact_lead(item) if "score" in item else item for item in pool],
        "previous_recordings": len(exclusions.prior_keys),
    }
    if preparation is not None and preparation.sparse:
        payload["sparse"] = True
        payload["catalog_hint"] = "Look for reviews and mixes around sparsely linked references."
    if share is not None:
        del payload["previous_profile"]
        payload["profile"] = profile.model_dump(mode="json") if profile else None
        payload["strategy"] = {"name": share.name, "description": share.description}
    prompt = (
        f"Research recordings that sound like these references and return up to {target} "
        "scored candidates, best first. The server verifies them and publishes the best "
        f"{settings.desired_count}, so don't stop once you have {settings.desired_count}. "
        "Also include recordings you saw but did not research, marked researched: false. "
        f"Reference priority runs from {PRIORITY_SCALE}. In closest_reference_ids use only "
        "the IDs supplied in references; do not invent or replace reference IDs.\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    return prompt, exclusions
