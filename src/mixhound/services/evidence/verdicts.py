from collections.abc import Collection
from uuid import UUID

from mixhound.models.domain import (
    DiscoveryResearchResult,
    DiscoveryRunInput,
    DiscoverySettings,
    DiscoveryTrack,
)
from mixhound.services.evidence.covers import needs_cover_evidence
from mixhound.services.evidence.links import has_sonic_evidence
from mixhound.services.evidence.screening import Rejection
from mixhound.services.exclusions import NO_EXCLUSIONS, Exclusions
from mixhound.services.identity import canonical_name, normalize
from mixhound.services.run_trace import observe_candidate

# Below this similarity estimate a candidate is shown only as a lead.
MIN_VERIFIED_SCORE = 40


def publication_gap(track: DiscoveryTrack, settings: DiscoverySettings) -> str | None:
    """Return why a recording cannot be published as a verified result."""
    if not track.researched:
        return "Not researched"
    if track.year is None and (settings.year_from is not None or settings.year_to is not None):
        return "Year not confirmed"
    return _evidence_gap(track) or _rationale_gap(track)


def _evidence_gap(track: DiscoveryTrack) -> str | None:
    """Return what evidence a verified result lacks."""
    if not any(
        source.reachable is True and source.matches_recording is True and source.claim.strip()
        for source in track.sources
    ):
        return "Verified result lacks recording evidence"
    if not has_sonic_evidence(track):
        return "No sonic evidence"
    return None


def _rationale_gap(track: DiscoveryTrack) -> str | None:
    """Return what the musical rationale of a verified result lacks."""
    if not track.similarities or track.similarity_score is None:
        return "Verified result lacks musical rationale"
    if track.similarity_score < MIN_VERIFIED_SCORE:
        return "Similarity below threshold"
    return None


def _rank_score(track: DiscoveryTrack) -> int:
    return track.similarity_score or 0


def _split_verified(
    result: DiscoveryResearchResult,
    settings: DiscoverySettings,
    confirmed: Collection[UUID],
    rejections: list[Rejection],
    covers: Collection[UUID],
) -> tuple[list[DiscoveryTrack], list[DiscoveryTrack]]:
    """Mark each candidate verified or a lead, noting demoted ones; return both lists."""
    verified: list[DiscoveryTrack] = []
    leads: list[DiscoveryTrack] = []
    for track in result.results + result.unverified_leads:
        gap = None if track.id in confirmed else "Identity not confirmed by an independent source"
        if gap is None:
            gap = publication_gap(track, settings)
        if gap is None and needs_cover_evidence(track) and track.id not in covers:
            gap = "Cover attribution not confirmed by an independent source"
        observe_candidate(
            "candidate.evidence_verdict",
            track,
            verdict="verified" if gap is None else "unverified",
            gap=gap,
        )
        if gap is None:
            track.verification = "verified"
            verified.append(track)
            continue
        if track.verification == "verified":
            rejections.append(Rejection(track.artist, track.title, gap, "demoted"))
        track.verification = "unverified"
        leads.append(track)
    return verified, leads


def publish_result(
    result: DiscoveryResearchResult,
    run_input: DiscoveryRunInput,
    confirmed: Collection[UUID],
    exclusions: Exclusions = NO_EXCLUSIONS,
    *,
    covers: Collection[UUID] = (),
) -> list[Rejection]:
    """Decide verified results and leads from server-side evidence.

    A candidate is verified when the server confirmed its identity (`confirmed`) and it has
    a similarity score of at least MIN_VERIFIED_SCORE with reasons. Results are ranked
    by that score, limited to `max_per_artist` per artist and to `desired_count`.
    """
    settings = run_input.settings
    rejections: list[Rejection] = []
    verified, leads = _split_verified(result, settings, confirmed, rejections, covers)
    verified.sort(key=_rank_score, reverse=True)
    per_artist: dict[str, int] = {}
    published: list[DiscoveryTrack] = []
    for track in verified:
        artist = normalize(canonical_name(track.artist))
        if per_artist.get(artist, 0) >= settings.max_per_artist:
            reason = "More recordings by this artist than allowed"
        elif len(published) >= settings.desired_count:
            reason = "More verified results than requested"
        else:
            per_artist[artist] = per_artist.get(artist, 0) + 1
            observe_candidate("candidate.disposition", track, action="published")
            published.append(track)
            continue
        observe_candidate("candidate.disposition", track, action="demoted", reason=reason)
        rejections.append(Rejection(track.artist, track.title, reason, "demoted"))
        track.verification = "unverified"
        leads.insert(0, track)

    kept_leads: list[DiscoveryTrack] = []
    for track in sorted(leads, key=_rank_score, reverse=True):
        if exclusions.is_upgrade(track):
            observe_candidate(
                "candidate.disposition",
                track,
                action="dropped",
                reason="Previously shown lead",
            )
            rejections.append(
                Rejection(track.artist, track.title, "Previously shown lead", "dropped")
            )
            continue
        artist = normalize(canonical_name(track.artist))
        if per_artist.get(artist, 0) >= settings.max_per_artist:
            observe_candidate(
                "candidate.disposition",
                track,
                action="dropped",
                reason="More recordings by this artist than allowed",
            )
            rejections.append(
                Rejection(
                    track.artist,
                    track.title,
                    "More recordings by this artist than allowed",
                    "dropped",
                ),
            )
            continue
        per_artist[artist] = per_artist.get(artist, 0) + 1
        observe_candidate("candidate.disposition", track, action="lead")
        kept_leads.append(track)
    result.results, result.unverified_leads = published, kept_leads
    return rejections
