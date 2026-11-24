from collections.abc import Collection
from dataclasses import dataclass, field
from uuid import UUID

from mixhound.models.domain import (
    DiscoveryResearchResult,
    DiscoveryRunInput,
    DiscoverySettings,
    DiscoveryTrack,
)
from mixhound.services.evidence.covers import needs_cover_evidence
from mixhound.services.evidence.credits import performer_keys
from mixhound.services.evidence.links import has_sonic_evidence
from mixhound.services.evidence.screening import Rejection
from mixhound.services.exclusions import NO_EXCLUSIONS, Exclusions
from mixhound.services.identity import canonical_name, core_title, fold, normalize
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


def _release(track: DiscoveryTrack) -> str:
    return fold(track.album or "")


def _composition(track: DiscoveryTrack) -> str:
    return core_title(track.original_title or track.title)


def _diverse_order(
    tracks: list[DiscoveryTrack], history: Collection[DiscoveryTrack]
) -> list[DiscoveryTrack]:
    artists = {key for track in history for key in performer_keys(track)}
    releases = {_release(track) for track in history}
    compositions = {_composition(track) for track in history}
    ordered: list[DiscoveryTrack] = []
    pending = tracks.copy()
    while pending:
        threshold = max(map(_rank_score, pending)) - 5
        close = [track for track in pending if _rank_score(track) >= threshold]
        best = max(
            close,
            key=lambda track: (
                not bool(performer_keys(track) & artists),
                bool(_release(track)) and _release(track) not in releases,
                _composition(track) not in compositions,
                _rank_score(track),
            ),
        )
        ordered.append(best)
        pending.remove(best)
        artists.update(performer_keys(best))
        releases.add(_release(best))
        compositions.add(_composition(best))
    return ordered


@dataclass
class _Publication:
    settings: DiscoverySettings
    confirmed: Collection[UUID]
    covers: Collection[UUID]
    trace: bool = True
    history: Collection[DiscoveryTrack] | None = None
    no_repeat: bool = False
    rejections: list[Rejection] = field(default_factory=list)
    per_artist: dict[str, int] = field(default_factory=dict)

    def artists(self, track: DiscoveryTrack) -> set[str]:
        if self.history is None:
            return {normalize(canonical_name(track.artist))}
        return performer_keys(track)

    def full(self, track: DiscoveryTrack) -> bool:
        limit = 1 if self.no_repeat else self.settings.max_per_artist
        return any(self.per_artist.get(artist, 0) >= limit for artist in self.artists(track))

    def keep(self, track: DiscoveryTrack, action: str) -> None:
        for artist in self.artists(track):
            self.per_artist[artist] = self.per_artist.get(artist, 0) + 1
        if self.trace:
            observe_candidate("candidate.disposition", track, action=action)

    def reject(self, track: DiscoveryTrack, reason: str, action: str) -> None:
        if self.trace:
            observe_candidate("candidate.disposition", track, action=action, reason=reason)
        self.rejections.append(Rejection(track.artist, track.title, reason, action, track.id))

    def gap(self, track: DiscoveryTrack) -> str | None:
        if track.id not in self.confirmed:
            return "Identity not confirmed by an independent source"
        if gap := publication_gap(track, self.settings):
            return gap
        if needs_cover_evidence(track) and track.id not in self.covers:
            return "Cover attribution not confirmed by an independent source"
        if track.missing_conditions:
            return "Missing evidence: " + ", ".join(track.missing_conditions)
        return None

    def split(
        self, tracks: list[DiscoveryTrack]
    ) -> tuple[list[DiscoveryTrack], list[DiscoveryTrack]]:
        verified: list[DiscoveryTrack] = []
        leads: list[DiscoveryTrack] = []
        for track in tracks:
            gap = self.gap(track)
            if self.trace:
                observe_candidate(
                    "candidate.evidence_verdict",
                    track,
                    verdict="verified" if gap is None else "unverified",
                    gap=gap,
                )
            if gap is None:
                track.verification = "verified"
                verified.append(track)
            else:
                if self.history is not None or track.verification == "verified":
                    self.rejections.append(
                        Rejection(track.artist, track.title, gap, "demoted", track.id)
                    )
                track.verification = "unverified"
                leads.append(track)
        return verified, leads

    def apply(self, result: DiscoveryResearchResult, exclusions: Exclusions) -> list[Rejection]:
        verified, leads = self.split(result.results + result.unverified_leads)
        ordered = (
            sorted(verified, key=_rank_score, reverse=True)
            if self.history is None
            else _diverse_order(verified, self.history)
        )
        published: list[DiscoveryTrack] = []
        for track in ordered:
            if self.full(track):
                reason = "More recordings by this artist than allowed"
            elif len(published) >= self.settings.desired_count:
                reason = "More verified results than requested"
            else:
                self.keep(track, "published")
                published.append(track)
                continue
            self.reject(track, reason, "demoted")
            track.verification = "unverified"
            leads.insert(0, track)

        kept_leads: list[DiscoveryTrack] = []
        for track in sorted(leads, key=_rank_score, reverse=True):
            if exclusions.is_upgrade(track):
                self.reject(track, "Previously shown lead", "dropped")
            elif self.full(track):
                self.reject(track, "More recordings by this artist than allowed", "dropped")
            else:
                self.keep(track, "lead")
                kept_leads.append(track)
        result.results, result.unverified_leads = published, kept_leads
        return self.rejections


def publish_result(
    result: DiscoveryResearchResult,
    run_input: DiscoveryRunInput,
    confirmed: Collection[UUID],
    exclusions: Exclusions = NO_EXCLUSIONS,
    *,
    covers: Collection[UUID] = (),
) -> list[Rejection]:
    """Decide verified results and leads using independently confirmed evidence."""
    return _Publication(run_input.settings, confirmed, covers).apply(result, exclusions)


@dataclass(frozen=True)
class DeepPublication:
    """Verified identities and diversity policy shared by preview and publication."""

    history: Collection[DiscoveryTrack]
    confirmed: Collection[UUID]
    covers: Collection[UUID]
    no_repeat: bool
    trace: bool

    def apply(
        self, result: DiscoveryResearchResult, settings: DiscoverySettings, exclusions: Exclusions
    ) -> list[Rejection]:
        """Rank Deep results within the same evidence and publication limits."""
        return _Publication(
            settings, self.confirmed, self.covers, self.trace, self.history, self.no_repeat
        ).apply(result, exclusions)
