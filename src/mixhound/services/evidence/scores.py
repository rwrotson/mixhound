from collections.abc import Collection, Mapping, Sequence
from uuid import UUID

from mixhound.models.domain import DiscoveryTrack
from mixhound.models.scoring import ScoringWeights
from mixhound.services.graph.build import RECORDING, entity_ids
from mixhound.services.graph.model import Graph
from mixhound.services.graph.rank import rank
from mixhound.services.identity import fold, identity_matches, name_variants
from mixhound.services.listening import wanted
from mixhound.services.ports import CatalogId, CatalogRecording
from mixhound.services.run_trace import observe_candidate

WEB_NOVELTY_BONUS = 5


def _graph_matches(
    graph: Graph, track: DiscoveryTrack, recording: CatalogRecording | None
) -> list[str]:
    ids = (
        set(entity_ids(recording.entity_facts.entity))
        if recording and recording.entity_facts
        else set()
    )
    if track.external_recording_id and track.external_recording_id.startswith("mbid:"):
        ids.add(
            CatalogId("musicbrainz_recording", track.external_recording_id.removeprefix("mbid:"))
        )
    if track.isrc:
        ids.add(CatalogId("isrc", track.isrc))
    namespaces = {item.namespace for item in ids}
    identity = wanted(track)
    artists = {
        fold(name)
        for artist in (identity.artist, identity.alternates[0])
        if artist
        for name in name_variants(artist)
    }
    by_id, by_name = [], []
    for key, node in graph.nodes.items():
        entity = node.entity
        if entity.kind is not RECORDING:
            continue
        known = set(entity_ids(entity))
        if known & ids:
            by_id.append(key)
        elif (
            entity.artist
            and not any(item.namespace in namespaces for item in known)
            and any(fold(name) in artists for name in name_variants(entity.artist))
            and identity_matches(entity.artist, entity.name, identity)
        ):
            by_name.append(key)
    return by_id or by_name


def _weighted_score(signals: tuple[tuple[int | None, float], ...]) -> float | None:
    available = [(score, weight) for score, weight in signals if score is not None]
    total = sum(weight for _, weight in available)
    if not total:
        return None
    return sum(score * weight for score, weight in available) / total


def selection_score(track: DiscoveryTrack, weights: ScoringWeights) -> float:
    """Rank measured previews alongside the original research estimate."""
    estimate = track.llm_score if track.llm_score is not None else track.similarity_score
    if track.audio_similarity is not None:
        score = _weighted_score(
            ((estimate, weights.llm_weight), (track.audio_similarity, weights.audio_weight))
        )
        if score is not None:
            return score
    return estimate or 0


def _combined_score(track: DiscoveryTrack, weights: ScoringWeights, web_only: bool) -> int | None:
    score = _weighted_score(
        (
            (track.llm_score, weights.llm_weight),
            (track.graph_score, weights.graph_weight),
            (track.audio_similarity, weights.audio_weight),
        )
    )
    if score is None:
        return None
    return min(100, round(score + (WEB_NOVELTY_BONUS if web_only else 0)))


def score_tracks(
    tracks: Sequence[DiscoveryTrack],
    graph: Graph,
    recordings: Mapping[UUID, CatalogRecording],
    web_finds: Collection[UUID],
    weights: ScoringWeights,
) -> set[UUID]:
    """Store component and final scores and return the IDs of web-only discoveries."""
    if not tracks:
        return set()
    scores = {
        lead.key: lead.score
        for lead in rank(graph)
        if graph.nodes[lead.key].entity.kind is RECORDING
    }
    strongest = max(scores.values(), default=1.0)
    web_only: set[UUID] = set()
    for track in tracks:
        matches = _graph_matches(graph, track, recordings.get(track.id))
        score = max((scores[key] for key in matches if key in scores), default=None)
        track.graph_score = round(100 * (score / strongest)) if score is not None else None
        if not matches and track.id in web_finds:
            web_only.add(track.id)
        track.similarity_score = _combined_score(track, weights, track.id in web_only)
        observe_candidate(
            "candidate.score",
            track,
            matches=matches,
            graph_raw=score,
            graph_normalizer=strongest,
            llm=track.llm_score,
            graph=track.graph_score,
            audio=track.audio_similarity,
            weights=weights,
            novelty=track.id in web_only,
            score=track.similarity_score,
        )
    return web_only
