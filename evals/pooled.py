import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, Field, TypeAdapter

from evals import summary
from mixhound.models.domain import DiscoveryRun, DiscoverySession, DiscoveryTrack
from mixhound.models.investigation_research import InvestigationResearch, Origin
from mixhound.services.audio_features import PULSE_BOUNDS
from mixhound.services.evidence.credits import credit_names
from mixhound.services.exclusions import identity_keys, metadata_key
from mixhound.services.identity import fold

type Verdict = Literal["pass", "fail", "missing"]
CONDITIONS = {
    "covers": (
        "exact_version",
        "documented_cover_different_performer",
        "known_original_song",
        "female_lead_vocals",
        "tempo_60_to_90",
        "electronic_arrangement",
        "different_reference_composition",
        "exclude_reference_artists",
        "exclude_deek",
        "exclude_anika",
        "exclude_htrk_covers",
        "exclude_male_vocals",
        "exclude_pop_covers",
    ),
    "psych": ("requested_era", "exclude_reference_artists"),
    "noch": (
        "instrumental",
        "russia_ussr_cis_connection",
        "requested_era",
        "exclude_reference_artists",
    ),
    "slowcore-strict": (
        "strict_slowcore",
        "exclude_pop",
        "exclude_americana_country",
        "requested_era",
        "exclude_reference_artists",
    ),
}


class Grade(BaseModel):
    """A recording's relevance and supported verdicts from the blind review."""

    relevance: Verdict
    conditions: dict[str, Verdict] = Field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class SavedRun:
    case: str
    variant: str
    step: int
    run: DiscoveryRun
    research: InvestigationResearch | None


def _read_runs(root: Path) -> Iterable[SavedRun]:
    for path in sorted(root.glob("*/*/store/sessions/*.json")):
        session = DiscoverySession.model_validate_json(path.read_bytes())
        store = path.parents[1]
        for step, run_id in enumerate(session.run_ids, 1):
            run = DiscoveryRun.model_validate_json((store / "runs" / f"{run_id}.json").read_bytes())
            if run.finished_at is None:
                continue
            artifact = (
                store
                / "investigations"
                / str(session.investigation_id)
                / "research"
                / f"{run_id}.json"
            )
            research = (
                InvestigationResearch.model_validate_json(artifact.read_bytes())
                if artifact.is_file()
                else None
            )
            yield SavedRun(session.name, path.parents[3].name, step, run, research)


def _all_tracks(saved: SavedRun) -> list[DiscoveryTrack]:
    return saved.run.results + saved.run.unverified_leads


def _group_ids(runs: list[SavedRun]) -> dict[UUID, str]:
    groups: dict[str, set[str]] = {}
    track_keys: dict[UUID, str] = {}
    for saved in runs:
        for track in _all_tracks(saved):
            keys = {f"{saved.case}:{key}" for key in identity_keys(track)}
            merged = keys.union(*(groups.get(key, set()) for key in keys))
            groups.update(dict.fromkeys(merged, merged))
            track_keys[track.id] = min(keys)
    return {
        track: sha256(min(groups[key]).encode()).hexdigest()[:16]
        for track, key in track_keys.items()
    }


def _evidence(track: DiscoveryTrack) -> set[tuple[str, str]]:
    return {
        (source.url, excerpt)
        for source in track.sources
        if source.matches_recording is not False
        for excerpt in (source.cover_quote or "", source.sonic_excerpt or "")
    } | {(link.url, "") for link in track.listening_links if link.reachable is not False}


def _recordings(runs: list[SavedRun], ids: dict[UUID, str]) -> Iterable[dict[str, object]]:
    groups: dict[tuple[str, str], list[DiscoveryTrack]] = defaultdict(list)
    for saved in runs:
        for track in _all_tracks(saved):
            groups[(saved.case, ids[track.id])].append(track)
    for (case, identifier), tracks in sorted(groups.items()):
        yield {
            "case": case,
            "id": identifier,
            "credits_and_recordings": sorted(
                {
                    (track.artist, track.title, track.version_qualifier or "", track.album or "")
                    for track in tracks
                }
            ),
            "evidence": sorted({item for track in tracks for item in _evidence(track)}),
            "preview_bpms": sorted(
                {
                    features["tempo"]
                    for track in tracks
                    if (features := track.audio_features)
                    and features.get("pulse", 0) >= PULSE_BOUNDS[1]
                    and features.get("tempo", 0) > 0
                }
            ),
        }


def _origins(saved: SavedRun, track: DiscoveryTrack) -> set[Origin]:
    if saved.research is None:
        return set()
    provenance = saved.research.exploration.provenance
    keys = identity_keys(track) | {metadata_key(track)}
    return {origin for key in keys for origin in provenance.get(key, ())}


def _providers(track: DiscoveryTrack, origins: set[Origin]) -> set[str]:
    paths = {path.source_url for path in track.discovery_paths}
    hosts = {urlsplit(url).hostname for url in paths | {origin.url for origin in origins} if url}
    return {host.removeprefix("www.") for host in hosts if host}


@dataclass
class _History:
    tracks: set[str] = field(default_factory=set)
    artists: set[str] = field(default_factory=set)
    releases: set[str] = field(default_factory=set)


def _artists(track: DiscoveryTrack) -> set[str]:
    return {fold(name) for name in track.artist_credits} or credit_names(track.artist)


def _condition_counts(saved: SavedRun, grades: list[Grade]) -> dict[str, dict[str, int]]:
    return {
        condition: dict(Counter(grade.conditions.get(condition, "missing") for grade in grades))
        for condition in CONDITIONS.get(saved.case, ())
    }


def _measure(
    saved: SavedRun,
    ids: dict[UUID, str],
    assessments: dict[str, Grade],
    history: _History,
) -> dict[str, object]:
    run = saved.run
    tracks = run.results
    keys = [ids[track.id] for track in tracks]
    grades = [assessments.get(key, Grade(relevance="missing")) for key in keys]
    relevant = [
        track for track, grade in zip(tracks, grades, strict=True) if grade.relevance == "pass"
    ]
    artists = Counter(name for track in tracks for name in _artists(track))
    releases = Counter(fold(track.album) for track in tracks if track.album)
    prior_artist_matches = sum(bool(_artists(track) & history.artists) for track in tracks)
    providers: Counter[str] = Counter()
    exclusive: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    sole_routes: Counter[str] = Counter()
    for track in relevant:
        if ids[track.id] not in history.tracks:
            origins = _origins(saved, track)
            hosts = _providers(track, origins)
            methods = {origin.route for origin in origins}
            providers.update(hosts or {"missing"})
            routes.update(methods or {"missing"})
            if len(hosts) == 1:
                exclusive.update(hosts)
            if len(methods) == 1:
                sole_routes.update(methods)
    figures: dict[str, object] = {
        **summary.metrics(run),
        "case": saved.case,
        "variant": saved.variant,
        "step": saved.step,
        "id": str(run.id),
        "status": run.status,
        "failure": run.failure_code,
        "partial": run.partial,
        "desired_count": run.input.settings.desired_count,
        "elapsed_seconds": round((run.finished_at - run.created_at).total_seconds(), 2)
        if run.finished_at
        else None,
        "new_relevant_recordings": len({ids[track.id] for track in relevant} - history.tracks),
        "new_relevant_artists": len(
            {name for track in relevant for name in _artists(track)} - history.artists
        ),
        "repeated_artist_credits_within_run": sum(count - 1 for count in artists.values()),
        "tracks_with_prior_artists": prior_artist_matches,
        "repeated_release_credits_within_run": sum(count - 1 for count in releases.values()),
        "tracks_with_prior_releases": sum(releases[release] for release in history.releases),
        "precision_at_10_confirmed": sum(grade.relevance == "pass" for grade in grades[:10]) / 10,
        "missing_relevance_at_10": sum(grade.relevance == "missing" for grade in grades[:10]),
        "retrieval": (
            {name: counts.model_dump() for name, counts in run.metrics.verification_routes.items()}
            if run.metrics
            else {}
        ),
        "conditions": _condition_counts(saved, grades),
        "artist_cap": "missing"
        if not artists
        else ("fail" if max(artists.values()) > run.input.settings.max_per_artist else "pass"),
        "discovery_routes_new_relevant": dict(routes),
        "sole_discovery_routes_new_relevant": dict(sole_routes),
        "discovery_sources_new_relevant": dict(providers),
        "sole_discovery_sources_new_relevant": dict(exclusive),
    }
    history.tracks.update(keys)
    history.artists.update(artists)
    history.releases.update(releases)
    return figures


def main() -> None:
    """Export recordings for blind grading, or join grades to the saved runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--grades", type=Path)
    args = parser.parse_args()
    runs = list(_read_runs(args.runs))
    ids = _group_ids(runs)
    if args.grades is None:
        data: object = list(_recordings(runs, ids))
    else:
        grades = TypeAdapter(dict[str, Grade]).validate_json(args.grades.read_bytes())
        history: dict[tuple[str, str], _History] = defaultdict(_History)
        data = [
            _measure(saved, ids, grades, history[(saved.case, saved.variant)]) for saved in runs
        ]
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
