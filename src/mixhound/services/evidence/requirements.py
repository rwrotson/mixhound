from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from mixhound.models.domain import DiscoveryRunInput, DiscoveryTrack
from mixhound.services.audio_features import PULSE_BOUNDS
from mixhound.services.evidence.credits import credit_names
from mixhound.services.identity import core_title, fold
from mixhound.services.ports import CatalogRecording

_COVER = re.compile(r"\b(?:covers?|кавер\w*)\b")
_VOCALS = re.compile(r"\b(?:female|woman|women) (?:lead )?(?:vocals?|singers?|voices?)\b")
_MALE = re.compile(r"\b(?:male|man|men) (?:(?:lead|backing) )?(?:vocals?|singers?|voices?)\b")
_NO_LEAD = re.compile(r"\b(?:instrumental (?:version|take|arrangement)|no (?:lead )?vocals)\b")
_ELECTRONIC = re.compile(
    r"\b(?:electronic|synth(?:esizer)?[ -](?:led|driven|based)|drum machine)\b"
)
_ACOUSTIC = re.compile(r"\b(?:acoustic arrangement|entirely acoustic|all acoustic|unplugged)\b")
_POP = re.compile(r"\bpop[ -](?:style|styled|arrangement|covers?|rendition)\b")
_TEMPO = re.compile(r"\b(\d{2,3})\s*(?:[\u2013\u2014-]|to|and)\s*(\d{2,3})\s*bpm\b", re.IGNORECASE)
_BPM = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*bpm\b", re.IGNORECASE)
_NEGATIVE = re.compile(r"\b(?:no|not|exclude|excluding|avoid|without|never|don t)\b")
_YEAR = r"(?:19|20)\d\d"
_ORIGINAL = re.compile(
    r"\boriginal(?: song| recording| composition)? (?:must be |has to be |should be )?"
    r"(?:by (?P<artist>[^.!?;\n]+)|(?:from |released )?(?P<bound>before |after |in )?"
    rf"(?P<year>{_YEAR})(?:\s*(?:[-\u2013\u2014]|to)\s*(?P<last>{_YEAR}))?)",
    re.IGNORECASE,
)
_ORIGINAL_TITLE = re.compile(
    r"\boriginal (?:song|recording|composition) (?:must be |should be |titled |called )"
    r"""["“']([^"”']+)["”']""",
    re.IGNORECASE,
)
_ORIGINAL_CONDITION = re.compile(
    r"\boriginal (?:song|recording|composition) (?:must|has to|needs to) [^.!?;\n]+",
    re.IGNORECASE,
)
_ORIGINAL_DATE = re.compile(
    rf"\boriginal(?:ly| (?:song|recording|version)(?: was)?) released in ({_YEAR})\b",
    re.IGNORECASE,
)
_ORIGINAL_SUBJECT = re.compile(r"(?:^original\b|\bthe original\b|\boriginally\b)")
_CLAUSE = re.compile(r"(?<=[.!?;])\s+|\s+(?:whereas|while|but)\s+", re.IGNORECASE)
_LABEL = re.compile(r"\b(?:deek(?: recordings| records| label)?|label deek)\b")
_PREFERENCES = {
    "dub production": re.compile(r"\b(?:dub|dubby)\b"),
    "sparsity": re.compile(r"\b(?:sparse|minimal(?:ist)?|stripped back)\b"),
    "mood": re.compile(r"\b(?:haunting|nocturnal|melancholic|dreamy|eerie|bleak|moody)\b"),
}


def _asserted(pattern: re.Pattern[str], text: str) -> bool:
    return any(
        not _NEGATIVE.search(text[max(0, match.start() - 28) : match.start()])
        for match in pattern.finditer(text)
    )


@dataclass(frozen=True)
class Requirements:
    """The supported musical conditions extracted from the request once per run."""

    cover: bool
    female: bool
    electronic: bool
    bpm: tuple[int, int] | None
    compositions: frozenset[str]
    anika: bool
    htrk: bool
    deek: bool
    male: bool
    pop: bool
    original_artist: str | None
    original_title: str | None
    other_original_conditions: tuple[str, ...]
    original_years: tuple[int, int] | None
    preferred: tuple[str, ...]
    era: tuple[int, int] | None
    no_repeat: bool

    @classmethod
    def from_input(
        cls, run_input: DiscoveryRunInput, references: Iterable[CatalogRecording] = ()
    ) -> Requirements:
        """Extract explicit constraints and supported ranking preferences."""
        brief = f"{run_input.instructions}\n{run_input.message}"
        text = fold(brief)
        parts = [fold(part) for part in re.split(r"[;.!?\n]", brief)]
        tempo = _TEMPO.search(brief)
        original_artist, original_title, years, other = _original_requirements(brief)
        cover = any(_asserted(_COVER, part) for part in parts if not _NEGATIVE.search(part[:32]))
        excluded = " ".join(part for part in parts if _NEGATIVE.search(part))
        era = re.search(
            rf"\b({_YEAR})\s*(?:[\u2013\u2014-]|to)\s*({_YEAR})\b", _ORIGINAL.sub("", brief)
        )
        return cls(
            cover,
            _asserted(_VOCALS, text),
            _asserted(_ELECTRONIC, text),
            (min(int(tempo[1]), int(tempo[2])), max(int(tempo[1]), int(tempo[2])))
            if tempo
            else None,
            _reference_compositions(run_input, references)
            if cover
            and re.search(
                r"\b(?:same (?:songs|compositions)|already represented|"
                r"reference (?:songs|compositions)|different (?:songs|compositions))\b",
                text,
            )
            else frozenset(),
            bool(re.search(r"\banika\b", excluded)),
            bool(re.search(r"\bhtrk\b", excluded)),
            bool(_LABEL.search(excluded)),
            bool(_MALE.search(excluded)),
            bool(_POP.search(excluded)),
            original_artist,
            original_title,
            other,
            years,
            tuple(name for name, pattern in _PREFERENCES.items() if _asserted(pattern, text)),
            (int(era[1]), int(era[2])) if era else None,
            "no repeat artists" in text,
        )

    def evaluate(
        self,
        track: DiscoveryTrack,
        recording: CatalogRecording | None,
        excerpts: Sequence[str],
        *,
        cover_confirmed: bool,
    ) -> str | None:
        """Record missing conditions and return a supported contradiction, if any."""
        facts = recording.entity_facts if recording is not None else None
        labels = (
            [
                fold(relation.target.name)
                for relation in facts.relations
                if relation.kind == "label" and relation.sources
            ]
            if facts
            else []
        )
        scoped = list(excerpts)
        if facts:
            scoped.extend(
                item.body for item in facts.texts if item.scope == "recording" and item.sources
            )
            scoped.extend(
                f"{item.role} {item.detail or ''}"
                for item in facts.credits
                if item.scope == "recording" and item.sources
            )
            scoped.extend(
                f"{item.value} BPM"
                for item in facts.attributes
                if item.field in {"tempo", "bpm"} and item.sources
            )
        clauses = [clause for item in scoped for clause in _CLAUSE.split(item)]
        performance = [clause for clause in clauses if not _ORIGINAL_SUBJECT.search(fold(clause))]
        phrases = [fold(item) for item in performance]
        tempo = _tempos(performance, track)
        composition = core_title(track.original_title or track.title)
        artists = credit_names(track.artist) | {fold(name) for name in track.artist_credits}
        male = any(_asserted(_MALE, part) for part in phrases)
        female = any(_asserted(_VOCALS, part) for part in phrases)
        electronic = any(_asserted(_ELECTRONIC, part) for part in phrases)
        acoustic = any(_asserted(_ACOUSTIC, part) for part in phrases)
        instrumental = any(_NO_LEAD.search(part) for part in phrases)
        original_year = _documented_original_year(track, recording)
        if original_year is None and cover_confirmed:
            original_year = next(
                (int(match[1]) for clause in clauses if (match := _ORIGINAL_DATE.search(clause))),
                None,
            )
        checks: tuple[tuple[str, Literal["missing", "contradiction"] | None], ...] = (
            (
                "Composition already represented by a reference",
                _excluded(composition in self.compositions),
            ),
            ("Excluded performer Anika", _excluded(self.anika and "anika" in artists)),
            (
                "Excluded HTRK cover",
                _excluded(
                    self.htrk and ("htrk" in artists or fold(track.original_artist or "") == "htrk")
                ),
            ),
            (
                "Excluded Deek label",
                _excluded(
                    self.deek
                    and (
                        any(_LABEL.fullmatch(label) for label in labels)
                        or any(
                            re.search(r"\b(?:released (?:by|on)|label) deek\b", part)
                            for part in phrases
                        )
                    )
                ),
            ),
            (
                "Excluded pop-style cover",
                _excluded(self.pop and any(_asserted(_POP, part) for part in phrases)),
            ),
            (
                "Cover must be by a different performer",
                _excluded(
                    self.cover
                    and cover_confirmed
                    and bool(artists & credit_names(track.original_artist or ""))
                ),
            ),
            (
                "Documented cover and original work",
                _condition(
                    self.cover,
                    cover_confirmed and bool(track.original_artist and track.original_title),
                ),
            ),
            ("Female lead vocals", _condition(self.female, female, male or instrumental)),
            ("Excluded male vocals", _excluded(self.male and male)),
            ("Electronic arrangement", _condition(self.electronic, electronic, acoustic)),
            (
                "Requested BPM range",
                _condition(
                    self.bpm is not None,
                    bool(tempo),
                    bool(
                        self.bpm and any(not self.bpm[0] <= value <= self.bpm[1] for value in tempo)
                    ),
                ),
            ),
            (
                "Requested original performer",
                _condition(
                    self.original_artist is not None,
                    cover_confirmed and bool(track.original_artist),
                    bool(
                        self.original_artist
                        and cover_confirmed
                        and track.original_artist
                        and fold(track.original_artist) != fold(self.original_artist)
                    ),
                ),
            ),
            (
                "Requested original composition",
                _condition(
                    self.original_title is not None,
                    cover_confirmed and bool(track.original_title),
                    bool(
                        self.original_title
                        and cover_confirmed
                        and track.original_title
                        and fold(track.original_title) != fold(self.original_title)
                    ),
                ),
            ),
            (
                "Requested original release era",
                _condition(
                    self.original_years is not None,
                    original_year is not None,
                    bool(
                        self.original_years
                        and original_year is not None
                        and not self.original_years[0] <= original_year <= self.original_years[1]
                    ),
                ),
            ),
        )
        track.missing_conditions = [
            *(label for label, status in checks if status == "missing"),
            *self.other_original_conditions,
        ]
        if track.similarity_score is not None:
            preferred = sum(
                any(_asserted(_PREFERENCES[name], part) for part in phrases)
                for name in self.preferred
            )
            preferred += bool(self.era and track.year and self.era[0] <= track.year <= self.era[1])
            track.similarity_score = min(100, track.similarity_score + preferred)
        return next((label for label, status in checks if status == "contradiction"), None)


def _reference_compositions(
    run_input: DiscoveryRunInput, recordings: Iterable[CatalogRecording]
) -> frozenset[str]:
    titles = {core_title(ref.title) for ref in run_input.references}
    for recording in recordings:
        if recording.entity_facts is not None:
            titles.update(
                core_title(item.target.name)
                for item in recording.entity_facts.relations
                if item.kind == "cover_of" and item.scope == "recording" and item.sources
            )
    return frozenset(titles)


def _original_requirements(
    brief: str,
) -> tuple[str | None, str | None, tuple[int, int] | None, tuple[str, ...]]:
    artist = None
    years = None
    for original in _ORIGINAL.finditer(brief):
        if original["artist"]:
            artist = original["artist"].strip(" \"“”'")
        else:
            years = _original_years(original)
    title = _ORIGINAL_TITLE.search(brief)
    remaining = _ORIGINAL_TITLE.sub("", _ORIGINAL.sub("", brief))
    unresolved = tuple(match[0] for match in _ORIGINAL_CONDITION.finditer(remaining))
    return artist, title[1] if title else None, years, unresolved


def _tempos(excerpts: Sequence[str], track: DiscoveryTrack) -> set[float]:
    values = {float(match[1]) for item in excerpts for match in _BPM.finditer(item)}
    values.update(
        float(bound)
        for item in excerpts
        for match in _TEMPO.finditer(item)
        for bound in match.groups()
    )
    if values:
        return values
    audio = track.audio_features or {}
    tempo = audio.get("tempo", 0)
    return {tempo} if tempo > 0 and audio.get("pulse", 0) >= PULSE_BOUNDS[1] else set()


def _original_years(match: re.Match[str]) -> tuple[int, int]:
    year = int(match["year"])
    if match["bound"] == "before ":
        return 0, year - 1
    if match["bound"] == "after ":
        return year + 1, 9999
    return year, int(match["last"] or year)


def _documented_original_year(
    track: DiscoveryTrack, recording: CatalogRecording | None
) -> int | None:
    if (
        not recording
        or not recording.entity_facts
        or not track.original_title
        or not track.original_artist
    ):
        return None
    return next(
        (
            relation.target.year
            for relation in recording.entity_facts.relations
            if relation.kind == "cover_of"
            and relation.scope == "recording"
            and relation.sources
            and relation.target.year is not None
            and fold(relation.target.name) == fold(track.original_title)
            and fold(relation.target.artist or "") == fold(track.original_artist)
        ),
        None,
    )


def _condition(
    required: bool, supported: bool, contradicted: bool = False
) -> Literal["missing", "contradiction"] | None:
    if required:
        if contradicted:
            return "contradiction"
        if not supported:
            return "missing"
    return None


def _excluded(excluded: bool) -> Literal["contradiction"] | None:
    return "contradiction" if excluded else None
