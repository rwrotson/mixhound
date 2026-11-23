import re
from collections import defaultdict

from mixhound.services.graph.build import ARTIST, LABEL, RECORDING, RELEASE, _owner, add_tag
from mixhound.services.graph.model import Evidence, Graph
from mixhound.services.identity import normalize
from mixhound.services.ports import CatalogEntityFacts, CatalogSource

MIN_SUBJECT_LENGTH = 3
MIN_TRAIT_OBSERVATIONS = 2
QUOTED_DESCRIPTOR = re.compile(
    r'(?:described as|characterized as|sounds like)\s+["“]([^"”]{3,65})["”]', re.IGNORECASE
)

VOCABULARY = {
    "mood": (
        "bleak",
        "brooding",
        "dreamy",
        "eerie",
        "euphoric",
        "haunting",
        "introspective",
        "melancholic",
        "nocturnal",
        "ominous",
        "playful",
        "serene",
        "tense",
        "wistful",
    ),
    "genre": (
        "ambient",
        "dark ambient",
        "deep house",
        "drone",
        "dub techno",
        "dubstep",
        "electroacoustic",
        "field recordings",
        "footwork",
        "industrial",
        "minimal techno",
        "post rock",
        "shoegaze",
        "slowcore",
        "sound collage",
        "trip hop",
        "uk garage",
    ),
    "sound": (
        "analog synths",
        "broken beats",
        "dub bass",
        "dubby bass",
        "granular textures",
        "guitar feedback",
        "hazy textures",
        "lo fi",
        "motorik",
        "polyrhythms",
        "tape hiss",
        "tape loops",
        "warm bass",
        "washed out guitars",
    ),
    "descriptor": (
        "dense",
        "improvised",
        "minimalist",
        "raw",
        "repetitive",
        "sparse",
        "stripped back",
    ),
}


def _terms(owner: str, graph: Graph, excerpt: str, fact: Evidence) -> None:
    excerpt = excerpt.strip()[:600]
    phrase = normalize(excerpt)
    if not phrase or re.search(r"\b(no|not|never|without|unlike)\b", phrase):
        return
    observed = Evidence(fact.kind, fact.scope, fact.sources, excerpt)
    for kind, vocabulary in VOCABULARY.items():
        for term in vocabulary:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", phrase):
                add_tag(graph, owner, kind, term, observed)
    for match in QUOTED_DESCRIPTOR.finditer(excerpt):
        add_tag(graph, owner, "descriptor", match.group(1), observed)


def catalog_traits(graph: Graph, root: str, facts: CatalogEntityFacts) -> None:
    """Extract conservative phrase matches from scoped catalog excerpts."""
    for item in facts.texts:
        if item.kind not in {"review", "editorial", "label", "user", "wiki"} or not item.sources:
            continue
        subject = Evidence(f"text:{item.kind}", item.scope, item.sources)
        if owner := _owner(graph, root, subject):
            _terms(owner, graph, item.body, subject)


def page_traits(graph: Graph, source: CatalogSource, text: str) -> bool:
    """Extract terms from sentences that explicitly name one known subject."""
    owners = {
        key: (normalize(node.entity.name), normalize(node.entity.artist or ""))
        for key, node in graph.nodes.items()
        if node.entity.kind in {RECORDING, RELEASE, ARTIST, LABEL}
        and (node.entity.artist or node.entity.kind in {ARTIST, LABEL})
        and len(normalize(node.entity.name)) >= MIN_SUBJECT_LENGTH
    }
    before = sum(len(facts) for facts in graph.edges.values())
    title = next((line for line in text.splitlines() if line.startswith("Title: ")), "")
    title_subject = _subject(graph, owners, title)
    for paragraph in re.split(r"[\n]+|(?<=[.!?])\s+", text[:24_000])[:100]:
        if paragraph.startswith("Title: "):
            continue
        key = _subject(graph, owners, paragraph)
        if key is None and paragraph.startswith("Description: "):
            key = title_subject
        if key is not None:
            _terms(
                key,
                graph,
                paragraph,
                Evidence("text:web", graph.nodes[key].entity.kind.value, (source,)),
            )
    aggregate_traits(graph)
    return sum(len(facts) for facts in graph.edges.values()) != before


def _subject(graph: Graph, owners: dict[str, tuple[str, str]], text: str) -> str | None:
    normalized = f" {normalize(text)} "
    matches = [
        key
        for key, (name, artist) in owners.items()
        if f" {name} " in normalized and (not artist or f" {artist} " in normalized)
    ]
    specific = [key for key in matches if graph.nodes[key].entity.kind in {RECORDING, RELEASE}]
    matches = specific or matches
    return matches[0] if len(matches) == 1 else None


def _trait_evidence(
    graph: Graph,
) -> tuple[
    dict[str, dict[str, set[Evidence]]],
    dict[str, str],
    dict[str, set[str]],
    dict[str, set[str]],
]:
    traits: dict[str, dict[str, set[Evidence]]] = defaultdict(dict)
    performers: dict[str, str] = {}
    releases: dict[str, set[str]] = defaultdict(set)
    labels: dict[str, set[str]] = defaultdict(set)
    for (left, kind, right), facts in graph.edges.items():
        if kind == "tag" and graph.nodes[left].entity.kind == RECORDING:
            if matched := {fact for fact in facts if fact.kind.startswith("text:")}:
                traits[left][right] = matched
        elif kind == "performer" and graph.nodes[right].entity.ids:
            performers[left] = right
        elif kind == "appears_on":
            releases[left].add(right)
        elif kind == "label":
            labels[left].add(right)
        elif kind == "label_release":
            labels[right].add(left)
    return traits, performers, releases, labels


def aggregate_traits(graph: Graph) -> None:
    """Infer broader characteristics from multiple confirmed recordings."""
    traits, performers, releases, labels = _trait_evidence(graph)
    artists: dict[tuple[str, str], dict[str, set[Evidence]]] = defaultdict(dict)
    label_traits: dict[tuple[str, str], dict[str, set[Evidence]]] = defaultdict(dict)
    for recording, tags in traits.items():
        if (artist := performers.get(recording)) is None:
            continue
        for tag, facts in tags.items():
            artists[artist, tag][recording] = facts
            for release in releases[recording]:
                for label in labels[release]:
                    proof = graph.edges.get((recording, "appears_on", release), set()).copy()
                    proof.update(graph.edges.get((release, "label", label), ()))
                    proof.update(graph.edges.get((label, "label_release", release), ()))
                    label_traits[label, tag].setdefault(artist, set()).update(facts | proof)
    _add_aggregate(graph, artists)
    _add_aggregate(graph, label_traits)


def _add_aggregate(
    graph: Graph,
    collection: dict[tuple[str, str], dict[str, set[Evidence]]],
) -> None:
    for (owner, key), observations in sorted(collection.items()):
        if len(observations) < MIN_TRAIT_OBSERVATIONS:
            continue
        _, kind, _ = key.split(":", 2)
        evidence = set().union(*observations.values())
        add_tag(
            graph,
            owner,
            kind,
            graph.nodes[key].entity.name,
            Evidence(
                "text:aggregate",
                graph.nodes[owner].entity.kind.value,
                tuple(
                    sorted(
                        {source for fact in evidence for source in fact.sources},
                        key=lambda source: (source.name, source.url or ""),
                    )
                ),
                " | ".join(sorted({fact.note for fact in evidence if fact.note})),
            ),
        )
