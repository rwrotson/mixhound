import asyncio
from dataclasses import replace

import pytest
from tests.support.agentic import LOW, workspace

from mixhound.models.domain import DiscoveryReference
from mixhound.models.investigation_research import Exploration
from mixhound.services.graph import build
from mixhound.services.graph.browse import MAX_GRAPH_TEXT, neighbors
from mixhound.services.graph.build import (
    ARTIST,
    LABEL,
    RECORDING,
    RELEASE,
    WORK,
    admit,
    import_facts,
)
from mixhound.services.graph.expand import DeepExpansion, Expansion
from mixhound.services.graph.model import Evidence, Graph, Seed
from mixhound.services.graph.rank import _transitions, rank
from mixhound.services.graph.snapshot import GraphSnapshot
from mixhound.services.graph.traits import aggregate_traits, catalog_traits, page_traits
from mixhound.services.ports import (
    CatalogAttribute,
    CatalogCredit,
    CatalogEntity,
    CatalogEntityFacts,
    CatalogId,
    CatalogListeners,
    CatalogProfile,
    CatalogRecording,
    CatalogRelation,
    CatalogSimilarity,
    CatalogSource,
    CatalogTag,
    CatalogText,
    CatalogUnavailableError,
)
from mixhound.services.salvage import salvaged_output

DISCOGS = CatalogSource("discogs", "https://www.discogs.com/release/10")
LASTFM = CatalogSource("lastfm")
LB = CatalogSource("listenbrainz")


def _relation(kind: str, target: CatalogEntity, scope: str) -> CatalogRelation:
    return CatalogRelation(kind, target, scope, (DISCOGS,))


def test_namesakes_and_confirmed_identity_promotion() -> None:
    graph = Graph()
    a = CatalogEntity(ARTIST, "Echo", (CatalogId("musicbrainz_artist", "a"),))
    b = replace(a, ids=(CatalogId("musicbrainz_artist", "b"),))
    discogs = CatalogId("discogs_artist", "17")
    one = admit(graph, a, "1")
    two = admit(graph, b, "2")
    unresolved = admit(graph, replace(a, ids=()), "3")
    assert one
    assert two
    assert unresolved
    one_handle, two_handle = graph.handle(one), graph.handle(two)
    assert one_handle != two_handle
    seed = CatalogEntity(RECORDING, "Ink", artist="Origin")
    root = admit(graph, seed, "seed")
    assert root
    draft = CatalogEntity(ARTIST, "Echo")
    import_facts(
        graph,
        root,
        CatalogEntityFacts(
            seed,
            (DISCOGS,),
            relations=(_relation("associated", draft, "recording"),),
        ),
    )
    mention = next(right for left, kind, right in graph.edges if kind == "associated")
    mention_handle = graph.handle(mention)
    assert (
        admit(
            graph,
            replace(a, ids=(*a.ids, discogs)),
            "verified",
            confirmed=True,
            previous=mention,
        )
        == one
    )
    assert graph.nodes[one].entity.ids == (discogs, *a.ids)
    assert graph.resolve(mention_handle) == graph.resolve(one_handle) == one
    assert graph.resolve(two_handle) == two
    assert f"→ associated · [{one_handle}] Echo (artist) · discogs" in neighbors(
        graph, root, "associated"
    )
    assert "← associated" in neighbors(graph, one, None)
    assert neighbors(graph, one, "credit") == "No matching neighbors are known."
    assert (root, "associated", one) in graph.edges
    assert two in graph.nodes
    assert unresolved in graph.nodes
    assert admit(graph, replace(a, ids=(*a.ids, *b.ids)), "conflict", confirmed=True) is None


@pytest.mark.parametrize("with_artist", [True, False])
def test_release_scope_and_catalog_path(with_artist: bool) -> None:
    expansion = Expansion(None, [], [], ("discogs",))
    recording = CatalogEntity(RECORDING, "Reference", artist="Origin")
    release = CatalogEntity(RELEASE, "Entry", (CatalogId("discogs_release", "10"),))
    parent = CatalogEntity(LABEL, "Parent", (CatalogId("discogs_label", "5"),))
    imprint = CatalogEntity(LABEL, "Imprint", (CatalogId("discogs_label", "7"),))
    night = CatalogEntity(
        RELEASE,
        "Night",
        (CatalogId("discogs_release", "20"),),
        artist="Echo" if with_artist else None,
    )
    facts = CatalogEntityFacts(
        recording,
        (DISCOGS,),
        relations=(
            _relation("appears_on", release, "release"),
            _relation("label", parent, "release"),
            CatalogRelation(
                "label",
                imprint,
                "release",
                (CatalogSource("discogs", "https://www.discogs.com/release/100"),),
            ),
        ),
    )
    root = expansion.add_facts(facts, "reference")
    assert root
    graph = expansion.graph
    graph.seeds["r"] = Seed(root, "r", 3, negative=False, confirmed=True)
    expansion.add_facts(
        CatalogEntityFacts(
            parent, (DISCOGS,), relations=(_relation("sublabel", imprint, "label"),)
        ),
        "parent",
    )
    expansion.add_facts(
        CatalogEntityFacts(
            imprint,
            (DISCOGS,),
            relations=(
                _relation("parent_label", parent, "label"),
                _relation("label_release", night, "label"),
            ),
        ),
        "imprint",
    )
    route = {
        (graph.nodes[left].entity.name, kind, graph.nodes[right].entity.name): values
        for (left, kind, right), values in graph.edges.items()
    }
    assert len(route["Parent", "sublabel", "Imprint"]) == 2
    assert ("Reference", "label", "Parent") not in route
    assert ("Entry", "label", "Imprint") not in route
    assert (
        ("Night", "performer", "Echo") in route
        if with_artist
        else ("Night", "performer", "Echo") not in route
    )
    assert graph.sparse
    assert [
        graph.nodes[lead.key].entity.name
        for lead in rank(graph)
        if (graph.nodes[lead.key].entity.name != "Origin")
    ] == (["Echo"] if with_artist else [])


def test_similarity_observations_and_reverse_transitions() -> None:
    graph = Graph()
    source = CatalogEntity(RECORDING, "Root song", artist="Origin")
    root = admit(graph, source, "root")
    assert root
    nude = CatalogEntity(
        RECORDING, "Nude", (CatalogId("musicbrainz_recording", "id"),), artist="Echo"
    )
    zero = CatalogEntity(RECORDING, "Zero", artist="Echo")
    radio = CatalogEntity(RECORDING, "Radio", artist="Echo")
    observations = (
        CatalogSimilarity(LASTFM, 0.0, 1),
        CatalogSimilarity(LB, 0.9123456789012, 4),
    )
    facts = CatalogEntityFacts(
        source,
        (DISCOGS,),
        relations=(
            CatalogRelation("similar", nude, "recording", (LASTFM, LB), similarity=observations),
            CatalogRelation("similar", zero, "recording", (LASTFM,), similarity=(observations[0],)),
            CatalogRelation(
                "similar_artist_recording",
                radio,
                "artist",
                (LB,),
                similarity=(CatalogSimilarity(LB, None, 7),),
            ),
        ),
        tags=(CatalogTag("Drum", "style", "recording", (DISCOGS,)),),
    )
    import_facts(graph, root, facts)
    import_facts(graph, root, facts)
    by_name = {node.entity.name: key for key, node in graph.nodes.items()}
    assert next(iter(graph.edges[root, "similar", by_name["Nude"]])).similarity == observations
    transitions = _transitions(graph)
    assert ("similar", by_name["Zero"]) not in transitions[root]
    assert ("similar", root) not in transitions[by_name["Nude"]]
    assert ("performer", root) in transitions[by_name["Origin"]]
    assert ("similar_artist_recording", by_name["Radio"]) in transitions[by_name["Origin"]]


def test_text_traits_are_sourced_and_aggregate_from_multiple_recordings() -> None:
    graph = Graph()
    artist = CatalogId("discogs_artist", "77")
    one = CatalogEntity(RECORDING, "Blue Nights", (artist,), artist="Origin")
    two = replace(one, name="White Noise")
    k1, k2 = admit(graph, one, "one"), admit(graph, two, "two")
    assert k1
    assert k2
    facts = CatalogEntityFacts(
        one,
        (DISCOGS,),
        credits=(CatalogCredit("Producer", "mixing", "recording", (DISCOGS,)),),
        listeners=(CatalogListeners(100, "recording", (DISCOGS,)),),
        texts=(
            CatalogText("review", "recording", "A slow track with dub bass.", (DISCOGS,)),
            CatalogText("review", "artist", "It is dreamy.", (DISCOGS,)),
        ),
    )
    import_facts(graph, k1, facts)
    import_facts(graph, k2, replace(facts, entity=two))
    catalog_traits(graph, k1, facts)
    assert not page_traits(graph, DISCOGS, "Another band plays dub bass.")
    assert not page_traits(graph, DISCOGS, "Origin White Noise is not dreamy.")
    assert page_traits(graph, DISCOGS, "Title: Origin — White Noise\nDescription: It has dub bass.")
    aggregate_traits(graph)
    artist_key = next(key for key, node in graph.nodes.items() if node.entity.kind == ARTIST)
    assert (artist_key, "tag", "tag:sound:dub bass") in graph.edges
    assert graph.nodes[k1].listeners == 100
    assert any(kind == "credit" for _, kind, _ in graph.edges)


class Explorer:
    def __init__(
        self,
        answers: dict[str, CatalogEntityFacts | None],
        expansions: dict[CatalogId, CatalogEntityFacts | Exception] | None = None,
    ) -> None:
        self.answers = answers
        self.expansions = expansions or {}
        self.calls: list[str] = []
        self.transitions: list[tuple[CatalogId, int]] = []

    async def explore(
        self, entity: CatalogEntity, *, profile: CatalogProfile = "standard"
    ) -> CatalogEntityFacts | None:
        self.calls.append(entity.name)
        if entity.name == "error":
            raise CatalogUnavailableError("offline")
        if entity.name == "hang":
            await asyncio.Future()
        return self.answers.get(entity.name)

    async def enumerate_recordings(
        self, identifier: CatalogId, *, limit: int
    ) -> CatalogEntityFacts | None:
        self.transitions.append((identifier, limit))
        answer = self.expansions.get(identifier)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.mark.parametrize("work_error", [False, True])
async def test_deep_transitions_retry_incomplete_branches_on_followup(work_error: bool) -> None:
    reference = DiscoveryReference(kind="manual", artist="Origin", title="Ref")
    work_id = CatalogId("musicbrainz_work", "work")
    release_id = CatalogId("discogs_release", "20")
    work = CatalogEntity(WORK, "Composition", (work_id,))
    compilation = CatalogEntity(RELEASE, "Scene Tape", (release_id,), artist="Various")
    missing = CatalogEntity(RELEASE, "Other Tape", artist="Various Artists")
    label = CatalogEntity(LABEL, "Imprint", (CatalogId("discogs_label", "5"),))
    recording = CatalogEntity(RECORDING, "Ref", artist="Origin")
    first = CatalogEntity(
        RECORDING, "Same Song", (CatalogId("musicbrainz_recording", "studio"),), artist="Echo"
    )
    second = replace(first, ids=(CatalogId("musicbrainz_recording", "live"),), version="Live")
    work_facts = CatalogEntityFacts(
        work,
        (DISCOGS,),
        relations=(
            _relation("performance", first, "work"),
            _relation("performance", second, "work"),
        ),
        partial=True,
    )
    release_facts = CatalogEntityFacts(
        compilation,
        (DISCOGS,),
        relations=(
            _relation("tracklist", first if work_error else replace(first, artist=None), "release"),
        ),
    )
    ordinary = CatalogRecording(
        "Origin",
        "Ref",
        confirmed_by=("discogs",),
        entity_facts=CatalogEntityFacts(
            recording,
            (DISCOGS,),
            relations=(
                _relation("performance_of", work, "recording"),
                _relation("label", label, "recording"),
            ),
        ),
    )
    explorer = Explorer(
        {
            "Imprint": CatalogEntityFacts(
                label,
                (DISCOGS,),
                relations=(
                    _relation("label_release", compilation, "label"),
                    _relation("label_release", missing, "label"),
                ),
            )
        },
        {
            work_id: CatalogUnavailableError("MusicBrainz unavailable")
            if work_error
            else work_facts,
            release_id: release_facts,
        },
    )
    progress = Exploration()
    expansion = Expansion(explorer, [reference], [], (), deep=DeepExpansion("deep", progress))
    root = expansion.seed(reference, ordinary)
    assert root
    deadline = asyncio.get_running_loop().time() + 1
    await expansion.expand(
        root, negative=False, deadline=deadline, check=lambda: None, reference="stable-ref"
    )
    assert explorer.transitions == [(work_id, build.FAN_OUT), (release_id, build.FAN_OUT)]
    assert expansion.positive == len(explorer.calls) + len(explorer.transitions)
    assert {lead.catalog_id for lead in progress.expanded} == {("discogs_release", "20")}
    expected: set[tuple[str, str | None]] = {("Same Song", None)}
    if not work_error:
        expected.add(("Same Song", "Live"))
    echo_nodes = [
        (node.entity.name, node.entity.version)
        for node in expansion.graph.nodes.values()
        if node.entity.artist == "Echo"
    ]
    assert set(echo_nodes) == expected
    assert len(echo_nodes) == len(expected)
    kinds = {kind for _, kind, _ in expansion.graph.edges}
    assert {"label_release", "tracklist", "performance_of"} <= kinds
    found = [
        lead
        for lead in rank(expansion.graph)
        if expansion.graph.nodes[lead.key].entity.kind is RECORDING
    ]
    assert len(found) == len(expected)
    assert all(DISCOGS in lead.sources for lead in found)

    snapshot = GraphSnapshot()
    snapshot.merge(expansion.graph)
    saved = Exploration.model_validate_json(progress.model_dump_json())
    next_run = Exploration()
    explorer.expansions[work_id] = replace(work_facts, partial=False)
    followup = Expansion(
        explorer, [reference], [], (), deep=DeepExpansion("deep", next_run, [saved])
    )
    GraphSnapshot.model_validate_json(snapshot.model_dump_json()).restore(
        followup.graph, followup.pending
    )
    followup_root = followup.seed(reference, ordinary)
    assert followup_root
    await followup.expand(
        followup_root, negative=False, deadline=deadline, check=lambda: None, reference="stable-ref"
    )
    assert explorer.transitions[2:] == [(work_id, build.FAN_OUT)]
    assert {lead.catalog_id for lead in next_run.expanded} == {("musicbrainz_work", "work")}
    assert any(edge[1] == "performance" for edge in followup.graph.edges)


def test_legacy_snapshots_load_without_catalog_branches_or_recording_versions() -> None:
    graph = GraphSnapshot.model_validate(
        {"nodes": {"r": {"entity": {"kind": "recording", "name": "Song", "artist": "Echo"}}}}
    )
    saved = Exploration.model_validate({"leads": [{"route": "tracklists", "direction": "Tape"}]})
    assert graph.nodes["r"].entity.version is None
    assert saved.leads[0].catalog_id is None


@pytest.mark.parametrize("name", ["missing", "error", "hang"])
async def test_lookup_attempt_is_bounded_and_memoized(name: str) -> None:
    explorer = Explorer({})
    expansion = Expansion(explorer, [], [], ())
    entity = CatalogEntity(ARTIST, name)
    deadline = asyncio.get_running_loop().time() + 0.015
    assert await expansion._lookup(entity, deadline, lambda: None, negative=False) is None
    assert await expansion._lookup(entity, deadline, lambda: None, negative=False) is None
    assert explorer.calls == [name]


async def test_cancellation_propagates_from_expansion() -> None:
    explorer = Explorer({})
    expansion = Expansion(explorer, [], [], ())
    entity = CatalogEntity(ARTIST, "hang")
    key = admit(expansion.graph, entity, "cancel")
    assert key is not None
    deadline = asyncio.get_running_loop().time() + 1
    task = asyncio.create_task(expansion.expand_one(key, deadline, lambda: None))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert explorer.calls == ["hang"]


async def test_two_waves_follow_discography_and_select_sourced_attributes() -> None:
    label = CatalogEntity(LABEL, "Parent", (CatalogId("discogs_label", "5"),))
    artist_id = CatalogId("discogs_artist", "17")
    artist = CatalogEntity(ARTIST, "Echo", (artist_id,))
    reference = DiscoveryReference(kind="manual", artist="Origin", title="Ref")
    recording = CatalogEntity(RECORDING, "Ref", artist="Origin")
    selected = CatalogEntity(RELEASE, "Entry", (CatalogId("discogs_release", "10"),))
    release = CatalogEntity(RELEASE, "Tape", (CatalogId("discogs_release", "20"),), artist="Echo")
    shared = CatalogEntity(RELEASE, "Another", (CatalogId("discogs_release", "21"),), artist="Echo")
    other = CatalogEntity(LABEL, "Other", (CatalogId("discogs_label", "9"),))
    ordinary = CatalogRecording(
        "Origin",
        "Ref",
        confirmed_by=("discogs",),
        entity_facts=(
            CatalogEntityFacts(
                recording,
                (DISCOGS,),
                relations=(
                    _relation("appears_on", selected, "release"),
                    _relation("label", label, "release"),
                ),
            )
        ),
    )
    explorer = Explorer(
        {
            "Parent": CatalogEntityFacts(
                label, (DISCOGS,), relations=(_relation("label_release", release, "label"),)
            ),
            "Tape": CatalogEntityFacts(replace(release, ids=(*release.ids, artist_id)), (DISCOGS,)),
            "Echo": CatalogEntityFacts(
                artist,
                (DISCOGS,),
                relations=(_relation("release", shared, "artist"),),
                attributes=(
                    CatalogAttribute("country", "GB", (CatalogSource("musicbrainz"),)),
                    CatalogAttribute("country", "US", (DISCOGS,)),
                ),
            ),
            "Another": CatalogEntityFacts(
                shared, (DISCOGS,), relations=(_relation("label", other, "release"),)
            ),
        }
    )
    expansion = Expansion(explorer, [reference], [], ("musicbrainz", "discogs"))
    root = expansion.seed(reference, ordinary)
    assert root
    await expansion.expand(
        root, negative=False, deadline=asyncio.get_running_loop().time() + 1, check=lambda: None
    )
    assert explorer.calls == ["Origin", "Parent", "Tape", "Echo", "Another"]
    graph = expansion.graph
    assert any(node.entity.country == "GB" for node in graph.nodes.values())
    assert any(graph.nodes[right].entity.name == "Other" for _, _, right in graph.edges)
    assert len([node for node in graph.nodes.values() if node.entity.name == "Echo"]) == 1


def test_full_graph_keeps_published_nodes_and_proofs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "MAX_NODES", 4)
    monkeypatch.setattr(build, "FAN_OUT", 2)
    graph = Graph()
    root_entity = CatalogEntity(RECORDING, "First", (CatalogId("musicbrainz_recording", "first"),))
    late_entity = CatalogEntity(RECORDING, "Late", (CatalogId("musicbrainz_recording", "late"),))
    root = admit(graph, root_entity, "first")
    late = admit(graph, late_entity, "late")
    assert root
    assert late
    targets = tuple(
        _relation("similar", CatalogEntity(RECORDING, name, artist="Various Artists"), "recording")
        for name in ("C", "A", "B")
    )
    facts = CatalogEntityFacts(root_entity, (DISCOGS,), relations=targets)
    import_facts(graph, root, facts)
    first_snapshot = set(graph.nodes)
    import_facts(
        graph,
        late,
        CatalogEntityFacts(
            late_entity,
            (DISCOGS,),
            relations=(targets[0],),
        ),
    )
    assert first_snapshot == set(graph.nodes)
    assert {node.entity.name for node in graph.nodes.values()} == {"First", "Late", "A", "B"}
    graph.seeds["first"] = Seed(root, "first", 2, negative=False, confirmed=True)
    assert not graph.sparse
    assert len(graph.neighbors[root]) == 2


def test_candidate_catalog_answer_reuses_a_confirmed_graph_node() -> None:
    recording = CatalogEntity(RECORDING, "Lead", (CatalogId("musicbrainz_recording", "lead"),))
    expansion = Expansion(None, [], [], ())
    key = admit(expansion.graph, recording, "heard")
    assert key
    facts = CatalogEntityFacts(
        recording,
        (DISCOGS,),
        texts=(CatalogText("review", "recording", "The track has dub bass.", (DISCOGS,)),),
    )
    candidate = CatalogRecording("Echo", "Lead", confirmed_by=("discogs",), entity_facts=facts)
    assert expansion.reuse(candidate)
    assert not expansion.reuse(candidate)
    assert (key, "tag", "tag:sound:dub bass") in expansion.graph.edges
    assert expansion.answers == [facts]


async def test_negative_slots_stay_reserved_after_empty_negative_queue() -> None:
    explorer = Explorer({})
    feedback = [{"artist": "Echo", "title": "Example", "avoid_similar": True}]
    expansion = Expansion(explorer, [], feedback, ())
    root = admit(expansion.graph, CatalogEntity(RECORDING, "Root"), "root")
    assert root
    deadline = asyncio.get_running_loop().time() + 1
    await expansion.expand(root, negative=False, deadline=deadline, check=lambda: None)
    for index in range(6):
        await expansion._lookup(
            CatalogEntity(ARTIST, f"Artist {index}"),
            deadline,
            lambda: None,
            negative=False,
        )
    assert explorer.calls == ["Example", *(f"Artist {index}" for index in range(3))]
    assert expansion.positive == 3
    assert expansion.negative == 1
    for index in range(3):
        key = admit(expansion.graph, CatalogEntity(ARTIST, f"Explicit {index}"), "explicit")
        assert key is not None
        await expansion.expand_one(key, deadline, lambda: None)
    assert explorer.calls[-2:] == ["Explicit 0", "Explicit 1"]
    assert expansion.explicit == 2


def test_neighbor_text_is_bounded() -> None:
    graph = Graph()
    root = admit(graph, CatalogEntity(LABEL, "Root"), "root")
    assert root is not None
    for index in range(12):
        key = admit(graph, CatalogEntity(LABEL, f"{index} " + "Long " * 40), "target")
        assert key is not None
        build.connects(graph, root, key, "sublabel", Evidence("sublabel", "label", (DISCOGS,)))
    assert len(neighbors(graph, root, None).splitlines()) <= 8
    assert len(neighbors(graph, root, None)) <= MAX_GRAPH_TEXT


@pytest.mark.parametrize("name", ["missing", "error", "hang"])
async def test_explicit_lookup_failures_keep_the_known_node(name: str) -> None:
    explorer = Explorer({})
    expansion = Expansion(explorer, [], [], ())
    key = admit(expansion.graph, CatalogEntity(LABEL, name), "subject")
    assert key is not None
    deadline = asyncio.get_running_loop().time() + 0.05
    status = await expansion.expand_one(key, deadline, lambda: None)
    assert status
    assert "No catalog facts" in status
    assert "already been looked up" in (
        await expansion.expand_one(key, deadline, lambda: None) or ""
    )
    assert explorer.calls == [name]
    assert key in expansion.graph.nodes


async def test_parallel_expansion_refreshes_the_partial_result_pool_once() -> None:
    space, _, _ = workspace()
    label = CatalogEntity(LABEL, "Small Label", (CatalogId("discogs_label", "1"),))
    song = CatalogEntity(RECORDING, "New Track", artist="New Artist")
    explorer = Explorer(
        {
            label.name: CatalogEntityFacts(
                label, (DISCOGS,), (_relation("compilation", song, "label"),)
            )
        }
    )
    await space.lookup_reference(LOW)
    graph = space.expansion.graph
    space.expansion.explorer = explorer
    root = graph.resolve(str(LOW.id))
    key = admit(graph, label, "label")
    assert root is not None
    assert key is not None
    build.connects(graph, root, key, "label", Evidence("label", "recording", (DISCOGS,)))
    handle = graph.handle(key)
    deadline = asyncio.get_running_loop().time() + 1

    first, second = await asyncio.gather(
        space.expand_node(handle, deadline), space.expand_node(handle, deadline)
    )

    assert "Catalog facts added" in first
    assert "already been looked up" in second
    assert "New Artist — New Track" in first
    assert "New Artist — New Track" in second
    assert explorer.calls == [label.name]
    partial = salvaged_output("timeout", [], space.preparation.pool)
    assert partial is not None
    assert any(note.title == "New Track" and not note.researched for note in partial.candidates)


async def test_explicit_expansion_rejects_a_different_identity() -> None:
    label = CatalogEntity(LABEL, "Small Label", (CatalogId("discogs_label", "1"),))
    other = replace(label, ids=(CatalogId("discogs_label", "2"),))
    expansion = Expansion(Explorer({label.name: CatalogEntityFacts(other, (DISCOGS,))}), [], [], ())
    key = admit(expansion.graph, label, "label")
    assert key is not None

    deadline = asyncio.get_running_loop().time() + 1
    assert "did not confirm" in (await expansion.expand_one(key, deadline, lambda: None) or "")
    assert list(expansion.graph.nodes) == [key]
    assert not expansion.answers


@pytest.mark.parametrize("same_group", [True, False])
def test_roster_requires_two_distinct_release_groups(same_group: bool) -> None:
    expansion = Expansion(None, [], [], ())
    artist = CatalogId("discogs_artist", "17")
    label = CatalogEntity(LABEL, "One", (CatalogId("discogs_label", "one"),))
    other = CatalogEntity(LABEL, "Other", (CatalogId("discogs_label", "other"),))
    release = CatalogEntity(
        RELEASE, "Night", (CatalogId("discogs_release", "99"), artist), artist="Echo"
    )
    first = expansion.add_facts(
        CatalogEntityFacts(
            label, (DISCOGS,), relations=(_relation("label_release", release, "label"),)
        ),
        "label",
    )
    second = expansion.add_facts(CatalogEntityFacts(other, (DISCOGS,)), "other")
    assert first
    assert second
    for index in range(2):
        edition = replace(
            release,
            name=f"Tape {index}",
            ids=(
                CatalogId("discogs_release", str(index)),
                CatalogId("discogs_master", "master" if same_group else str(index)),
                artist,
            ),
        )
        expansion.add_facts(
            CatalogEntityFacts(
                edition, (DISCOGS,), relations=(_relation("label", other, "release"),)
            ),
            "edition",
        )
    assert (("roster", second) in _transitions(expansion.graph)[first]) is not same_group
