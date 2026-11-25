import asyncio
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from uuid import UUID, uuid4

from tests.support.runs import Harness, positive

from mixhound.infrastructure.storage.files import FileResearchContextGraphs, FileStore
from mixhound.infrastructure.storage.memory import MemoryResearchContextGraphs
from mixhound.memory.context import RunHistory
from mixhound.models.domain import (
    DiscoveryPath,
    DiscoveryReference,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySession,
    DiscoverySettings,
    DiscoverySource,
    DiscoveryTrack,
)
from mixhound.services.audio_features import AudioFeatures
from mixhound.services.graph.build import RECORDING, connects
from mixhound.services.graph.expand import Expansion
from mixhound.services.graph.feedback import apply_feedback
from mixhound.services.graph.model import Evidence, Graph, Node
from mixhound.services.graph.publication import import_publication
from mixhound.services.graph.rank import rank
from mixhound.services.graph.snapshot import GraphSnapshot
from mixhound.services.ports import CatalogEntity, CatalogId, CatalogSimilarity, CatalogSource
from mixhound.services.research_contexts import ResearchContextGraphs


def _published(
    session: DiscoverySession, reference: DiscoveryReference, title: str = "Found"
) -> DiscoveryRun:
    track = DiscoveryTrack(
        artist="Other",
        title=title,
        external_recording_id=f"mbid:{title}",
        verification="verified",
        confidence="medium",
        closest_reference_ids=[reference.id],
        sources=[
            DiscoverySource(
                url="https://example.com/review",
                source_type="review",
                claim="A description",
                target_type="review",
                reachable=True,
                matches_recording=True,
            )
        ],
        discovery_paths=[
            DiscoveryPath(
                strategy="web",
                explanation="The review described both records",
                source_url="https://example.com/review",
            )
        ],
        audio_features=asdict(AudioFeatures(*([1.0] * 11))),
    )
    return DiscoveryRun(
        session_id=session.id,
        input=DiscoveryRunInput(references=[reference]),
        results=[track],
        status="completed",
    )


async def test_graph_survives_restart_and_merges_concurrent_updates(tmp_path: Path) -> None:
    investigation = uuid4()
    session = DiscoverySession(name="One", research_context_id=investigation)
    reference = positive()
    first = _published(session, reference)
    second = _published(session, reference, "Second")
    repository = FileResearchContextGraphs(FileStore(tmp_path))
    graphs = ResearchContextGraphs(repository)
    source = CatalogSource("listenbrainz", "https://example.com/catalog")
    entity = CatalogEntity(RECORDING, "Another", artist="Someone")
    observed = Graph(nodes={"observed": Node(entity), "related": Node(entity)})
    observation = Evidence(
        "similar", "recording", (source,), similarity=(CatalogSimilarity(source, 0.0, 2),)
    )
    connects(observed, "observed", "related", "similar", observation)

    await asyncio.gather(
        graphs.save(investigation, first, observed), graphs.save(investigation, second, None)
    )
    reopened = FileResearchContextGraphs(FileStore(tmp_path))
    snapshot = await reopened.get(investigation)
    assert snapshot.published_runs == {first.id, second.id}
    edges = {edge.kind: edge for edge in snapshot.edges}
    assert len(snapshot.edges) == 3
    assert edges["similar"].evidence == (observation,)
    assert edges["discovered"].evidence[0].strategy == "web"
    node = snapshot.nodes[edges["discovered"].right]
    assert node.audio is not None
    assert node.audio.tempo == 1.0
    assert node.sources == (CatalogSource("review", "https://example.com/review"),)
    assert not (await reopened.get(uuid4())).nodes


async def test_legacy_run_recovers_only_its_investigation_publications() -> None:
    harness = Harness()
    current = await harness.session(positive())
    reference = current.references[0]
    shared_session = DiscoverySession(name="Shared", research_context_id=current.id)
    other = DiscoverySession(name="Other", research_context_id=uuid4())
    mine = _published(current, reference)
    shared = _published(shared_session, reference, "Shared")
    hidden = _published(other, reference, "Hidden")
    for session, run in ((current, mine), (shared_session, shared), (other, hidden)):
        session.run_ids.append(run.id)
        await harness.sessions.save(session)
        await harness.runs.save(run)

    repo = MemoryResearchContextGraphs()
    harness.service.research_contexts = harness.research_contexts
    harness.service.graphs = ResearchContextGraphs(repo)
    for _ in range(2):
        run = await harness.service.create(current.id, "Explore", [reference], DiscoverySettings())
        await harness.idle()
        assert (await harness.service.get(run.id)).status == "completed"

    stored = await harness.session_service.get(current.id)
    assert stored.research_context_id == current.id
    assert (await harness.research_contexts.get(current.id)).title == current.name
    graph = await repo.get(current.id)
    assert {edge.evidence[0].run_id for edge in graph.edges} == {mine.id, shared.id}
    assert hidden.id not in graph.published_runs
    assert len(await harness.research_contexts.list_all()) == 1


async def test_recovery_keeps_observations_available_while_storage_write_fails() -> None:
    class FailingWrites(MemoryResearchContextGraphs):
        async def update(
            self, research_context_id: UUID, change: Callable[[GraphSnapshot], None]
        ) -> None:
            raise OSError("disk is full")

    session = DiscoverySession(name="Test")
    published = _published(session, positive())
    repo = FailingWrites()
    snapshot = await ResearchContextGraphs(repo).load(
        session.id, RunHistory([published], published.results)
    )
    assert [edge.evidence[0].run_id for edge in snapshot.edges] == [published.id]
    assert not (await repo.get(session.id)).edges


def test_restored_graph_uses_current_seeds_and_session_marks() -> None:
    session = DiscoverySession(name="Test")
    original = positive()
    current = original.model_copy(update={"id": uuid4(), "priority": 5})
    snapshot = GraphSnapshot()
    first = _published(session, original, "A")
    second = _published(session, original, "B")
    ambiguous = _published(session, original, "Ambiguous")
    another = DiscoveryReference(kind="manual", artist="Another", title="Another")
    ambiguous.input.references.append(another)
    ambiguous.results[0].closest_reference_ids.append(another.id)
    import_publication(snapshot, first)
    import_publication(snapshot, second)
    import_publication(snapshot, ambiguous)
    assert len(snapshot.edges) == 2
    assert any(node.entity.name == "Ambiguous" for node in snapshot.nodes.values())

    def scores(feedback: list[dict[str, object]]) -> dict[str, float]:
        working = Expansion(None, [current], feedback, [])
        snapshot.restore(working.graph, working.pending)
        assert working.graph.seeds == {}
        assert working.seed(current, None) is not None
        apply_feedback(working.graph, feedback)
        return {
            working.graph.nodes[lead.key].entity.name: lead.score
            for lead in rank(working.graph)
            if lead.reference_id == str(current.id)
        }

    neutral = scores([])
    marked = scores([{"artist": "Other", "title": "A", "polarity": "negative", "weight": 5}])
    assert neutral["A"] == neutral["B"]
    assert marked["A"] < neutral["A"] < marked["B"]
    assert scores([]) == neutral


def test_restoring_by_catalog_id_preserves_existing_working_nodes() -> None:
    entity = CatalogEntity(
        RECORDING,
        "Canonical Title",
        (CatalogId("musicbrainz_recording", "exact"),),
        artist="Artist",
    )
    other = CatalogEntity(RECORDING, "Other", artist="Another")
    original = Graph(nodes={"canonical": Node(entity, confirmed=True), "other": Node(other)})
    connects(original, "canonical", "other", "similar", Evidence("similar", "recording", ()))
    snapshot = GraphSnapshot()
    snapshot.merge(original)
    node = Node(other, handle="g1")
    working = Graph(nodes={"other": node})
    snapshot.restore_identity(working, entity)
    assert working.nodes["other"] is node
    assert ("canonical", "similar", "other") in working.edges
    assert working.nodes["canonical"].confirmed
