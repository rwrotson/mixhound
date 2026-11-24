import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace

from mixhound.models.domain import DiscoveryReference
from mixhound.services.graph.build import (
    ARTIST,
    LABEL,
    RECORDING,
    RELEASE,
    SUPPORTED,
    admit,
    entity_ids,
    import_facts,
    lookup_key,
)
from mixhound.services.graph.feedback import feedback_entity, feedback_node
from mixhound.services.graph.model import Graph, Seed
from mixhound.services.graph.traits import catalog_traits
from mixhound.services.ports import (
    CatalogEntity,
    CatalogEntityFacts,
    CatalogExplorer,
    CatalogProfile,
    CatalogRecording,
    CatalogUnavailableError,
)

MAX_LOOKUPS = 8
EXPLICIT_LOOKUPS = 2
NEGATIVE_LOOKUPS = 3
EXPANSION_SECONDS = 20.0
SECOND_WAVE = 2


def reference_entity(reference: DiscoveryReference) -> CatalogEntity:
    """Represent a reference before it has a catalog identity."""
    title = reference.title
    if (
        reference.version_qualifier
        and reference.version_qualifier.casefold() not in title.casefold()
    ):
        title = f"{title} ({reference.version_qualifier})"
    return CatalogEntity(RECORDING, title, artist=reference.artist)


class Expansion:
    """Collect bounded catalog answers and admit them to a single run's graph."""

    def __init__(
        self,
        explorer: CatalogExplorer | None,
        references: Sequence[DiscoveryReference],
        feedback: Sequence[dict[str, object]],
        sources: Sequence[str],
        *,
        profile: CatalogProfile = "standard",
    ) -> None:
        self.graph = Graph()
        self.explorer = explorer
        self.profile = profile
        self.deep = profile != "standard"
        self.sources = {source: index for index, source in enumerate(sources)}
        self.attempted: set[str] = set()
        self.answers: list[CatalogEntityFacts] = []
        self.positive = 0
        self.negative = 0
        self.explicit = 0
        self.elapsed = 0.0
        self.pending: dict[str, str] = {}
        for reference in references:
            ref_id = str(reference.id)
            if key := admit(self.graph, reference_entity(reference), ref_id):
                self.pending[ref_id] = key
        self.feedback = [
            entity
            for item in feedback
            if item.get("avoid_similar")
            if (entity := feedback_entity(item)) is not None
        ]
        self.reserve = (
            NEGATIVE_LOOKUPS
            if self.feedback or any(ref.polarity == "negative" for ref in references)
            else 0
        )

    def add_facts(
        self,
        facts: CatalogEntityFacts,
        context: str,
        previous: str | None = None,
    ) -> str | None:
        """Keep the source reply and import its resolved assertions."""
        self.answers.append(facts)
        entity = facts.entity
        previous_entity = (
            self.graph.nodes[previous].entity if previous in self.graph.nodes else None
        )
        earlier = [
            field
            for reply in self.answers
            if (reply is facts or set(reply.entity.ids).intersection(entity.ids))
            and reply.entity.kind == entity.kind
            for field in reply.attributes
        ]

        def value(field: str) -> str | int | None:
            values = [item for item in earlier if item.field == field]
            if not values:
                fallback = getattr(previous_entity, field, None)
                return fallback if isinstance(fallback, (str, int)) else None
            return min(
                values,
                key=lambda item: (
                    min(
                        (self.sources.get(s.name, len(self.sources)) for s in item.sources),
                        default=len(self.sources),
                    ),
                    str(item.value),
                ),
            ).value

        country, year = value("country"), value("year")
        entity = replace(
            entity,
            country=country if isinstance(country, str) else entity.country,
            year=year if isinstance(year, int) else entity.year,
        )
        if root := admit(self.graph, entity, context, confirmed=True, previous=previous):
            node = self.graph.nodes[root]
            node.sources = tuple(dict.fromkeys((*node.sources, *facts.sources)))
            import_facts(self.graph, root, facts)
            catalog_traits(self.graph, root, facts)
            self.attempted.add(lookup_key(entity))
            return root
        return None

    def reuse(self, recording: CatalogRecording, *, admit_new: bool = False) -> bool:
        """Import a confirmed reply for a known or newly published recording."""
        facts = recording.entity_facts
        if facts is None or not recording.confirmed or facts in self.answers:
            return False
        ids = set(entity_ids(facts.entity))
        matching = [
            key
            for key, node in self.graph.nodes.items()
            if node.entity.kind == RECORDING
            and (
                ids.intersection(entity_ids(node.entity))
                or (
                    node.entity.url and any(node.entity.url == page.url for page in recording.pages)
                )
            )
        ]
        if len(matching) == 1:
            return self.add_facts(facts, matching[0], matching[0]) is not None
        if not matching and admit_new:
            return self.add_facts(facts, lookup_key(facts.entity)) is not None
        return False

    def seed(self, reference: DiscoveryReference, found: CatalogRecording | None) -> str | None:
        """Activate a reference and reuse its ordinary catalog reply."""
        ref_id = str(reference.id)
        root = self.pending.get(ref_id)
        while root in self.graph.aliases:
            root = self.graph.aliases[root]
        if found and found.entity_facts:
            self.attempted.add(lookup_key(reference_entity(reference)))
            previous = root
            if root is not None:
                old_ids = set(entity_ids(self.graph.nodes[root].entity))
                new_ids = set(entity_ids(found.entity_facts.entity))
                if old_ids and new_ids and old_ids.isdisjoint(new_ids):
                    previous = None
            root = self.add_facts(found.entity_facts, ref_id, previous) or previous
        if root:
            self.pending[ref_id] = root
            node = self.graph.nodes[root]
            node.confirmed |= bool(found and found.confirmed)
            self.graph.seeds[ref_id] = Seed(
                root,
                ref_id,
                reference.priority,
                reference.polarity == "negative",
                node.confirmed,
            )
        return root

    def _neighbors(self, key: str) -> list[str]:
        return sorted(
            {right for left, _, right in self.graph.edges if left == key}
            | {
                left
                for left, kind, right in self.graph.edges
                if right == key and kind in {"release", "label", "sublabel", "label_release"}
            }
        )

    async def _lookup(
        self,
        entity: CatalogEntity,
        deadline: float,
        check: Callable[[], None],
        *,
        negative: bool,
        explicit: bool = False,
    ) -> CatalogEntityFacts | None:
        query = lookup_key(entity)
        loop = asyncio.get_running_loop()
        end = min(
            deadline, loop.time() + EXPANSION_SECONDS * (3 if self.deep else 1) - self.elapsed
        )
        if explicit:
            quota_used, quota = self.explicit, EXPLICIT_LOOKUPS
        elif negative:
            quota_used, quota = self.negative, self.reserve
        else:
            quota_used, quota = (
                self.positive,
                MAX_LOOKUPS * (3 if self.deep else 1) - self.reserve - EXPLICIT_LOOKUPS,
            )
        if (
            self.explorer is None
            or quota_used >= quota
            or query in self.attempted
            or end <= loop.time()
        ):
            return None
        check()
        self.attempted.add(query)
        if explicit:
            self.explicit += 1
        elif negative:
            self.negative += 1
        else:
            self.positive += 1
        start = loop.time()
        try:
            async with asyncio.timeout_at(end):
                answer = await self.explorer.explore(entity, profile=self.profile)
            check()
        except CatalogUnavailableError, TimeoutError:
            return None
        finally:
            self.elapsed += loop.time() - start
        return answer

    async def expand_one(self, key: str, deadline: float, check: Callable[[], None]) -> str | None:
        """Request evidence for one known node and report how it went."""
        check()
        entity = self.graph.nodes[key].entity
        if entity.kind not in SUPPORTED:
            return "This node type cannot be expanded in the catalogs."
        if lookup_key(entity) in self.attempted:
            return "This node has already been looked up."
        handle = self.graph.handle(key)
        if answer := await self._lookup(entity, deadline, check, negative=False, explicit=True):
            current = self.graph.handles[handle]
            if _confirmed(entity, answer) and self.add_facts(answer, current, current):
                return None
            return "The catalog did not confirm this node."
        return "No catalog facts available within the remaining expansion budget."

    async def expand(
        self,
        root: str,
        *,
        negative: bool,
        deadline: float,
        check: Callable[[], None],
    ) -> None:
        """Visit nearby artists and labels, then a bounded roster and discography."""
        feedback_roots = await self._feedback(deadline, check)
        await self._expand_seed(root, negative=negative, deadline=deadline, check=check)
        for target in feedback_roots:
            await self._expand_seed(target, negative=True, deadline=deadline, check=check)

    async def _expand_seed(
        self,
        root: str,
        *,
        negative: bool,
        deadline: float,
        check: Callable[[], None],
    ) -> None:
        initial = self._neighbors(root)
        releases = [key for key in initial if self.graph.nodes[key].entity.kind == RELEASE]
        first = sorted(set(initial).union(*(self._neighbors(key) for key in releases)))
        queue = deque(
            (key, 1) for key in first if self.graph.nodes[key].entity.kind in {ARTIST, LABEL}
        )
        scoped = {left for left, kind, _ in self.graph.edges if kind == "label"}
        queue.extend((key, SECOND_WAVE) for key in releases if key not in scoped)
        visited = {root, *(key for key in releases if key in scoped)}
        while queue:
            key, wave = queue.popleft()
            if key in visited or key not in self.graph.nodes:
                continue
            visited.add(key)
            entity = self.graph.nodes[key].entity
            if (answer := await self._lookup(entity, deadline, check, negative=negative)) is None:
                continue
            if not _confirmed(entity, answer):
                self.answers.append(answer)
                continue
            if opened := self.add_facts(answer, key, key):
                for neighbor in self._neighbors(opened):
                    if _next_target(wave, entity, self.graph.nodes[neighbor].entity):
                        queue.append((neighbor, SECOND_WAVE))

    async def _feedback(self, deadline: float, check: Callable[[], None]) -> list[str]:
        roots: list[str] = []
        for index, entity in enumerate(self.feedback):
            ref_id = f"avoid:{index}"
            target = feedback_node(self.graph, entity)
            if target is None and (
                answer := await self._lookup(entity, deadline, check, negative=True)
            ):
                target = self.add_facts(answer, ref_id)
            if target is not None:
                self.graph.seeds[ref_id] = Seed(target, ref_id, 1, negative=True)
                roots.append(target)
        return roots

    def restore_feedback(self) -> None:
        """Activate avoid-similar marks already connected to the restored graph."""
        for index, entity in enumerate(self.feedback):
            if target := feedback_node(self.graph, entity):
                ref_id = f"avoid:{index}"
                self.graph.seeds[ref_id] = Seed(target, ref_id, 1, negative=True)


def _confirmed(entity: CatalogEntity, answer: CatalogEntityFacts) -> bool:
    return answer.entity.kind is entity.kind and bool(
        set(entity.ids).intersection(answer.entity.ids)
        or (entity.url and any(source.url == entity.url for source in answer.sources))
    )


def _next_target(wave: int, subject: CatalogEntity, target: CatalogEntity) -> bool:
    if wave == SECOND_WAVE:
        return (subject.kind, target.kind) in {
            (LABEL, RELEASE),
            (RELEASE, ARTIST),
            (ARTIST, RELEASE),
        }
    return target.kind in {ARTIST, LABEL, RELEASE, RECORDING}
