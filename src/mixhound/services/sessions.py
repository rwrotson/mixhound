from collections.abc import Callable
from uuid import UUID

from mixhound.memory.repository import RunRepository, SessionRepository
from mixhound.models.domain import (
    DiscoveryReference,
    DiscoveryRun,
    DiscoverySettings,
    FeedbackEvent,
    FeedbackState,
    Investigation,
    Polarity,
)
from mixhound.services.errors import InvalidInputError, NotFoundError
from mixhound.services.identity import parse_manual_references
from mixhound.services.pages import PageInspector, PageRecording
from mixhound.services.ports import FetchError
from mixhound.services.research_contexts import ResearchContextService


class SessionNotFoundError(NotFoundError):
    """A session does not exist."""


class RunNotFoundError(NotFoundError):
    """A run does not exist."""


class TrackNotFoundError(NotFoundError):
    """A run has no result or lead with the requested ID."""


class SessionReferenceNotFoundError(NotFoundError):
    """A reference ID is absent from the session."""


class InvalidSessionReferenceError(InvalidInputError):
    """A session reference is malformed or points outside the session."""


class InvalidFeedbackError(InvalidInputError):
    """A feedback action lacks the fields it needs."""


class URLResolveError(InvalidInputError):
    """A public URL does not describe a recording that could be read."""


async def require_session(sessions: SessionRepository, session_id: UUID) -> Investigation:
    """Return a session or raise SessionNotFoundError."""
    session = await sessions.get(session_id)
    if session is None:
        raise SessionNotFoundError("Session not found")
    return session


async def update_session(
    sessions: SessionRepository, session_id: UUID, change: Callable[[Investigation], None]
) -> Investigation:
    """Update an existing session or raise SessionNotFoundError."""
    session = await sessions.update(session_id, change)
    if session is None:
        raise SessionNotFoundError("Session not found")
    return session


async def require_run(runs: RunRepository, run_id: UUID) -> DiscoveryRun:
    """Return a run or raise RunNotFoundError."""
    run = await runs.get(run_id)
    if run is None:
        raise RunNotFoundError("Run not found")
    return run


class SessionService:
    """Sessions, their references and feedback, and the defaults of new sessions."""

    def __init__(
        self,
        sessions: SessionRepository,
        runs: RunRepository,
        inspector: PageInspector,
        research_contexts: ResearchContextService,
    ) -> None:
        self.sessions = sessions
        self.runs = runs
        self.inspector = inspector
        self.research_contexts = research_contexts

    async def list_all(self) -> list[Investigation]:
        """Return every session, oldest first."""
        return await self.sessions.list()

    async def get(self, session_id: UUID) -> Investigation:
        """Return one session."""
        return await require_session(self.sessions, session_id)

    async def create(
        self,
        name: str,
        instructions: str,
        references: list[DiscoveryReference],
        settings: DiscoverySettings | None,
        *,
        research_context_id: UUID | None = None,
    ) -> Investigation:
        """Create a session; without settings it starts from the defaults."""
        session = Investigation(
            name=name,
            instructions=instructions,
            references=references,
            settings=settings if settings is not None else await self.sessions.default_settings(),
        )
        investigation = (
            await self.research_contexts.create(name)
            if research_context_id is None
            else await self.research_contexts.get(research_context_id)
        )
        session.research_context_id = investigation.id
        await self.sessions.save(session)
        return session

    async def rename(self, session_id: UUID, name: str) -> Investigation:
        """Rename a session."""

        def rename(session: Investigation) -> None:
            session.name = name

        return await update_session(self.sessions, session_id, rename)

    async def default_settings(self) -> DiscoverySettings:
        """Return the settings new sessions start from."""
        return await self.sessions.default_settings()

    async def save_default_settings(self, settings: DiscoverySettings) -> DiscoverySettings:
        """Replace the settings new sessions start from."""
        await self.sessions.save_default_settings(settings)
        return settings

    async def add_reference(self, session_id: UUID, reference: DiscoveryReference) -> Investigation:
        """Validate and append one reference."""
        await self._validate_reference(session_id, reference)
        return await update_session(
            self.sessions, session_id, lambda session: session.references.append(reference)
        )

    async def add_manual(self, session_id: UUID, lines: str, polarity: Polarity) -> Investigation:
        """Parse typed `Artist — Track` lines and append their references."""

        def append(session: Investigation) -> None:
            try:
                parsed = parse_manual_references(lines)
            except ValueError as error:
                raise InvalidSessionReferenceError(str(error)) from error
            session.references.extend(
                DiscoveryReference(kind="manual", artist=artist, title=title, polarity=polarity)
                for artist, title in parsed
            )

        return await update_session(self.sessions, session_id, append)

    async def update_reference(
        self, session_id: UUID, reference: DiscoveryReference
    ) -> Investigation:
        """Replace an existing reference after checking its target."""
        await self._validate_reference(session_id, reference)

        def replace(session: Investigation) -> None:
            for index, item in enumerate(session.references):
                if item.id == reference.id:
                    session.references[index] = reference
                    return
            raise SessionReferenceNotFoundError("Reference not found")

        return await update_session(self.sessions, session_id, replace)

    async def delete_reference(self, session_id: UUID, reference_id: UUID) -> Investigation:
        """Delete one reference."""

        def delete(session: Investigation) -> None:
            remaining = [item for item in session.references if item.id != reference_id]
            if len(remaining) == len(session.references):
                raise SessionReferenceNotFoundError("Reference not found")
            session.references = remaining

        return await update_session(self.sessions, session_id, delete)

    async def record_feedback(
        self, run_id: UUID, track_id: UUID, fields: dict[str, object]
    ) -> FeedbackState:
        """Validate and record a feedback action on a result; return its new state."""
        if fields.get("action") == "mark" and (
            fields.get("polarity") is None
            or (fields.get("polarity") != "neutral" and fields.get("weight") is None)
        ):
            raise InvalidFeedbackError("A polarity, and a weight unless neutral, are required")
        run = await require_run(self.runs, run_id)

        def append(session: Investigation) -> None:
            if run.id not in session.run_ids or all(
                track.id != track_id for track in run.results + run.unverified_leads
            ):
                raise TrackNotFoundError("Track not found")
            event = FeedbackEvent.model_validate({"run_id": run.id, "track_id": track_id, **fields})
            session.feedback_events.append(event)

        session = await self.sessions.update(run.session_id, append)
        if session is None:
            raise TrackNotFoundError("Track not found")
        return session.feedback_for(track_id)

    async def resolve_url(self, url: str) -> PageRecording:
        """Read the recording a public URL describes."""
        try:
            return await self.inspector.resolve(url)
        except FetchError as error:
            raise URLResolveError(f"The page could not be read: {error}") from error

    async def _validate_reference(self, session_id: UUID, reference: DiscoveryReference) -> None:
        """Check that the reference's target exists."""
        session = await self.get(session_id)
        if reference.kind == "previous_result" and not await self._has_result(
            session, reference.previous_track_id
        ):
            raise InvalidSessionReferenceError("Previous result not found")
        if reference.kind == "url" and not reference.url:
            raise InvalidSessionReferenceError("URL is required")

    async def _has_result(self, session: Investigation, track_id: UUID | None) -> bool:
        """Whether a run of the session published the track."""
        if track_id is None:
            return False
        for run_id in session.run_ids:
            run = await self.runs.get(run_id)
            if run is not None and any(track.id == track_id for track in run.results):
                return True
        return False
