from typing import Annotated, Protocol

from fastapi import Depends, Request

from mixhound.models.responses import ProvidersOut
from mixhound.services.research_contexts import ResearchContextService
from mixhound.services.runs import RunService
from mixhound.services.sessions import SessionService


class Services(Protocol):
    """What the routes use from the application resources."""

    @property
    def research_contexts(self) -> ResearchContextService:
        """ResearchContext metadata."""
        ...

    @property
    def sessions(self) -> SessionService:
        """Sessions, references, feedback and default settings."""
        ...

    @property
    def runs(self) -> RunService:
        """Run creation, queueing, cancellation and progress."""
        ...

    @property
    def providers(self) -> ProvidersOut:
        """What the process is configured to use."""
        ...


def services(request: Request) -> Services:
    """Return the resources the lifespan opened."""
    resources: Services = request.state.container
    return resources


def sessions(request: Request) -> SessionService:
    """Return the session service."""
    return services(request).sessions


def research_contexts(request: Request) -> ResearchContextService:
    """Return the investigation service."""
    return services(request).research_contexts


def runs(request: Request) -> RunService:
    """Return the run service."""
    return services(request).runs


ServicesDep = Annotated[Services, Depends(services)]
ResearchContextsDep = Annotated[ResearchContextService, Depends(research_contexts)]
SessionsDep = Annotated[SessionService, Depends(sessions)]
RunsDep = Annotated[RunService, Depends(runs)]
