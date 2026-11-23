import asyncio

from pydantic_ai import RunContext
from pydantic_ai.framing import wrap

from mixhound.tools.deps import ToolDeps
from mixhound.tools.orchestration import CATALOG_FACTS, NOT_AGENTIC

GRAPH_LIMIT = "Graph tool limit reached for this run. Continue with web research."


async def graph_neighbors(ctx: RunContext[ToolDeps], node: str, kind: str | None = None) -> str:
    """Read the known neighbors of a node without a catalog request.

    Args:
        node: A looked-up reference ID or graph handle shown by a tool.
        kind: Optional exact edge type, such as label, sublabel, or credit.
    """
    workspace = ctx.deps.workspace
    if workspace is None:
        return NOT_AGENTIC
    if not workspace.take_graph_call():
        return GRAPH_LIMIT
    return wrap(
        CATALOG_FACTS, workspace.graph_neighbors(node.strip(), kind.strip() if kind else None)
    )


async def expand(ctx: RunContext[ToolDeps], node: str) -> str:
    """Look up a known recording, artist, label, or release and show its neighbors.

    Args:
        node: A looked-up reference ID or graph handle shown by a tool.
    """
    deps = ctx.deps
    workspace = deps.workspace
    if workspace is None:
        return NOT_AGENTIC
    if not workspace.take_graph_call():
        return GRAPH_LIMIT
    deadline = asyncio.get_running_loop().time() + max(0.0, deps.call.seconds - deps.elapsed())
    return wrap(CATALOG_FACTS, await workspace.expand_node(node.strip(), deadline))
