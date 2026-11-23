from mixhound.services.graph.model import Graph

MAX_NEIGHBORS = 8
MAX_GRAPH_TEXT = 1200


def neighbors(graph: Graph, key: str, kind: str | None, status: str = "") -> str:
    """Show sourced incident edges, preserving the stored direction."""
    lines = [status] if status else []
    edges = sorted(
        (relation, right if left == key else left, left == key)
        for left, relation, right in graph.edges
        if key in (left, right) and (kind is None or kind == relation)
    )
    if not edges:
        lines.append("No matching neighbors are known.")
    for relation, target, outgoing in edges[:MAX_NEIGHBORS]:
        entity = graph.nodes[target].entity
        name = " — ".join(part for part in (entity.artist, entity.name) if part)
        name = " ".join(name.split())[:100]
        edge = (key, relation, target) if outgoing else (target, relation, key)
        sources = sorted({source.name for fact in graph.edges[edge] for source in fact.sources})
        source_text = " ".join(", ".join(sources).split())[:64] or "no source listed"
        arrow = "→" if outgoing else "←"
        line = (
            f"{arrow} {relation} · [{graph.handle(target)}] {name} ({entity.kind}) · {source_text}"
        )
        if sum(len(item) + 1 for item in lines) + len(line) > MAX_GRAPH_TEXT:
            break
        lines.append(line)
    return "\n".join(lines)
