# graph

- Preserve identity scope and provenance when `build.py` merges catalog facts or remaps keys. Keep `expand.py` within the run budget.
- `rank.py` proposes leads subject to the normal verification pipeline. Preserve snapshot compatibility in `snapshot.py` and idempotent publication recovery across `publication.py` and `services/research_contexts.py`.
- Test ranking and persistence under `tests/unit/services/graph/`.
