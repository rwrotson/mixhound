# memory

- Define repository protocols for research contexts, investigations, runs and diagnostics in `repository.py`. Put adapters in [infrastructure/storage](../infrastructure/storage/AGENTS.md).
- Build run history and feedback snapshots in `context.py`. Preserve snapshot isolation so later feedback leaves existing run inputs intact.
