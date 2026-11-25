# research_reuse.py

- Scope reusable research to the research context shared by the participating investigations. Match saved research by intent and remap its reference keys to current reference IDs.
- `refresh` bypasses saved research. Review `runs.py` and `cache.py` for tool result scope and freshness. Public catalog and page data can be shared across investigations.
- Cover reuse and refresh in `tests/unit/services/` with `test_research_reuse.py`, `test_runs.py` and `test_cache.py`.
