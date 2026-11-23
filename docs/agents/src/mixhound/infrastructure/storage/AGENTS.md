# storage

- Keep memory and JSON implementations aligned with repository protocols. Preserve compatibility with persisted records and immutable run inputs.
- Use `FileStore` transactions and atomic replacement for read-modify-write operations. Keep blocking disk work off the event loop. Preserve the owner lock that limits run execution and recovery to one process.
- Test backends and ownership in `tests/unit/infrastructure/` with `test_storage.py` and `test_owner.py`.
