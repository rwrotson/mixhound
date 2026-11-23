# services

- Put business rules here. Define collaborator protocols in `ports.py` or beside their consumers. Receive settings and clients as arguments.
- Keep transport, agent runtime and I/O dependencies out of services. See the import-linter contracts in [pyproject.toml](../../../../../pyproject.toml) for exact boundaries.
- Test behavior with fakes under `tests/unit/services/`.
