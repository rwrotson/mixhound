# container.py

- `main.py` builds the FastAPI app. `container.py` composes clients, adapters, services and agents, and owns their lifetimes through the app lifespan.
- Pass resources through dependencies. Keep mutable clients and application state scoped to the container and close resources there.
- Preserve shutdown ordering so queued and active work is settled before its dependencies close. Check wiring with `uv run pytest tests/unit/test_container.py tests/unit/api/test_app.py`.
