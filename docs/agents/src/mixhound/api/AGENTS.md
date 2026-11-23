# api

- Route handlers translate HTTP requests and responses and call services through `deps.py`. Keep business rules in services and agent wiring in the container. Keep `agents`, `tools`, and `pydantic_ai` imports out of this layer.
- Return RFC 9457 problem details through `problems.py`. Keep request and response schemas in `models`.
- Test HTTP behavior under `tests/unit/api/` with fakes.
