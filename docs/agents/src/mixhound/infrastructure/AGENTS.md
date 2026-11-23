# infrastructure

- Implement I/O ports for HTTP, catalogs, web search, LLM providers, storage and logging. Keep FastAPI and Starlette out of adapters. Let the [container](../container.md) own server resources.
- Keep direct imports of deadwax and the Claude Agent SDK here. Preserve application-facing types and errors at adapter boundaries.
- Test adapters offline under `tests/unit/infrastructure/` with fake transports or temporary storage.
