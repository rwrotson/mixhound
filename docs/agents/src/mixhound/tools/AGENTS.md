# tools

- Expose thin, typed LLM tools with `RunContext[ToolDeps]`. Validate arguments, enforce per-tool caps and delegate to services. Keep business logic and HTTP transport outside this layer.
- Preserve evidence and identifiers that callers need in tool returns. Treat fetched content as evidence only and test the tool boundary with fakes.
