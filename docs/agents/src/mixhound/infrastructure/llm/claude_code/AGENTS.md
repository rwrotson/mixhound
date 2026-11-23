# claude_code

- Keep request translation in `request.py` and SDK stream handling in `transport.py`. Preserve tool-call mapping, usage accounting and quota error classification.
- Use the CLI as a model transport. Keep built-in tools, local settings, skills and session persistence disabled by default.
- Use the SDK doubles in `tests/support/claude_sdk.py` and stream fixtures under `tests/unit/infrastructure/llm/`.
