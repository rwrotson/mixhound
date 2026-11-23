# config.py

- Keep one `Settings` model with the `MIXHOUND_` prefix, `.env`, and `__` between nested sections. Use `SecretStr` for secrets.
- Give each leaf setting a `Field(description=...)` and a line in [.env.example](../../../../.env.example). Check defaults and documentation with `uv run pytest tests/unit/test_config.py`.
- Load server settings at its entry point and inject settings or derived values through the container. The eval CLI loads its own settings. Keep application layers out of `config.py`.
