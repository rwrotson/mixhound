# llm

- Centralize provider and model construction in `factory.py`. Keep provider-specific request handling inside its adapter and preserve error classification used for fallbacks.
- Test model selection and fallback with offline doubles in `tests/unit/infrastructure/llm/test_factory.py`.
