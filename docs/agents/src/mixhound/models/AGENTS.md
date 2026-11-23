# models

- Keep Pydantic schemas here. Use `domain.py` for domain records, `requests.py` and `responses.py` for HTTP contracts, and `research.py` for model outputs.
- Check API callers and stored records when changing fields or defaults. Keep service, transport and provider dependencies outside schemas.
