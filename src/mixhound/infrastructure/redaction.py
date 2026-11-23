import re

_PRIVATE = re.compile(r"authorization|cookie|api.?key|secret|password|extra_headers", re.IGNORECASE)
_CREDENTIAL = re.compile(
    r"(?i)(?:bearer\s+|(?:token|api[_-]?key|password|signature|secret)=)[^\s&#\"'<>]+"
)


def redact_text(value: str, secrets: tuple[str, ...]) -> str:
    """Remove known credentials and recognizable credential syntax."""
    for secret in secrets:
        value = value.replace(secret, "[redacted]")
    return _CREDENTIAL.sub("[redacted]", value)


def redact_payload(value: object, secrets: tuple[str, ...]) -> object:
    """Remove known secrets and structured credential fields."""
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _PRIVATE.search(key) else redact_payload(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_payload(item, secrets) for item in value]
    if isinstance(value, str):
        return redact_text(value, secrets)
    return value
