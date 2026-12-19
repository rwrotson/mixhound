import json
import re
from urllib.parse import quote, quote_plus

_PRIVATE = re.compile(r"authorization|cookie|api.?key|secret|password|extra_headers", re.IGNORECASE)
_CREDENTIAL = re.compile(
    r"(?i)(?:bearer\s+|(?:token|api[_-]?key|password|signature|secret|(?<=[?&])key)=)[^\s&#\"'<>]+"
)


def redact_text(value: str, secrets: tuple[str, ...]) -> str:
    """Remove known credentials and recognizable credential syntax."""
    for secret in secrets:
        # Request URLs carry a secret percent-encoded.
        for form in dict.fromkeys((secret, quote(secret, safe=""), quote_plus(secret))):
            value = value.replace(form, "[redacted]")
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
        # Model tool calls may carry structured arguments as a JSON string.
        if value.lstrip().startswith(("{", "[")) and _PRIVATE.search(value):
            try:
                decoded = json.loads(value)
            except ValueError, RecursionError:
                pass
            else:
                cleaned = redact_payload(decoded, secrets)
                if cleaned != decoded:
                    return json.dumps(cleaned)
        return redact_text(value, secrets)
    return value
