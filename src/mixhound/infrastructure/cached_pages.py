from base64 import b64decode, b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit
from zlib import compress, decompress

from pydantic import TypeAdapter

from mixhound.services.cache import CacheSpace, fingerprint, remember, typed_codec
from mixhound.services.pages import GONE_STATUSES, VERIFY_PAGE_BYTES
from mixhound.services.ports import HTML, PAGE_BYTES, Accept, Cache, FetchError, PageFetch


@dataclass(frozen=True)
class _Page:
    url: str
    content: str = ""
    status: int | None = None
    error: str = ""


_PAGE = TypeAdapter(_Page)


class CachedPages:
    """Reuse successful public HTML fetches and remember explicit removals."""

    def __init__(self, fetch: PageFetch, cache: Cache) -> None:
        self.fetch = fetch
        self.cache = cache

    async def page(
        self,
        url: str,
        *,
        max_bytes: int = PAGE_BYTES,
        truncate: bool = False,
        accept: Accept = HTML,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[str, bytes]:
        """Return response bytes with the same fetch limits as the upstream request."""
        if accept != HTML or headers or max_bytes > VERIFY_PAGE_BYTES:
            return await self.fetch.page(
                url, max_bytes=max_bytes, truncate=truncate, accept=accept, headers=headers
            )
        parts = urlsplit(url)
        private = bool(parts.query or parts.fragment or parts.username)
        space = CacheSpace("web-page-v2", None, private=private)

        async def fetch() -> _Page:
            try:
                final, content = await self.fetch.page(url, max_bytes=max_bytes, truncate=truncate)
            except FetchError as error:
                if error.status not in GONE_STATUSES:
                    raise
                return _Page(url, status=error.status, error=error.code)
            return _Page(final, b64encode(compress(content)).decode("ascii"))

        cached = await remember(
            self.cache,
            space,
            fingerprint(url, max_bytes, truncate),
            fetch,
            typed_codec(_PAGE, keep=lambda value: private or not urlsplit(value.url).query),
        )
        if cached.status is not None:
            raise FetchError(cached.error, cached.status)
        return cached.url, decompress(b64decode(cached.content))

    async def json(
        self, url: str, *, max_bytes: int = PAGE_BYTES, headers: Mapping[str, str] | None = None
    ) -> object:
        """Reuse JSON responses fetched without custom request headers."""
        if headers or max_bytes > VERIFY_PAGE_BYTES:
            return await self.fetch.json(url, max_bytes=max_bytes, headers=headers)
        parts = urlsplit(url)
        space = CacheSpace("web-json-v1", None, private=bool(parts.query or parts.username))
        return await remember(
            self.cache,
            space,
            fingerprint(url, max_bytes),
            lambda: self.fetch.json(url, max_bytes=max_bytes),
        )
