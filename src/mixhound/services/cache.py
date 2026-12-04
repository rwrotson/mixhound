import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import UUID

from pydantic import TypeAdapter

from mixhound.services.ports import Cache

DAY = 86_400


def _is_known(value: object) -> bool:
    return value is not None


def _identity(value: object) -> object:
    return value


@dataclass(frozen=True)
class CacheCodec[V]:
    """Whether a computed value is cached, and its JSON form in both directions."""

    keep: Callable[[V], bool] = _is_known
    encode: Callable[[V], object] = _identity
    decode: Callable[[object], V] = _identity  # type: ignore[assignment]  # V is the stored type.


@dataclass(frozen=True)
class CacheSpace:
    """A cache namespace and how long its entries stay fresh."""

    name: str
    ttl: float | None
    private: bool = False

    @property
    def namespace(self) -> str:
        """The logical namespace used in cache-hit metrics."""
        return f"investigation-{self.name}" if self.private else self.name

    @property
    def storage_namespace(self) -> str:
        """The storage namespace for entries written with the current expiry rules."""
        # Older runs wrote finite-TTL entries without an expiry.
        return f"ttl-v1-{self.namespace}" if self.ttl is not None else self.namespace


@dataclass
class _RunReuse:
    research_context_id: UUID | None
    refresh: bool
    hit: Callable[[str], None]
    values: dict[tuple[CacheSpace, str], object] = field(default_factory=dict)
    locks: dict[tuple[CacheSpace, str], asyncio.Lock] = field(default_factory=dict)


_reuse: ContextVar[_RunReuse | None] = ContextVar("mixhound_run_reuse", default=None)


@contextmanager
def run_reuse(
    research_context_id: UUID | None, *, refresh: bool, hit: Callable[[str], None]
) -> Iterator[None]:
    """Apply reuse and freshness settings to the run and its awaited tasks."""
    token = _reuse.set(_RunReuse(research_context_id, refresh, hit))
    try:
        yield
    finally:
        _reuse.reset(token)


def refreshing() -> bool:
    """Whether this run requested fresh upstream data."""
    scope = _reuse.get()
    return scope is not None and scope.refresh


def fingerprint(*parts: object) -> str:
    """Hash canonical inputs without writing them into cache keys or log entries."""
    value = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(value.encode()).hexdigest()


def typed_codec[T](
    adapter: TypeAdapter[T], *, keep: Callable[[T], bool] = _is_known
) -> CacheCodec[T]:
    """Keep validated JSON for a typed result."""
    return CacheCodec(
        keep, lambda value: adapter.dump_python(value, mode="json"), adapter.validate_python
    )


def _address(space: CacheSpace, key: str, run: _RunReuse | None) -> tuple[CacheSpace, str] | None:
    if space.private:
        if run is None or run.research_context_id is None:
            return None
        key = f"{run.research_context_id}:{key}"
    return space, key


async def cached_value(cache: Cache, space: CacheSpace, key: str) -> object:
    """Read a cached observation without initiating work for a miss."""
    run = _reuse.get()
    address = _address(space, key, run)
    if address is None:
        return None
    if run is not None and address in run.values:
        return run.values[address]
    space, key = address
    _, raw = await cache.get(space.storage_namespace, key)
    return raw


async def remember[T](
    cache: Cache,
    space: CacheSpace,
    key: str,
    compute: Callable[[], Awaitable[T]],
    codec: CacheCodec[T] | None = None,
) -> T:
    """Return the cached value or compute, store (when the codec keeps it) and return it."""
    codec = codec or CacheCodec[T]()
    run = _reuse.get()
    address = _address(space, key, run)
    if address is None:
        return await compute()
    if run is not None:
        async with run.locks.setdefault(address, asyncio.Lock()):
            return await _remember_run(cache, address, compute, codec, run)
    space, key = address
    found, raw = await cache.get(space.storage_namespace, key)
    if found:
        try:
            return codec.decode(raw)
        except TypeError, ValueError, KeyError:
            pass
    value = await compute()
    if codec.keep(value):
        await cache.set(space.storage_namespace, key, codec.encode(value), space.ttl)
    return value


async def _remember_run[T](
    cache: Cache,
    address: tuple[CacheSpace, str],
    compute: Callable[[], Awaitable[T]],
    codec: CacheCodec[T],
    run: _RunReuse,
) -> T:
    space, key = address
    if address in run.values:
        run.hit(space.namespace)
        return codec.decode(run.values[address])
    if not run.refresh:
        found, raw = await cache.get(space.storage_namespace, key)
        if found:
            try:
                value = codec.decode(raw)
            except TypeError, ValueError, KeyError:
                pass
            else:
                run.values[address] = raw
                run.hit(space.namespace)
                return value
    value = await compute()
    if codec.keep(value):
        raw = codec.encode(value)
        run.values[address] = raw
        await cache.set(space.storage_namespace, key, raw, space.ttl)
    return value
