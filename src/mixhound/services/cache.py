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


@dataclass
class _RunReuse:
    research_context_id: UUID | None
    refresh: bool
    hit: Callable[[str], None]
    values: dict[tuple[str, str], object] = field(default_factory=dict)
    locks: dict[tuple[str, str], asyncio.Lock] = field(default_factory=dict)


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


def _scoped(space: CacheSpace, key: str, run: _RunReuse) -> tuple[str, str] | None:
    if space.private and run.research_context_id is None:
        return None
    if space.private:
        return f"investigation-{space.name}", f"{run.research_context_id}:{key}"
    return space.name, key


async def cached_value(cache: Cache, space: CacheSpace, key: str) -> object:
    """Read a cached observation without initiating work for a miss."""
    run = _reuse.get()
    address = (
        _scoped(space, key, run)
        if run is not None
        else (None if space.private else (space.name, key))
    )
    if address is None:
        return None
    if run is not None and address in run.values:
        return run.values[address]
    _, raw = await cache.get(*address)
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
    if run is not None:
        scoped = _scoped(space, key, run)
        if scoped is None:
            return await compute()
        async with run.locks.setdefault(scoped, asyncio.Lock()):
            return await _remember_run(cache, scoped, compute, codec, run)
    if space.private:
        return await compute()
    found, raw = await cache.get(space.name, key)
    if found:
        try:
            return codec.decode(raw)
        except TypeError, ValueError, KeyError:
            pass
    value = await compute()
    if codec.keep(value):
        await cache.set(space.name, key, codec.encode(value), space.ttl)
    return value


async def _remember_run[T](
    cache: Cache,
    address: tuple[str, str],
    compute: Callable[[], Awaitable[T]],
    codec: CacheCodec[T],
    run: _RunReuse,
) -> T:
    namespace, key = address
    if address in run.values:
        run.hit(namespace)
        return codec.decode(run.values[address])
    if not run.refresh:
        found, raw = await cache.get(namespace, key)
        if found:
            try:
                value = codec.decode(raw)
            except TypeError, ValueError, KeyError:
                pass
            else:
                run.values[address] = raw
                run.hit(namespace)
                return value
    value = await compute()
    if codec.keep(value):
        raw = codec.encode(value)
        run.values[address] = raw
        await cache.set(namespace, key, raw, None)
    return value
