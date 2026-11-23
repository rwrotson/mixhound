import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from html.parser import HTMLParser
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from mixhound.models.research import PageDigest
from mixhound.services.cache import CacheSpace, remember, typed_codec
from mixhound.services.identity import contains_words, fold, normalize
from mixhound.services.ports import Cache, PageFetch

PAGE_TEXT_LIMIT = 20_000
# What a focused page is shortened to: paragraphs naming the focus, then the page's start.
FOCUS_TARGET = 5_000
# Shorter names ("U2" aside) match too much prose to select paragraphs by.
MIN_FOCUS_NAME = 3
MAX_TRACK_LINE = 200
TRUNCATED = "\n[truncated]"
MAX_GIST = 3
MAX_MENTIONS = 30
MAX_QUOTE = 160
MAX_MENTION_FIELD = 200
_SKIPPED = {"script", "style", "noscript", "svg", "template", "head"}
_BLOCKS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    "dt", "dd", "td", "th", "table", "ul", "ol", "header", "footer", "blockquote",
}  # fmt: skip
_JSON_LD_KEYS = ("name", "genre", "keywords", "byArtist", "datePublished", "description")
_SPACES = re.compile(r"[ \t\f\v]+")
_LINES = re.compile(r"\n\s*\n+")
# Tracklist lines: "1. ", "A2 ", a running time, or "Artist - Title" with any dash.
_TRACK_LINE = re.compile(
    r"^\s*(?:\d{1,3}[.)]|[A-D]\d{1,2})\s|(?<![\d:])\d{1,2}:\d{2}(?![\d:])|\S\s[-\u2013\u2014]\s\S"
)


class _TextParser(HTMLParser):
    """Collects a page's title, description, JSON-LD and visible text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.description = ""
        self.json_ld: list[str] = []
        self.parts: list[str] = []
        self._skipping: list[str] = []
        self._in_title = False
        self._in_json_ld = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "title":
            self._in_title = True
        elif tag == "meta" and (values.get("name") or values.get("property") or "").lower() in {
            "description",
            "og:description",
        }:
            self.description = self.description or (values.get("content") or "")
        elif tag == "script" and values.get("type") == "application/ld+json":
            self._in_json_ld = True
        if tag in _SKIPPED:
            self._skipping.append(tag)
        elif tag in _BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag == "script":
            self._in_json_ld = False
        if self._skipping and self._skipping[-1] == tag:
            self._skipping.pop()
        if tag in _BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_json_ld:
            self.json_ld.append(data)
        elif not self._skipping:
            self.parts.append(data)


def _json_ld_facts(raw: str) -> list[str]:
    """Return the descriptive JSON-LD fields of one script block."""
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = data.get("@graph", [data])
    items = data if isinstance(data, list) else []
    facts: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in _JSON_LD_KEYS:
            value = item.get(key)
            if isinstance(value, dict):
                value = value.get("name")
            if value:
                facts.append(f"{key}: {json.dumps(value, ensure_ascii=False)[:500]}")
    return facts


def _collapse(text: str) -> str:
    lines = (_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return _LINES.sub("\n\n", "\n".join(lines)).strip()


@dataclass(frozen=True)
class PageText:
    """A page's header lines (title, description, structured data) and visible body text."""

    header: tuple[str, ...]
    body: str

    def text(self) -> str:
        """Header and body as one text."""
        header = "\n".join(self.header)
        return f"{header}\n\n{self.body}".strip() if header else self.body


_PARSED_PAGE = typed_codec(TypeAdapter(PageText))


async def read_page(fetch: PageFetch, url: str, cache: Cache | None) -> tuple[str, PageText]:
    """Fetch a page and reuse parsing work for identical response bytes."""
    final, body = await fetch.page(url, truncate=True)
    if cache is None:
        return final, parse_page(body)
    urls = (urlsplit(url), urlsplit(final))
    space = CacheSpace(
        "parsed-page-v1", None, private=any(item.query or item.username for item in urls)
    )

    async def compute() -> PageText:
        return parse_page(body)

    parsed = await remember(cache, space, sha256(body).hexdigest(), compute, _PARSED_PAGE)
    return final, parsed


def _cap(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + TRUNCATED


def parse_page(content: bytes) -> PageText:
    """Read a page's title, description, structured data and visible text."""
    parser = _TextParser()
    parser.feed(content.decode("utf-8", errors="replace"))
    parser.close()
    header = [
        f"Title: {_collapse(parser.title)}" if parser.title.strip() else "",
        f"Description: {_collapse(parser.description)}" if parser.description.strip() else "",
        *(fact for raw in parser.json_ld for fact in _json_ld_facts(raw)),
    ]
    return PageText(tuple(line for line in header if line), _collapse("".join(parser.parts)))


def page_text(content: bytes, limit: int = PAGE_TEXT_LIMIT) -> str:
    """Return a page's title, description, structured data and visible text, capped."""
    return _cap(parse_page(content).text(), limit)


def _tracklist(paragraph: str) -> bool:
    """Whether at least half of a paragraph's lines read like tracklist entries."""
    lines = [line for line in paragraph.splitlines() if line.strip()]
    tracks = sum(len(line) <= MAX_TRACK_LINE and bool(_TRACK_LINE.search(line)) for line in lines)
    return bool(lines) and 2 * tracks >= len(lines)


def _omitted(count: int) -> str:
    return f"[… {count} paragraph{'s' if count > 1 else ''} without the focus names omitted]"


def focused_text(
    page: PageText,
    names: Iterable[str],
    target: int = FOCUS_TARGET,
    limit: int = PAGE_TEXT_LIMIT,
) -> str:
    """Shorten a long page to its header, tracklists and paragraphs naming any of `names`.

    Room left under `target` is filled with the page's first other paragraphs; the omitted
    ones are marked. A page within `target` is returned whole.
    """
    whole = page.text()
    if len(whole) <= target:
        return whole
    keys = [
        key for key in dict.fromkeys(fold(name) for name in names) if len(key) >= MIN_FOCUS_NAME
    ]
    paragraphs = page.body.split("\n\n")
    kept = [
        _tracklist(paragraph) or any(contains_words(fold(paragraph), key) for key in keys)
        for paragraph in paragraphs
    ]
    size = sum(len(line) + 1 for line in page.header) + sum(
        len(paragraph) + 2 for paragraph, keep in zip(paragraphs, kept, strict=True) if keep
    )
    for index, paragraph in enumerate(paragraphs):
        if kept[index]:
            continue
        if size + len(paragraph) + 2 > target:
            break
        kept[index] = True
        size += len(paragraph) + 2
    return _cap(PageText(page.header, _join_kept(paragraphs, kept)).text(), limit)


def _join_kept(paragraphs: list[str], kept: list[bool]) -> str:
    """The kept paragraphs, each run of omitted ones replaced by a marker."""
    parts: list[str] = []
    skipped = 0
    for paragraph, keep in zip(paragraphs, kept, strict=True):
        if not keep:
            skipped += 1
            continue
        if skipped:
            parts.append(_omitted(skipped))
            skipped = 0
        parts.append(paragraph)
    if skipped:
        parts.append(_omitted(skipped))
    return "\n\n".join(parts)


def verified_digest(digest: PageDigest, source: str) -> PageDigest:
    """The digest without the mentions whose quote does not occur in the page text."""
    page = normalize(source)
    mentions = [
        mention
        for mention in digest.mentions
        if (quote := normalize(mention.quote)) and quote in page and mention.artist.strip()
    ]
    return PageDigest(gist=digest.gist, mentions=mentions)


def digest_text(header: Iterable[str], digest: PageDigest, chars: int) -> str | None:
    """A verified digest as page text under the page's header; None when nothing was found."""
    if not digest.mentions:
        return None
    lines = [*header, ""]
    gist = [line.strip() for line in digest.gist if line.strip()][:MAX_GIST]
    if gist:
        lines += ["Gist:", *(f"  {line[:MAX_MENTION_FIELD]}" for line in gist)]
    lines.append("Mentions (quotes checked against the page):")
    for mention in digest.mentions[:MAX_MENTIONS]:
        name = mention.artist.strip()[:MAX_MENTION_FIELD]
        if mention.title and mention.title.strip():
            name += f" — {mention.title.strip()[:MAX_MENTION_FIELD]}"
        relation = mention.relation.strip()[:MAX_MENTION_FIELD]
        quote = mention.quote.strip()[:MAX_QUOTE]
        parts = [name, relation, f'"{quote}"'] if relation else [name, f'"{quote}"']
        lines.append("- " + " · ".join(parts))
    lines.append(f"[condensed from {chars} characters of page text]")
    return "\n".join(lines).strip()
