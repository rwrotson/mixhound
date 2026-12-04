from urllib.parse import SplitResult, urlsplit

SERVICES = {
    "bandcamp.com": "Bandcamp",
    "youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "soundcloud.com": "SoundCloud",
    "musicbrainz.org": "MusicBrainz",
    "spotify.com": "Spotify",
}


def host_matches(host: str, domain: str) -> bool:
    """Return whether a host is the domain or one of its subdomains."""
    return host == domain or host.endswith("." + domain)


def parse_http_url(url: str) -> SplitResult | None:
    """Parse an HTTP URL with a host and without credentials."""
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
        ):
            return None
        # urlsplit validates the port only when it is accessed.
        _ = parts.port
    except ValueError:
        return None
    return parts


def service_for(url: str) -> str:
    """Return the music service a URL belongs to, or `Other`."""
    host = (urlsplit(url).hostname or "").lower()
    return next((name for domain, name in SERVICES.items() if host_matches(host, domain)), "Other")
