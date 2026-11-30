"""Privacy, safety, and credential-redaction utilities."""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

# Matches credentials embedded in URLs like rtsp://user:pass@host:554/stream
_URL_CREDENTIALS_RE = re.compile(
    r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)(?P<userinfo>[^/\s@]+)@(?P<host>[^\s]+)"
)


def redact_stream_url(source: str | int) -> str:
    """Redact credentials from RTSP/HTTP stream URLs before logging or storing.

    Examples:
        rtsp://admin:secret@192.168.1.10:554/stream -> rtsp://***:***@192.168.1.10:554/stream
        0 -> "0"
    """
    if isinstance(source, int):
        return str(source)
    text = str(source).strip()
    if "://" not in text:
        return text
    try:
        parts = urlsplit(text)
        if parts.username is not None or parts.password is not None:
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = f"***:***@{host}"
            if parts.port is not None:
                netloc = f"{netloc}:{parts.port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        pass
    return redact_text_credentials(text)


def redact_text_credentials(text: str) -> str:
    """Redact embedded URL credentials anywhere inside an arbitrary log string."""
    return _URL_CREDENTIALS_RE.sub(r"\g<scheme>***:***@\g<host>", text)
