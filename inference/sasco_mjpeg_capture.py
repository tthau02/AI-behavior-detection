"""Decode the loopback MJPEG feed from SASCO using header-only authentication."""

from __future__ import annotations

import re
from http.client import HTTPConnection, HTTPException, HTTPResponse
from urllib.parse import urlsplit

import cv2
import numpy as np

from core.exceptions import StreamConnectionError

_FEED_PATH = re.compile(r"/api/cameras/ai/feed/[0-9a-fA-F-]{36}")
_MAX_LINE_BYTES = 1024
_MAX_FRAME_BYTES = 4 * 1024 * 1024
_IO_ERRORS = (OSError, HTTPException, ValueError)


def validate_feed_source(source: str | int) -> None:
    """Keep the bearer token on the SASCO loopback feed."""
    try:
        url = urlsplit(str(source))
        if (
            url.scheme == "http"
            and url.hostname in {"127.0.0.1", "::1"}
            and url.port
            and url.username is None
            and url.password is None
            and not (url.query or url.fragment)
            and _FEED_PATH.fullmatch(url.path)
        ):
            return
    except ValueError:
        pass
    raise StreamConnectionError("The authenticated camera source must be a SASCO loopback feed.")


class SascoMjpegCapture:
    def __init__(self, source: str, token: str) -> None:
        url = urlsplit(source)
        self._connection = HTTPConnection(url.hostname or "", url.port, timeout=5)
        self._response: HTTPResponse | None = None
        self._boundary = b""
        try:
            self._connection.request("GET", url.path, headers={"Authorization": f"Bearer {token}"})
            self._response = self._connection.getresponse()
            boundary = self._response.headers.get_param("boundary")
            if (
                self._response.status != 200
                or self._response.headers.get_content_type() != "multipart/x-mixed-replace"
                or not isinstance(boundary, str)
                or not (1 <= len(boundary) <= 70)
            ):
                self.release()
                return
            self._boundary = b"--" + boundary.encode("ascii")
        except _IO_ERRORS:
            self.release()

    def isOpened(self) -> bool:
        return self._response is not None

    def get(self, _prop: int) -> float:
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        response = self._response
        if response is None:
            return False, None
        try:
            delimiter = response.readline(_MAX_LINE_BYTES)
            if delimiter in (b"\r\n", b"\n"):
                delimiter = response.readline(_MAX_LINE_BYTES)
            if delimiter.rstrip(b"\r\n") != self._boundary:
                return False, None

            length = 0
            for _ in range(16):
                line = response.readline(_MAX_LINE_BYTES)
                if line in (b"\r\n", b"\n"):
                    break
                name, separator, value = line.partition(b":")
                if not separator or len(line) == _MAX_LINE_BYTES:
                    return False, None
                if name.strip().lower() == b"content-length":
                    length = int(value.strip())
            else:
                return False, None
            if not 1 <= length <= _MAX_FRAME_BYTES:
                return False, None

            encoded = response.read(length)
            if len(encoded) != length:
                return False, None
            decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            return decoded is not None, decoded
        except (OSError, HTTPException, ValueError, cv2.error):
            return False, None

    def release(self) -> None:
        response, self._response = self._response, None
        self._connection.close()
        if response is not None:
            response.close()
