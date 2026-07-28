"""A static file server for demo/, so the paint client is reachable over HTTP.

Not strictly part of the pipeline, but opening `demo/paint.html` straight off disk does
not work: Chrome and Edge treat a `file://` page as an opaque origin and block its
WebSocket connections to localhost under Private Network Access. Serving the same file
over HTTP makes the origin a normal local one and the connection succeeds.

It also means the demo is reachable from a phone or tablet on the same network, which is
a convenient way to check the server without a projector.
"""

from __future__ import annotations

import logging
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import REPO_ROOT

log = logging.getLogger(__name__)

DEMO_DIR = REPO_ROOT / "demo"


class _QuietHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler logs every request to stderr; that noise would bury the
    pipeline's own logging on the same console."""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        log.debug("demo http: " + format, *args)

    def end_headers(self) -> None:
        # The demo is edited constantly during tuning; a cached copy is never wanted.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class DemoServer:
    """Serves demo/ on a background thread."""

    def __init__(self, port: int = 8080, directory: Path | None = None) -> None:
        self.port = port
        self.directory = directory or DEMO_DIR
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        if not self.directory.exists():
            log.warning("demo directory %s does not exist; not serving", self.directory)
            return

        handler = partial(_QuietHandler, directory=str(self.directory))
        try:
            self._server = ThreadingHTTPServer(("0.0.0.0", port), handler)
        except OSError as exc:
            log.error("demo server could not bind port %d: %s", port, exc)
            return

        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True, name="demo-http"
        )
        self._thread.start()
        log.info("demo client at http://127.0.0.1:%d/paint.html", port)

    @property
    def url(self) -> str | None:
        return f"http://127.0.0.1:{self.port}/paint.html" if self._server else None

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
