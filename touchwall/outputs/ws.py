"""WebSocket output: per-frame JSON for web clients.

    {"t": 1234567.89,
     "touches": [{"id": 12, "phase": "move", "x": 0.4312, "y": 0.7719, "pressure": 0.6}]}

The server's frame loop is synchronous and websockets is asyncio, so the event loop runs
in a daemon thread and frames are handed across with `call_soon_threadsafe`. Everything
touching the socket stays on the loop thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading

log = logging.getLogger(__name__)


class WebSocketOutput:
    """Broadcasts the current touch set to every connected client, once per frame."""

    def __init__(self, port: int = 8765, host: str = "0.0.0.0") -> None:
        self.port = port
        self.host = host

        self._clients: set = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: asyncio.Future | None = None
        self._ready = threading.Event()
        self._stopping = False

        self.start()

    # -- lifecycle ------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ws-output")
        self._thread.start()

        # Wait briefly for the bind so a port clash is reported at startup rather than
        # silently swallowed on a background thread.
        if not self._ready.wait(timeout=5.0):
            log.warning("websocket server did not come up within 5s on port %d", self.port)

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except Exception:  # noqa: BLE001
            log.exception("websocket server stopped")
        finally:
            try:
                self._loop.close()
            finally:
                self._ready.set()  # unblock start() even if the bind failed

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        async with serve(self._handle, self.host, self.port):
            log.info("websocket output on ws://%s:%d", self.host, self.port)
            # Serve until close() resolves this. A future rather than loop.stop(), so the
            # coroutine unwinds normally and the server socket is released cleanly.
            self._shutdown = asyncio.get_running_loop().create_future()
            self._ready.set()
            await self._shutdown

    async def _handle(self, connection) -> None:
        self._clients.add(connection)
        log.info("websocket client connected (%d total)", len(self._clients))
        try:
            # Clients are listeners; anything they send is ignored. Awaiting here keeps
            # the connection open until they go away.
            async for _ in connection:
                pass
        finally:
            self._clients.discard(connection)
            log.info("websocket client disconnected (%d left)", len(self._clients))

    def close(self) -> None:
        self._stopping = True
        if self._loop is None or not self._loop.is_running():
            return

        def resolve() -> None:
            if self._shutdown is not None and not self._shutdown.done():
                self._shutdown.set_result(None)

        self._loop.call_soon_threadsafe(resolve)
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # -- sending --------------------------------------------------------------------

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @staticmethod
    def encode(touches: list, timestamp: float) -> str:
        return json.dumps(
            {
                "t": round(timestamp, 4),
                "touches": [
                    {
                        "id": t.id,
                        "phase": t.phase,
                        "x": round(t.surf_xy[0], 4),
                        "y": round(t.surf_xy[1], 4),
                        "pressure": round(t.pressure, 3),
                    }
                    for t in touches
                ],
            },
            separators=(",", ":"),
        )

    def send(self, touches: list, timestamp: float) -> None:
        """Queue one frame for broadcast. Safe to call from the frame loop thread."""
        if self._stopping or self._loop is None or not self._clients:
            return

        payload = self.encode(touches, timestamp)
        self._loop.call_soon_threadsafe(self._broadcast, payload)

    def _broadcast(self, payload: str) -> None:
        from websockets.asyncio.server import broadcast

        # websockets' broadcast writes into each connection's buffer without awaiting, so
        # one slow client cannot stall the others or back up the frame loop.
        broadcast(list(self._clients), payload)
