"""Control channel: a localhost-only request/response socket for driving the pipeline.

Separate from the broadcast WebSocket in `outputs/ws.py`, and deliberately so. The two
have opposite binding requirements:

  outputs/ws.py   binds 0.0.0.0 because clients are the point -- a phone, a tablet, a
                  projector machine. Read-only touch data; no authority.
  this            binds 127.0.0.1 because it can recalibrate the rig. At a public event
                  on venue wifi, an open control port is somebody stopping the show.

You cannot satisfy both on one socket, which is why this is its own channel rather than
inbound messages on the broadcast one. An optional shared token adds a second layer for
the case where localhost itself is shared.

Commands are queued, not executed here. The frame loop drains them between frames so they
see consistent state and never race a detection pass -- see `commands.py`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_CONTROL_PORT = 8766

# Anything beyond this is a client that has stopped reading its own replies.
MAX_QUEUED_COMMANDS = 64


@dataclass
class Command:
    """One queued request, plus the way to answer it."""

    name: str
    params: dict = field(default_factory=dict)
    request_id: Any = None
    _server: "ControlServer | None" = None
    _connection: Any = None

    def respond(self, result: dict) -> None:
        self._reply({"id": self.request_id, "ok": True, "result": result})

    def fail(self, message: str, kind: str = "error") -> None:
        self._reply({"id": self.request_id, "ok": False, "error": {"type": kind, "message": message}})

    def _reply(self, payload: dict) -> None:
        if self._server is not None and self._connection is not None:
            self._server.send(self._connection, payload)


class ControlServer:
    """Accepts JSON command requests on loopback and queues them for the frame loop."""

    def __init__(
        self,
        port: int = DEFAULT_CONTROL_PORT,
        host: str = "127.0.0.1",
        token: str | None = None,
    ) -> None:
        self.port = port
        self.host = host
        self.token = token
        self.started = False

        self._queue: deque[Command] = deque()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: asyncio.Future | None = None
        self._ready = threading.Event()
        self._dropped = 0

        if host not in ("127.0.0.1", "localhost", "::1"):
            # Not silently allowed: binding this to a routable address hands the rig's
            # calibration to anyone who can reach the port.
            raise ValueError(
                f"control channel refuses to bind {host!r}; it must stay on loopback. "
                f"Tunnel over SSH if you need it from another machine."
            )

        self.start()

    # -- lifecycle ------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="control")
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            log.warning("control channel did not come up within 5s on port %d", self.port)

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except Exception:  # noqa: BLE001
            log.exception("control channel stopped")
        finally:
            try:
                self._loop.close()
            finally:
                self._ready.set()

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        async with serve(self._handle, self.host, self.port):
            self.started = True
            log.info(
                "control channel on ws://%s:%d%s",
                self.host,
                self.port,
                " (token required)" if self.token else "",
            )
            self._shutdown = asyncio.get_running_loop().create_future()
            self._ready.set()
            await self._shutdown

    async def _handle(self, connection) -> None:
        log.info("control client connected")
        try:
            async for raw in connection:
                self._accept(connection, raw)
        finally:
            log.info("control client disconnected")

    def close(self) -> None:
        if self._loop is None or not self._loop.is_running():
            return

        def resolve() -> None:
            if self._shutdown is not None and not self._shutdown.done():
                self._shutdown.set_result(None)

        self._loop.call_soon_threadsafe(resolve)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.started = False

    # -- inbound --------------------------------------------------------------------

    def _accept(self, connection, raw: str | bytes) -> None:
        """Parse and queue one request. Runs on the loop thread."""
        try:
            message = json.loads(raw)
        except (TypeError, ValueError) as exc:
            self.send(connection, {"ok": False, "error": {"type": "parse", "message": str(exc)}})
            return

        if not isinstance(message, dict):
            self.send(connection, {"ok": False, "error": {"type": "parse", "message": "expected an object"}})
            return

        request_id = message.get("id")
        name = message.get("command")

        if self.token and message.get("token") != self.token:
            self.send(
                connection,
                {"id": request_id, "ok": False, "error": {"type": "auth", "message": "bad or missing token"}},
            )
            return

        if not isinstance(name, str) or not name:
            self.send(
                connection,
                {"id": request_id, "ok": False, "error": {"type": "parse", "message": "missing 'command'"}},
            )
            return

        params = message.get("params") or {}
        if not isinstance(params, dict):
            self.send(
                connection,
                {"id": request_id, "ok": False, "error": {"type": "parse", "message": "'params' must be an object"}},
            )
            return

        with self._lock:
            if len(self._queue) >= MAX_QUEUED_COMMANDS:
                # Shed rather than grow without bound: a client that floods commands and
                # never reads replies must not be able to starve the frame loop.
                self._dropped += 1
                self.send(
                    connection,
                    {
                        "id": request_id,
                        "ok": False,
                        "error": {"type": "overloaded", "message": "control queue full"},
                    },
                )
                return
            self._queue.append(
                Command(name=name, params=params, request_id=request_id, _server=self, _connection=connection)
            )

    def drain(self) -> list[Command]:
        """Take every queued command. Called from the frame loop, between frames."""
        with self._lock:
            pending = list(self._queue)
            self._queue.clear()
        return pending

    # -- outbound -------------------------------------------------------------------

    def send(self, connection, payload: dict) -> None:
        """Reply to one client. Safe to call from any thread."""
        if self._loop is None or not self._loop.is_running():
            return
        message = json.dumps(payload, default=_fallback)
        self._loop.call_soon_threadsafe(
            lambda: asyncio.ensure_future(_send(connection, message))
        )


async def _send(connection, message: str) -> None:
    try:
        await connection.send(message)
    except Exception:  # noqa: BLE001 - client vanished mid-reply; nothing to do
        pass


def _fallback(value):
    """Last-resort JSON encoder: numpy scalars and arrays leak in easily from config."""
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
