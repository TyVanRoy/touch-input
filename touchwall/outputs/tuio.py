"""TUIO 1.1 output: the multitouch lingua franca.

TouchDesigner, Processing, openFrameworks, Max and most other creative tools ingest
`/tuio/2Dcur` natively, which is why this is the protocol that makes the server useful
to people who will never read its source.

The 2Dcur profile per frame, all in one OSC bundle:

    /tuio/2Dcur alive  <every live session id>
    /tuio/2Dcur set    <id> <x> <y> <vx> <vy> <accel>     ... one per contact
    /tuio/2Dcur fseq   <frame number>

`alive` is what actually ends a contact: a session id that stops appearing in it is
released by the client. There is no explicit "up" message, which is why the tracker's
full per-frame snapshot -- not just its change events -- is what gets sent here.
"""

from __future__ import annotations

import logging

from pythonosc import osc_bundle_builder, osc_message_builder, udp_client

log = logging.getLogger(__name__)


class TuioOutput:
    """Sends the TUIO 2Dcur profile over UDP."""

    def __init__(self, port: int = 3333, host: str = "127.0.0.1", source: str = "touchwall") -> None:
        self.host = host
        self.port = port
        self.source = source

        self._client = udp_client.SimpleUDPClient(host, port)
        self._frame = 0
        self._previous: dict[int, tuple[float, float, float]] = {}  # id -> (x, y, timestamp)

        log.info("TUIO output to %s:%d", host, port)

    def close(self) -> None:
        # Tell listeners everything has ended, rather than leaving contacts stuck down
        # on screen after the server exits.
        try:
            self.send([], 0.0)
        except OSError:
            pass

    @staticmethod
    def _message(*args) -> "osc_message_builder.OscMessage":
        builder = osc_message_builder.OscMessageBuilder(address="/tuio/2Dcur")
        for arg in args:
            builder.add_arg(arg)
        return builder.build()

    def _velocity(self, touch, timestamp: float) -> tuple[float, float, float]:
        """Velocity and acceleration in normalized units per second.

        TUIO wants motion in surface units, not camera pixels, so it is derived here from
        successive normalized positions rather than taken from the tracker.
        """
        x, y = touch.surf_xy
        previous = self._previous.get(touch.id)
        if previous is None:
            return 0.0, 0.0, 0.0

        px, py, pt = previous
        dt = timestamp - pt
        if dt <= 0:
            return 0.0, 0.0, 0.0

        vx, vy = (x - px) / dt, (y - py) / dt
        speed = (vx * vx + vy * vy) ** 0.5
        return vx, vy, speed

    def send(self, touches: list, timestamp: float) -> None:
        self._frame += 1

        bundle = osc_bundle_builder.OscBundleBuilder(
            osc_bundle_builder.IMMEDIATELY
        )

        alive = ["alive"] + [t.id for t in touches]
        bundle.add_content(self._message(*alive))

        current: dict[int, tuple[float, float, float]] = {}
        for touch in touches:
            x, y = touch.surf_xy
            vx, vy, accel = self._velocity(touch, timestamp)
            bundle.add_content(
                self._message("set", touch.id, float(x), float(y), vx, vy, accel)
            )
            current[touch.id] = (float(x), float(y), timestamp)

        bundle.add_content(self._message("fseq", self._frame))

        self._previous = current
        self._client.send(bundle.build())
