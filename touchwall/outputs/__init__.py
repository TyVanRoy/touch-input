"""Broadcast: where touches leave the server.

Both outputs are always-on and stateless, so clients can connect and disconnect at any
time without the server knowing or caring. That is the whole point of being a server
rather than an app -- the paint demo, a TouchDesigner patch and a future canvas engine
are all just listeners, and none of them is privileged.
"""

from .tuio import TuioOutput
from .ws import WebSocketOutput

__all__ = ["TuioOutput", "WebSocketOutput", "Broadcaster"]


class Broadcaster:
    """Fans one frame of touches out to every enabled output.

    An output that fails must never take the frame loop down with it -- a disconnected
    TouchDesigner or a wedged browser tab is not a reason to stop tracking touches.
    """

    def __init__(self, outputs: list) -> None:
        self.outputs = outputs

    def send(self, touches: list, timestamp: float) -> None:
        for output in self.outputs:
            try:
                output.send(touches, timestamp)
            except Exception:  # noqa: BLE001 - an output is never worth a crash
                import logging

                logging.getLogger(__name__).exception(
                    "%s failed to send; continuing", type(output).__name__
                )

    def close(self) -> None:
        for output in self.outputs:
            try:
                output.close()
            except Exception:  # noqa: BLE001
                pass
