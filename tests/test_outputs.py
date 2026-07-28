"""Output tests: the JSON payload shape, the TUIO bundle, and failure isolation."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import pytest

from touchwall.outputs import Broadcaster, TuioOutput, WebSocketOutput
from touchwall.types import Touch


def touch(id: int = 1, phase: str = "move", x: float = 0.25, y: float = 0.5, pressure: float = 0.6):
    return Touch(id=id, phase=phase, cam_xy=(400.0, 240.0), surf_xy=(x, y), pressure=pressure)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# -- websocket payload ---------------------------------------------------------------


def test_payload_matches_the_documented_schema():
    """The shape in the spec is what web clients are written against."""
    payload = json.loads(WebSocketOutput.encode([touch(12, "move", 0.4312, 0.7719, 0.6)], 1234567.89))

    assert payload == {
        "t": 1234567.89,
        "touches": [{"id": 12, "phase": "move", "x": 0.4312, "y": 0.7719, "pressure": 0.6}],
    }


def test_payload_with_no_touches_is_still_sent():
    """Clients need the empty frame: it is how they learn a contact ended."""
    payload = json.loads(WebSocketOutput.encode([], 10.0))
    assert payload["touches"] == []


def test_payload_rounds_coordinates():
    """Full float64 precision is meaningless here and inflates every frame."""
    payload = json.loads(WebSocketOutput.encode([touch(1, "move", 0.123456789, 0.987654321)], 1.0))
    assert payload["touches"][0]["x"] == 0.1235


def test_payload_carries_every_phase():
    touches = [touch(1, "down"), touch(2, "move"), touch(3, "up")]
    payload = json.loads(WebSocketOutput.encode(touches, 1.0))

    assert [t["phase"] for t in payload["touches"]] == ["down", "move", "up"]


# -- websocket transport -------------------------------------------------------------


@pytest.fixture
def ws_output():
    output = WebSocketOutput(port=free_port(), host="127.0.0.1")
    yield output
    output.close()


def test_frames_reach_a_connected_client(ws_output):
    import websockets

    received: list = []

    async def client():
        async with websockets.connect(f"ws://127.0.0.1:{ws_output.port}") as connection:
            for _ in range(3):
                received.append(json.loads(await asyncio.wait_for(connection.recv(), timeout=5)))

    def pump():
        time.sleep(0.3)
        for i in range(60):
            ws_output.send([touch(7, "move", 0.2 + i * 0.01)], 100.0 + i)
            time.sleep(0.02)

    threading.Thread(target=pump, daemon=True).start()
    asyncio.run(client())

    assert len(received) == 3
    assert received[0]["touches"][0]["id"] == 7


def test_sending_with_no_clients_is_harmless(ws_output):
    """The common case at an event: the server runs long before anything connects."""
    for i in range(50):
        ws_output.send([touch()], float(i))
    assert ws_output.client_count == 0


def test_close_releases_the_port(ws_output):
    port = ws_output.port
    ws_output.close()

    # Rebinding proves the listening socket really went away rather than lingering.
    again = WebSocketOutput(port=port, host="127.0.0.1")
    try:
        assert again._loop is not None
    finally:
        again.close()


# -- TUIO ----------------------------------------------------------------------------


@pytest.fixture
def tuio_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(2.0)
    yield sock
    sock.close()


def read_bundle(sock):
    from pythonosc.osc_bundle import OscBundle

    data, _ = sock.recvfrom(65535)
    bundle = OscBundle(data)
    return [(bundle.content(i).address, list(bundle.content(i).params))
            for i in range(bundle.num_contents)]


def test_bundle_has_alive_set_and_fseq(tuio_socket):
    port = tuio_socket.getsockname()[1]
    output = TuioOutput(port=port)

    output.send([touch(3, "move", 0.25, 0.5)], 1000.0)
    messages = read_bundle(tuio_socket)

    assert messages[0] == ("/tuio/2Dcur", ["alive", 3])
    assert messages[1][1][:4] == ["set", 3, pytest.approx(0.25), pytest.approx(0.5)]
    assert messages[-1] == ("/tuio/2Dcur", ["fseq", 1])


def test_alive_lists_every_contact(tuio_socket):
    """A session id missing from alive is how a client learns the contact ended, so the
    full set has to be enumerated every frame."""
    port = tuio_socket.getsockname()[1]
    output = TuioOutput(port=port)

    output.send([touch(1), touch(2), touch(5)], 1000.0)
    messages = read_bundle(tuio_socket)

    assert messages[0][1] == ["alive", 1, 2, 5]
    assert sum(1 for address, params in messages if params[0] == "set") == 3


def test_fseq_increments(tuio_socket):
    port = tuio_socket.getsockname()[1]
    output = TuioOutput(port=port)

    for _ in range(3):
        output.send([touch()], 1000.0)

    sequences = [read_bundle(tuio_socket)[-1][1][1] for _ in range(3)]
    assert sequences == [1, 2, 3]


def test_velocity_is_in_surface_units_per_second(tuio_socket):
    """TUIO wants motion in normalized units, not camera pixels."""
    port = tuio_socket.getsockname()[1]
    output = TuioOutput(port=port)

    output.send([touch(1, "move", 0.25, 0.5)], 1000.0)
    read_bundle(tuio_socket)
    output.send([touch(1, "move", 0.35, 0.5)], 1000.0 + 1 / 30)

    _, params = read_bundle(tuio_socket)[1]
    assert params[4] == pytest.approx(3.0, abs=0.01)  # 0.10 units in 1/30s
    assert params[5] == pytest.approx(0.0, abs=0.01)


def test_a_new_contact_starts_at_zero_velocity(tuio_socket):
    port = tuio_socket.getsockname()[1]
    output = TuioOutput(port=port)

    output.send([touch(9, "down", 0.5, 0.5)], 1000.0)
    _, params = read_bundle(tuio_socket)[1]

    assert params[4] == 0.0 and params[5] == 0.0


def test_close_sends_an_empty_alive(tuio_socket):
    """Otherwise contacts stay stuck down in every client after the server exits."""
    port = tuio_socket.getsockname()[1]
    output = TuioOutput(port=port)

    output.send([touch(1)], 1000.0)
    read_bundle(tuio_socket)
    output.close()

    assert read_bundle(tuio_socket)[0][1] == ["alive"]


# -- broadcaster ---------------------------------------------------------------------


class _Exploding:
    def send(self, touches, timestamp):
        raise RuntimeError("boom")

    def close(self):
        raise RuntimeError("boom")


class _Recording:
    def __init__(self):
        self.frames = []

    def send(self, touches, timestamp):
        self.frames.append((list(touches), timestamp))

    def close(self):
        pass


def test_a_failing_output_does_not_stop_the_others():
    """A wedged client is not a reason to stop tracking touches."""
    good = _Recording()
    broadcaster = Broadcaster([_Exploding(), good, _Exploding()])

    broadcaster.send([touch()], 1.0)
    broadcaster.send([touch()], 2.0)

    assert len(good.frames) == 2


def test_broadcaster_close_survives_a_failing_output():
    broadcaster = Broadcaster([_Exploding(), _Recording()])
    broadcaster.close()  # must not raise


def test_broadcaster_with_no_outputs_is_a_no_op():
    Broadcaster([]).send([touch()], 1.0)
