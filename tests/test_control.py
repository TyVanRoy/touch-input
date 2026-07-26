"""Control channel and command surface.

The commands are transport-agnostic by design, so most of this runs against a stub
pipeline with no socket, no camera and no frame loop. The socket-level tests cover the
things a stub cannot: the loopback-only bind, token auth, and queue shedding.
"""

from __future__ import annotations

import asyncio
import json
import socket
from dataclasses import dataclass, field

import numpy as np
import pytest

from touchwall.commands import (
    CommandError,
    coerce,
    config_to_dict,
    dispatch,
    resolve_path,
)
from touchwall.config import Config
from touchwall.control import MAX_QUEUED_COMMANDS, Command, ControlServer


# -- stub pipeline -------------------------------------------------------------------


class _StubTracker:
    def __init__(self):
        self.active_tracks: list = []
        self._next_id = 1

    def current_touches(self):
        return []


class _StubIntrinsics:
    width, height = 848, 480


class _StubCamera:
    intrinsics = _StubIntrinsics()


@dataclass
class StubPipeline:
    """Just enough Pipeline surface for the command handlers."""

    config: Config = field(default_factory=Config)
    camera: _StubCamera = field(default_factory=_StubCamera)
    surface: object | None = None
    mapping: object | None = None
    roi_polygon: list | None = None
    source_label: str = "stub"
    last_stats: dict = field(default_factory=dict)
    last_blob_positions: list = field(default_factory=list)
    tracker: _StubTracker = field(default_factory=_StubTracker)

    calibration_requested: bool = False
    bundle_requested: bool = False
    shutdown_requested: bool = False
    caches_invalidated: bool = False
    roi_set_to: list | None = None

    def surface_status(self):
        return ("no surface model", False) if self.surface is None else ("ok", True)

    def mapping_status(self):
        return "no mapping" if self.mapping is None else "mapping: provisional"

    def request_calibration(self):
        self.calibration_requested = True

    def request_bundle(self):
        self.bundle_requested = True
        return "debug_dumps"

    def request_shutdown(self):
        self.shutdown_requested = True

    def invalidate_caches(self):
        self.caches_invalidated = True

    def set_roi(self, polygon, shape):
        self.roi_set_to = polygon
        self.roi_polygon = polygon


@pytest.fixture
def pipeline():
    return StubPipeline()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# -- config plumbing -----------------------------------------------------------------


def test_config_serializes_to_nested_dicts():
    data = config_to_dict(Config())

    assert data["touch"]["t_min_mm"] == 8.0
    assert data["touch"]["range_aware"]["k_noise"] == 2.5
    assert data["rig"] == "front_rigid"


def test_resolve_path_walks_nested_sections():
    config = Config()
    owner, attr = resolve_path(config, "touch.range_aware.k_noise")

    assert owner is config.touch.range_aware
    assert attr == "k_noise"


@pytest.mark.parametrize("dotted", ["nope", "touch.nope", "touch.range_aware.nope"])
def test_resolve_path_rejects_unknown_keys(dotted):
    with pytest.raises(CommandError):
        resolve_path(Config(), dotted)


@pytest.mark.parametrize(
    "current, incoming, expected",
    [
        (8.0, "12", 12.0),      # JSON strings for numbers are common from agents
        (40, 55.7, 55),
        (True, "false", False),
        (True, "yes", True),
        (False, 1, True),
        ("scalar", "range_aware", "range_aware"),
    ],
)
def test_values_are_coerced_to_the_existing_field_type(current, incoming, expected):
    """Without this a threshold silently becomes a string and every later comparison
    is wrong in a way that is very hard to trace back to here."""
    assert coerce(current, incoming) == expected


# -- read commands -------------------------------------------------------------------


def test_status_works_before_calibration(pipeline):
    result = dispatch(pipeline, "status")

    assert result["surface"]["calibrated"] is False
    assert result["surface"]["healthy"] is False
    assert result["contacts"] == 0
    assert result["threshold_mode"] == "range_aware"


def test_status_reports_live_timings(pipeline):
    pipeline.last_stats = {"fps": 29.97, "detect_ms": 4.912, "candidates": 3, "rejected": 7}

    result = dispatch(pipeline, "status")

    assert result["fps"] == 30.0
    assert result["timings_ms"]["detect"] == 4.91
    assert result["raw_blobs"] == 3
    assert result["rejected"] == 7


def test_get_config_round_trips(pipeline):
    assert dispatch(pipeline, "get_config")["touch"]["t_max_mm"] == 35.0


def test_touches_is_empty_without_contacts(pipeline):
    assert dispatch(pipeline, "touches") == {
        "count": 0,
        "mapping_provisional": None,
        "touches": [],
    }


def test_diagnostics_requires_a_surface(pipeline):
    with pytest.raises(CommandError, match="calibrate"):
        dispatch(pipeline, "diagnostics")


def test_diagnostics_reports_a_spatial_grid(pipeline, clean_wall, intrinsics, rng):
    """The point of diagnostics: *where* things happen, not just how many."""
    from touchwall.calibration.plane import build_surface_model
    from touchwall.config import SurfaceConfig

    pipeline.surface = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), rng=rng)
    pipeline.last_blob_positions = [(10, 10), (800, 460), (800, 470)]

    result = dispatch(pipeline, "diagnostics")

    assert len(result["range_mm"]) == 3 and len(result["range_mm"][0]) == 3
    assert result["recent_blob_total"] == 3
    assert result["recent_blob_counts"][0][0] == 1   # top-left
    assert result["recent_blob_counts"][2][2] == 2   # bottom-right
    # The wall recedes to the right in this fixture, so the threshold must follow it.
    assert result["t_min_mm"][1][2] > result["t_min_mm"][1][0]


# -- mutating commands ---------------------------------------------------------------


def test_set_config_applies_and_invalidates(pipeline):
    result = dispatch(pipeline, "set_config", {"updates": {"touch.t_max_mm": 42}})

    assert pipeline.config.touch.t_max_mm == 42.0
    assert result["applied"] == {"touch.t_max_mm": 42.0}
    assert result["restart_required"] == []
    assert pipeline.caches_invalidated


def test_set_config_flags_restart_only_paths(pipeline):
    """Camera, output ports, UI mode and rig are read once at startup."""
    result = dispatch(
        pipeline, "set_config", {"updates": {"camera.fps": 60, "touch.t_min_mm": 9}}
    )

    assert result["restart_required"] == ["camera.fps"]
    assert "restart" in result["note"]


def test_set_config_rejects_a_section(pipeline):
    with pytest.raises(CommandError, match="section"):
        dispatch(pipeline, "set_config", {"updates": {"touch.range_aware": {}}})


def test_set_config_needs_updates(pipeline):
    with pytest.raises(CommandError):
        dispatch(pipeline, "set_config", {})


def test_calibrate_refuses_when_the_surface_is_not_clear(pipeline):
    """The one command that can quietly ruin a rig.

    Calibrating with a hand in frame biases the model, and the failure is subtle --
    coverage dips, thresholds drift, ghosts appear later and look like a tuning problem.
    """
    pipeline.last_blob_positions = [(400, 240)]

    with pytest.raises(CommandError, match="does not look clear"):
        dispatch(pipeline, "calibrate_plane")

    assert not pipeline.calibration_requested


def test_calibrate_can_be_forced(pipeline):
    pipeline.last_blob_positions = [(400, 240)]

    result = dispatch(pipeline, "calibrate_plane", {"force": True})

    assert result["forced"] is True
    assert pipeline.calibration_requested


def test_calibrate_proceeds_on_a_clear_surface(pipeline):
    result = dispatch(pipeline, "calibrate_plane")

    assert result["started"] is True
    assert pipeline.calibration_requested


def test_calibrate_reports_before_values_for_comparison(pipeline, surface):
    pipeline.surface = surface

    result = dispatch(pipeline, "calibrate_plane")

    assert result["before"]["rms_mm"] == pytest.approx(surface.rms_mm)


def test_set_roi_accepts_a_polygon(pipeline):
    result = dispatch(pipeline, "set_roi", {"polygon": [[1, 2], [3, 4], [5, 6], [7, 8]]})

    assert pipeline.roi_set_to == [[1, 2], [3, 4], [5, 6], [7, 8]]
    assert result["corners"][0] == [1, 2]


@pytest.mark.parametrize("polygon", [None, [], [[1, 2]], [[1, 2], [3, 4]], "nope"])
def test_set_roi_rejects_degenerate_polygons(pipeline, polygon):
    with pytest.raises(CommandError):
        dispatch(pipeline, "set_roi", {"polygon": polygon})


def test_set_roi_rejects_malformed_points(pipeline):
    with pytest.raises(CommandError, match="pairs"):
        dispatch(pipeline, "set_roi", {"polygon": [[1, 2], [3, 4], [5]]})


def test_shutdown_and_bundle_set_flags(pipeline):
    dispatch(pipeline, "save_bundle")
    dispatch(pipeline, "shutdown")

    assert pipeline.bundle_requested
    assert pipeline.shutdown_requested


def test_unknown_command_lists_the_known_ones(pipeline):
    with pytest.raises(CommandError, match="status"):
        dispatch(pipeline, "no_such_command")


# -- transport -----------------------------------------------------------------------


def test_control_refuses_a_routable_bind():
    """A control port reachable from the network is somebody stopping the show."""
    with pytest.raises(ValueError, match="loopback"):
        ControlServer(port=free_port(), host="0.0.0.0")


@pytest.fixture
def server():
    control = ControlServer(port=free_port())
    yield control
    control.close()


def send_raw(port: int, payload: dict) -> dict:
    import websockets

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", open_timeout=3) as c:
            await c.send(json.dumps(payload))
            return json.loads(await asyncio.wait_for(c.recv(), timeout=3))

    return asyncio.run(go())


def test_commands_are_queued_not_executed(server):
    """The frame loop drains them, so they never race a detection pass."""
    import websockets

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{server.port}", open_timeout=3) as c:
            await c.send(json.dumps({"id": 7, "command": "status"}))
            await asyncio.sleep(0.3)

    asyncio.run(go())
    queued = server.drain()

    assert [c.name for c in queued] == ["status"]
    assert queued[0].request_id == 7
    assert server.drain() == []  # draining consumes


def test_malformed_json_is_rejected_without_queueing(server):
    import websockets

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{server.port}", open_timeout=3) as c:
            await c.send("not json at all")
            return json.loads(await asyncio.wait_for(c.recv(), timeout=3))

    reply = asyncio.run(go())

    assert reply["ok"] is False
    assert reply["error"]["type"] == "parse"
    assert server.drain() == []


@pytest.mark.parametrize(
    "payload", [{"id": 1}, {"id": 1, "command": ""}, {"id": 1, "command": "status", "params": 5}]
)
def test_requests_missing_required_fields_are_rejected(server, payload):
    reply = send_raw(server.port, payload)

    assert reply["ok"] is False
    assert server.drain() == []


def send_no_reply(port: int, payload: dict) -> None:
    """Send a request without awaiting a reply.

    A *valid* command is queued for the frame loop and answered only once that loop drains
    it — with no loop running there is nothing to wait for, so awaiting recv() here would
    just time out.
    """
    import websockets

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", open_timeout=3) as c:
            await c.send(json.dumps(payload))
            await asyncio.sleep(0.3)

    asyncio.run(go())


def test_token_is_enforced_when_configured():
    control = ControlServer(port=free_port(), token="hunter2")
    try:
        # A wrong token is rejected inline, so this one does get an immediate reply.
        rejected = send_raw(control.port, {"id": 1, "command": "status"})
        assert rejected["error"]["type"] == "auth"
        assert control.drain() == []

        send_no_reply(control.port, {"id": 2, "command": "status", "token": "hunter2"})
        assert [c.name for c in control.drain()] == ["status"]
    finally:
        control.close()


def test_queue_sheds_rather_than_growing_without_bound(server):
    """A client that floods commands and never reads replies must not starve the loop."""
    import websockets

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{server.port}", open_timeout=3) as c:
            for i in range(MAX_QUEUED_COMMANDS + 20):
                await c.send(json.dumps({"id": i, "command": "status"}))
            await asyncio.sleep(0.5)

    asyncio.run(go())

    assert len(server.drain()) <= MAX_QUEUED_COMMANDS


def test_command_without_a_connection_does_not_raise():
    """Commands constructed in tests have no socket; responding must be a no-op."""
    Command(name="status").respond({"fine": True})
    Command(name="status").fail("also fine")
