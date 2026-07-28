"""MCP server: drive the touch rig from an agent.

    .venv\\Scripts\\python.exe -m touchwall.mcp_server

Two classes of tool, and the split matters:

  live      Require `python -m touchwall` to be running. Sent over the localhost control
            channel (`control.py`) and executed by the frame loop between frames.
  offline   Run in this process against recordings on disk. Work with no camera, no
            projector, and no pipeline — which is most of the value, because the
            threshold sweep is the tedious part of tuning and it needs none of them.

Every tool returns a dict that includes enough context to interpret it. An agent reading
`{"ghost_blobs": 254}` cannot tell good from catastrophic; one reading it alongside the
threshold mode, the region the ghosts fell in, and a note about what that implies can.

Design note: this is intentionally a thin layer. The command surface lives in
`commands.py` and the analysis in `analysis.py`, both usable without MCP. If this file
grows logic of its own, that logic is in the wrong place.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from mcp.server.fastmcp import FastMCP

log = logging.getLogger(__name__)

CONTROL_URL = os.environ.get("TOUCHWALL_CONTROL_URL", "ws://127.0.0.1:8766")
CONTROL_TOKEN = os.environ.get("TOUCHWALL_CONTROL_TOKEN") or None
CONTROL_TIMEOUT_S = 10.0

mcp = FastMCP(
    "touchwall",
    instructions=(
        "Controls a depth-camera multi-touch rig. Tools marked (live) need the pipeline "
        "running via `python -m touchwall`; if they report not_running, say so rather than "
        "retrying. Tools marked (offline) work against recordings with no hardware.\n\n"
        "For diagnosing ghost touches, prefer `diagnostics` over `status`: the useful "
        "question is *where* in the frame they occur, not how many there are. For tuning, "
        "prefer `sweep_thresholds` over repeated `set_config` calls — it evaluates a whole "
        "grid against identical frames, which repeated live edits cannot do.\n\n"
        "Nothing in this repo has been validated against real hardware yet. Treat measured "
        "numbers from synthetic recordings as indicative, not proven."
    ),
)


# -- control channel client ----------------------------------------------------------


async def _call(command: str, params: dict | None = None) -> dict:
    """Send one command to the running pipeline and await its reply."""
    import websockets

    payload: dict[str, Any] = {"id": 1, "command": command, "params": params or {}}
    if CONTROL_TOKEN:
        payload["token"] = CONTROL_TOKEN

    try:
        async with websockets.connect(CONTROL_URL, open_timeout=3.0) as connection:
            await connection.send(json.dumps(payload))
            raw = await asyncio.wait_for(connection.recv(), timeout=CONTROL_TIMEOUT_S)
    except (OSError, asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
        # Distinguish "not running" from "broken", because the fix differs completely.
        return {
            "error": "not_running",
            "detail": f"{type(exc).__name__}: {exc}",
            "hint": (
                f"No control channel at {CONTROL_URL}. Start the pipeline with "
                f"`python -m touchwall` (add --mock recordings/<name> for no hardware). "
                f"Offline tools work regardless."
            ),
        }

    reply = json.loads(raw)
    if not reply.get("ok"):
        error = reply.get("error") or {}
        return {
            "error": error.get("type", "error"),
            "detail": error.get("message", "unknown failure"),
        }
    return reply.get("result") or {}


# -- live tools ----------------------------------------------------------------------


@mcp.tool()
async def status() -> dict:
    """(live) Health and throughput of the running rig.

    Frame timings, contact count, plane-fit RMS and coverage, and whether the surface
    mapping is a real homography or the provisional ROI-quad stand-in. Start here.
    """
    return await _call("status")


@mcp.tool()
async def touches() -> dict:
    """(live) Every contact on the surface right now, with IDs and pressure.

    Positions come in both camera pixels and normalized surface coordinates. Surface
    coordinates are only meaningful if `status` reports a mapping.
    """
    return await _call("touches")


@mcp.tool()
async def diagnostics() -> dict:
    """(live) Spatial breakdown of thresholds, predicted noise, and recent blobs.

    The right tool for a ghost-touch complaint. Reports a 3x3 grid over the frame, because
    the depth-noise model predicts ghosts cluster where the surface is furthest away — so
    whether they are clustered or uniform tells you whether the threshold or the plane fit
    is at fault.
    """
    return await _call("diagnostics")


@mcp.tool()
async def get_live_config() -> dict:
    """(live) The full config of the running pipeline, including any live edits."""
    return await _call("get_config")


@mcp.tool()
async def set_live_config(updates: dict) -> dict:
    """(live) Change config values on the running pipeline, effective next frame.

    Keys are dotted paths, e.g. {"touch.t_max_mm": 40, "touch.range_aware.k_noise": 3.0}.
    Nothing is written to config.yaml — this is for trying a value, not for persisting one.
    Some paths (camera, outputs, ui.mode, rig) are read once at startup and are reported
    back as requiring a restart.
    """
    return await _call("set_config", {"updates": updates})


@mcp.tool()
async def calibrate_plane(force: bool = False) -> dict:
    """(live) Rebuild the surface model. The surface must be clear of hands and objects.

    Refuses if contacts are currently detected, because calibrating with a hand in frame
    biases the model and the resulting failure is subtle — coverage drops slightly,
    thresholds drift, and ghosts appear later looking like a tuning problem. Pass
    force=true only if you are certain the surface is clear and the detections are noise.

    Afterwards, call `status` and compare rms_mm and coverage against the 'before' values.
    """
    return await _call("calibrate_plane", {"force": force})


@mcp.tool()
async def start_calibration(procedure: str = "full_calibration") -> dict:
    """(live) Start a guided calibration procedure and return its first prompt.

    Two procedures:

      full_calibration  Plane fit, then an idle-surface check, then four touched corners.
                        Use this on a fresh setup or after moving the camera.
      capture_corners   Just the four corners. Needs an existing plane fit. Use this when
                        only the active area changed.

    **This is asynchronous and waits on a human.** The corner steps block until someone
    touches the surface, so do not expect it to complete within this call. Start it, then
    poll `calibration_status` and relay each `prompt` verbatim to the person at the wall —
    they are holding a finger on a surface and cannot read the laptop.

    Touching the corners is deliberately better than clicking them in the depth image: it
    defines the reference points where the detector actually measures, so the detector's
    own bias folds into the mapping instead of fighting it.
    """
    return await _call("start_procedure", {"name": procedure})


@mcp.tool()
async def calibration_status() -> dict:
    """(live) Progress of a running calibration: current step, prompt, and results.

    Poll this after `start_calibration`. `prompt` is what the operator needs to hear next.
    `state` is running, done, failed, or cancelled — on failure, `message` explains what to
    change, and `results` holds whatever steps did complete (plane RMS, idle-check counts).
    """
    return await _call("procedure_status")


@mcp.tool()
async def cancel_calibration() -> dict:
    """(live) Abandon a running calibration. Anything already applied stays applied."""
    return await _call("cancel_procedure")


@mcp.tool()
async def set_roi(polygon: list[list[int]]) -> dict:
    """(live) Set the region of interest from camera-pixel corners.

    Everything outside is ignored — this is what masks off floor, ceiling and bystanders.
    Exactly four corners also produce the provisional surface mapping.
    """
    return await _call("set_roi", {"polygon": polygon})


@mcp.tool()
async def save_debug_bundle() -> dict:
    """(live) Write the current frame plus the surface model to debug_dumps/."""
    return await _call("save_bundle")


@mcp.tool()
async def stop_pipeline() -> dict:
    """(live) Shut the pipeline down cleanly."""
    return await _call("shutdown")


# -- offline tools -------------------------------------------------------------------


@mcp.tool()
def list_recordings() -> dict:
    """(offline) Recordings available on disk, with frame counts and notes.

    Recordings whose `synthetic` flag is true were generated, not captured — useful for
    exercising the pipeline, but they cannot validate anything about real hardware.
    """
    from .analysis import list_recordings as _list

    found = _list()
    return {
        "count": len(found),
        "recordings": found,
        "hint": (
            "None yet? Generate one with tools/make_synthetic_recording.py, or capture one "
            "with tools/record_frames.py at the wall."
            if not found
            else None
        ),
    }


@mcp.tool()
def replay_recording(name: str, expected_contacts: int | None = None) -> dict:
    """(offline) Run one recording through detection and tracking at current settings.

    Reports both failure modes: ghost blobs on the idle portion of the clip and contact
    retention on the pressing portion. Pass `expected_contacts` (e.g. 5 for a five-finger
    clip) to also get dropout counts.
    """
    from .analysis import replay

    try:
        return replay(name, expected=expected_contacts)
    except FileNotFoundError as exc:
        return {"error": "not_found", "detail": str(exc)}


@mcp.tool()
def sweep_thresholds(
    name: str,
    grid: dict[str, list],
    expected_contacts: int | None = None,
    max_combinations: int = 60,
) -> dict:
    """(offline) Evaluate a grid of threshold values against one recording.

    This is the tool to reach for when tuning. `grid` maps dotted paths under `touch` to
    candidate values, e.g.:

        {"range_aware.k_noise": [2.0, 2.5, 3.0], "t_max_mm": [30, 35, 40]}

    Every combination runs against identical frames, so rows are directly comparable —
    which repeatedly editing config.yaml and re-running cannot achieve. Results are ranked
    by confirmed ghost contacts first, then raw ghost blobs, then contact retention.

    A sweep optimises against one clip. Confirm the winner on a recording with the
    opposite failure mode before adopting it: a setting with zero ghosts on an empty wall
    may also reject real light contacts.
    """
    from .analysis import sweep

    try:
        return sweep(name, grid, expected=expected_contacts, max_combinations=max_combinations)
    except FileNotFoundError as exc:
        return {"error": "not_found", "detail": str(exc)}
    except (AttributeError, TypeError, ValueError) as exc:
        return {
            "error": "bad_grid",
            "detail": str(exc),
            "hint": (
                "Grid keys are dotted paths relative to `touch`, e.g. 't_min_mm', "
                "'t_max_mm', 'area_min_px', 'confirm_frames', 'range_aware.k_noise'."
            ),
        }


@mcp.tool()
def get_file_config() -> dict:
    """(offline) config.yaml as it is on disk, whether or not the pipeline is running."""
    from .commands import config_to_dict
    from .config import DEFAULT_CONFIG_PATH, Config

    return {
        "path": str(DEFAULT_CONFIG_PATH),
        "exists": DEFAULT_CONFIG_PATH.exists(),
        "config": config_to_dict(Config.load()),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    mcp.run()


if __name__ == "__main__":
    main()
