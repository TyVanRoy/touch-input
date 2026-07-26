"""The control command surface.

Deliberately transport-agnostic: every command is a plain function over a live `Pipeline`
returning a JSON-serializable dict. `control.py` carries them over a socket and
`mcp_server.py` exposes them to an agent, but neither is needed to test them.

Commands run on the frame-loop thread, between frames, so they see consistent pipeline
state and cannot race a detection pass. Keep them cheap: anything expensive here shows up
directly as a dropped frame.
"""

from __future__ import annotations

import logging
from dataclasses import fields, is_dataclass
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

# Changing these needs a restart: the camera profile, the filter chain, the bound ports,
# the window layout, and the rig all get read once during setup.
RESTART_REQUIRED_PREFIXES = ("camera.", "outputs.", "ui.mode", "rig")

REGISTRY: dict[str, Callable] = {}


def command(name: str) -> Callable:
    def register(fn: Callable) -> Callable:
        REGISTRY[name] = fn
        return fn

    return register


class CommandError(Exception):
    """A command failed for a reason the caller should see, not a bug."""


# -- config access -------------------------------------------------------------------


def config_to_dict(obj: Any) -> Any:
    """Nested dataclasses -> plain dicts, for sending over the wire."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: config_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [config_to_dict(v) for v in obj]
    return obj


def resolve_path(config: Any, dotted: str) -> tuple[Any, str]:
    """Walk a dotted path like 'touch.range_aware.k_noise' to (owner, attribute)."""
    parts = dotted.split(".")
    owner = config
    for part in parts[:-1]:
        if not hasattr(owner, part):
            raise CommandError(f"unknown config section '{part}' in '{dotted}'")
        owner = getattr(owner, part)
    if not hasattr(owner, parts[-1]):
        raise CommandError(f"unknown config key '{dotted}'")
    return owner, parts[-1]


def coerce(current: Any, value: Any) -> Any:
    """Coerce an incoming JSON value to the type the config field already holds.

    JSON has no int/float distinction and agents cheerfully send "8" for a number, so
    without this a threshold silently becomes a string and every later comparison is
    wrong in a way that is very hard to trace.
    """
    if current is None or isinstance(current, str):
        return value
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(value))
    if isinstance(current, float):
        return float(value)
    return value


# -- read-only commands --------------------------------------------------------------


@command("status")
def status(pipeline, params: dict) -> dict:
    """Everything the operator sees in the status panel, as data."""
    surface_summary, surface_ok = pipeline.surface_status()
    stats = pipeline.last_stats

    return {
        "rig": pipeline.config.rig,
        "source": pipeline.source_label,
        "running": True,
        "fps": round(stats.get("fps", 0.0), 1),
        "timings_ms": {
            "capture": round(stats.get("capture_ms", 0.0), 2),
            "detect": round(stats.get("detect_ms", 0.0), 2),
            "track": round(stats.get("track_ms", 0.0), 2),
            "render": round(stats.get("render_ms", 0.0), 2),
        },
        "contacts": len(pipeline.tracker.active_tracks),
        "raw_blobs": stats.get("candidates", 0),
        "rejected": stats.get("rejected", 0),
        "surface": {
            "calibrated": pipeline.surface is not None,
            "healthy": surface_ok,
            "summary": surface_summary,
            "model": getattr(pipeline.surface, "model", None) if pipeline.surface else None,
            "rms_mm": round(getattr(pipeline.surface, "rms_mm", 0.0), 2) if pipeline.surface else None,
            "coverage": round(getattr(pipeline.surface, "coverage", 0.0), 4) if pipeline.surface else None,
        },
        "mapping": {
            "available": pipeline.mapping is not None,
            "provisional": pipeline.mapping.provisional if pipeline.mapping else None,
            "summary": pipeline.mapping_status(),
        },
        "roi_corners": len(pipeline.roi_polygon) if pipeline.roi_polygon else 0,
        "threshold_mode": pipeline.config.touch.threshold_mode,
    }


@command("get_config")
def get_config(pipeline, params: dict) -> dict:
    return config_to_dict(pipeline.config)


@command("touches")
def touches(pipeline, params: dict) -> dict:
    """Every live contact, in both camera and surface coordinates."""
    from .mapping import map_touches

    contacts = map_touches(pipeline.tracker.current_touches(), pipeline.mapping)
    return {
        "count": len(contacts),
        "mapping_provisional": pipeline.mapping.provisional if pipeline.mapping else None,
        "touches": [
            {
                "id": t.id,
                "phase": t.phase,
                "cam_xy": [round(t.cam_xy[0], 2), round(t.cam_xy[1], 2)],
                "surf_xy": [round(t.surf_xy[0], 4), round(t.surf_xy[1], 4)],
                "pressure": round(t.pressure, 3),
            }
            for t in contacts
        ],
    }


@command("diagnostics")
def diagnostics(pipeline, params: dict) -> dict:
    """Where in the frame things are happening, and what the thresholds are there.

    Split into a 3x3 grid because the interesting questions are all spatial: the depth
    noise model predicts ghosts cluster at the far end of the wall, and 'are they uniform
    or clustered' is the single most diagnostic thing you can ask of a ghost problem.
    """
    if pipeline.surface is None:
        raise CommandError("no surface model; calibrate first")

    from .detection import depth_noise_mm, t_min_field

    surface = pipeline.surface
    d_surf = getattr(surface, "d_surf", None)
    height, width = surface.shape

    field = t_min_field(surface, pipeline.config.touch)
    noise = depth_noise_mm(surface, pipeline.config.touch)

    def grid(array) -> list[list[float | None]]:
        """Mean of an array over a 3x3 spatial grid, or None where undefined."""
        if array is None:
            return [[None] * 3 for _ in range(3)]
        if np.isscalar(array):
            return [[round(float(array), 2)] * 3 for _ in range(3)]
        rows = []
        for r in range(3):
            row = []
            for c in range(3):
                block = array[
                    r * height // 3 : (r + 1) * height // 3,
                    c * width // 3 : (c + 1) * width // 3,
                ]
                valid = block[block > 0] if block.size else block
                row.append(round(float(valid.mean()), 2) if valid.size else None)
            rows.append(row)
        return rows

    blobs = pipeline.last_blob_positions
    blob_grid = [[0] * 3 for _ in range(3)]
    for x, y in blobs:
        col = min(int(x / width * 3), 2)
        row = min(int(y / height * 3), 2)
        blob_grid[row][col] += 1

    return {
        "note": "grids are [top, middle, bottom] rows x [left, centre, right] columns",
        "range_mm": grid(d_surf),
        "t_min_mm": grid(field),
        "predicted_noise_mm": grid(noise),
        "recent_blob_counts": blob_grid,
        "recent_blob_total": len(blobs),
        "threshold_mode": pipeline.config.touch.threshold_mode,
        "hint": (
            "If blobs on an untouched surface cluster in one region, compare that region's "
            "t_min_mm against its predicted_noise_mm. Uniform blobs across all nine cells "
            "point at a stale surface model rather than a threshold."
        ),
    }


# -- mutating commands ---------------------------------------------------------------


@command("set_config")
def set_config(pipeline, params: dict) -> dict:
    """Assign one or more dotted config paths. Takes effect on the next frame."""
    updates = params.get("updates") or {}
    if not isinstance(updates, dict) or not updates:
        raise CommandError("set_config needs a non-empty 'updates' object")

    applied: dict[str, Any] = {}
    restart: list[str] = []

    for dotted, value in updates.items():
        owner, attr = resolve_path(pipeline.config, dotted)
        current = getattr(owner, attr)
        if is_dataclass(current):
            raise CommandError(f"'{dotted}' is a config section, not a value")

        setattr(owner, attr, coerce(current, value))
        applied[dotted] = getattr(owner, attr)
        if dotted.startswith(RESTART_REQUIRED_PREFIXES):
            restart.append(dotted)

    # Threshold fields feed cached per-pixel arrays keyed on their own values, so the
    # cache invalidates itself -- but the ROI-derived rim does not.
    pipeline.invalidate_caches()

    log.info("config updated over control channel: %s", applied)
    return {
        "applied": applied,
        "restart_required": restart,
        "note": (
            "Values apply from the next frame. Listed paths are read once at startup and "
            "need a restart to take effect. Nothing is written to config.yaml."
            if restart
            else "Values apply from the next frame. Nothing is written to config.yaml."
        ),
    }


@command("calibrate_plane")
def calibrate_plane(pipeline, params: dict) -> dict:
    """Rebuild the surface model. Requires a clear surface.

    Guarded, because this is the one command that can quietly ruin a rig: calibrating
    with a hand in frame biases the model, and the failure is subtle -- coverage drops a
    little, thresholds drift, ghosts appear later and get blamed on tuning.
    """
    force = bool(params.get("force"))
    blobs = len(pipeline.last_blob_positions)

    if blobs and not force:
        raise CommandError(
            f"{blobs} blob(s) currently detected -- the surface does not look clear. "
            f"Clear it and retry, or pass force=true if you are certain."
        )

    before = {
        "rms_mm": getattr(pipeline.surface, "rms_mm", None) if pipeline.surface else None,
        "coverage": getattr(pipeline.surface, "coverage", None) if pipeline.surface else None,
    }
    pipeline.request_calibration()

    return {
        "started": True,
        "frames": pipeline.config.surface.calib_frames,
        "forced": force,
        "before": before,
        "note": (
            "Calibration collects frames over roughly a second. Call status afterwards "
            "and compare rms_mm and coverage against 'before' to confirm it improved."
        ),
    }


@command("set_roi")
def set_roi(pipeline, params: dict) -> dict:
    """Set the region of interest from a polygon of camera-pixel corners."""
    polygon = params.get("polygon")
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise CommandError("set_roi needs a 'polygon' of at least 3 [x, y] points")

    corners: list[list[int]] = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise CommandError(f"polygon points must be [x, y] pairs, got {point!r}")
        corners.append([int(point[0]), int(point[1])])

    shape = pipeline.surface.shape if pipeline.surface is not None else (
        pipeline.camera.intrinsics.height,
        pipeline.camera.intrinsics.width,
    )
    pipeline.set_roi(corners, shape)

    return {
        "corners": corners,
        "mapping_rebuilt": pipeline.mapping is not None,
        "note": (
            "Four corners also produce the provisional surface mapping; more than four "
            "masks a region but leaves the surface view without a mapping."
        ),
    }


@command("start_procedure")
def start_procedure(pipeline, params: dict) -> dict:
    """Begin a guided calibration procedure.

    Asynchronous by necessity: the steps wait on a human touching the surface. Start it,
    then poll `procedure_status` and relay each prompt to whoever is at the wall.
    """
    from . import procedures

    name = params.get("name") or "full_calibration"
    if name not in procedures.BUILDERS:
        raise CommandError(
            f"unknown procedure {name!r}; known: {', '.join(sorted(procedures.BUILDERS))}"
        )
    if name == "capture_corners" and pipeline.surface is None:
        raise CommandError(
            "capture_corners needs an existing plane fit; run full_calibration instead, "
            "or calibrate_plane first"
        )

    procedure = pipeline.start_procedure(name)
    return {
        "started": True,
        **procedure.snapshot(),
        "note": (
            "This procedure waits on someone touching the surface. Poll procedure_status "
            "and relay 'prompt' to the operator each time it changes."
        ),
    }


@command("procedure_status")
def procedure_status(pipeline, params: dict) -> dict:
    """Where a running procedure has got to, and what it wants next."""
    if pipeline.procedure is None:
        return {
            "running": False,
            "note": "no procedure has been started in this session",
        }
    snapshot = pipeline.procedure.snapshot()
    return {"running": snapshot["state"] == "running", **snapshot}


@command("cancel_procedure")
def cancel_procedure(pipeline, params: dict) -> dict:
    was_running = pipeline.procedure is not None and not pipeline.procedure.finished
    pipeline.cancel_procedure()
    return {"cancelled": was_running}


@command("save_bundle")
def save_bundle(pipeline, params: dict) -> dict:
    path = pipeline.request_bundle()
    return {"queued": True, "note": f"frame bundle will be written under {path}"}


@command("shutdown")
def shutdown(pipeline, params: dict) -> dict:
    pipeline.request_shutdown()
    return {"stopping": True}


def dispatch(pipeline, name: str, params: dict | None = None) -> dict:
    """Run one command by name. Raises CommandError for anything the caller did wrong."""
    handler = REGISTRY.get(name)
    if handler is None:
        raise CommandError(
            f"unknown command '{name}'. Known: {', '.join(sorted(REGISTRY))}"
        )
    return handler(pipeline, params or {})
