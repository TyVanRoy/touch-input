# touchwall — agent orientation

A standalone **touch server**: a RealSense depth camera aimed obliquely at any flat
surface turns that surface into a multi-touch input device. Output is broadcast over
standard protocols; demo apps are just clients. Classical CV only — no ML, no GPU.

`docs/touch-input-pipeline-spec.md` is the source of truth for *what* to build, and
`docs/touch-input-pipeline-addendum-v1.1.md` extends it — nothing in the addendum
invalidates v1.0. The addendum adds an analytic error budget to test against, a
characterization tool (M4.5), a second-camera plan (M7), and a rear-projection membrane
rig (M8–M9). Its predictions are **predictions**; the point of `tools/measure.py` is to
falsify them, and measured-vs-predicted deviations should be written up, not tuned away.

This file covers *how to work in the repo*. Deeper domain knowledge lives in
`.claude/skills/touchwall/references/`.

`docs/operating-guide.md` is the human-facing manual — running the rig, reading every
colour and marker in the UI, the calibration walkthrough, and a troubleshooting table.
**Keep it current when the UI or the CLI changes**; it is the document that gets read at
the wall, when nobody is going to open the source.

## Environment (Windows)

There is no system Python on PATH — `python`/`python3` hit the Microsoft Store alias stub
and fail. **Always use the venv interpreter explicitly:**

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m touchwall
```

Python 3.12.10 · numpy 2.5.1 · **OpenCV 5.0.0** · pyrealsense2 2.58.3 · pytest 9.1.1.
Note OpenCV is a 5.x major, not the more common 4.x — check the docs for the right major
if an API behaves unexpectedly.

## Commands

```powershell
.venv\Scripts\python.exe tools\first_light.py              # hardware gate: run this first
.venv\Scripts\python.exe -m touchwall                      # live pipeline
.venv\Scripts\python.exe -m touchwall --mock recordings\empty-wall
.venv\Scripts\python.exe -m touchwall --ui combined        # controller + surface side by side
.venv\Scripts\python.exe tools\record_frames.py five-fingers --seconds 15
.venv\Scripts\python.exe tools\replay.py five-fingers --headless   # no window, prints counts
.venv\Scripts\python.exe tools\make_synthetic_recording.py --overwrite
.venv\Scripts\python.exe -m touchwall.mcp_server            # MCP server (rig in another terminal)
.venv\Scripts\python.exe -m pytest -q
```

## The development loop

**Record once at the wall, then iterate offline.** Tuning against a live camera is
irreproducible — you change a threshold and your hand is in a different place. Instead:

1. `record_frames.py` a clip of the behaviour you care about.
2. `replay.py <name> --headless` to get a number (touch counts per frame).
3. Change thresholds in `config.yaml`, re-run, compare against identical frames.

`tools/make_synthetic_recording.py` generates a hardware-free clip, so the whole pipeline
is exercisable and testable with no camera attached.

## Layout

```
touchwall/
  capture.py            RealSenseCamera + MockCamera behind one protocol
  detection.py          height map -> touch band -> blobs -> candidates
  tracker.py            greedy NN matching, One-Euro smoothing, coasting -> stable IDs
  membrane.py           the rear-fabric rig: spatial high-pass + peak-fitting dent detector
  mapping.py            homography, camera pixels -> normalized [0..1] surface space
  outputs/ws.py         WebSocket :8765, per-frame JSON (asyncio on a daemon thread)
  outputs/tuio.py       TUIO 1.1 /tuio/2Dcur over UDP :3333
  demo_server.py        static HTTP for demo/, so paint.html is not opened via file://
  procedures.py         guided calibration: ordered steps, corners captured by touch
  commands.py           the control command surface: plain functions over a Pipeline
  control.py            loopback-only request/response channel; queues, never executes
  analysis.py           offline replay + threshold sweeps over recordings (no hardware)
  mcp_server.py         thin MCP wrapper over commands.py and analysis.py
  types.py              DepthFrame, Intrinsics, TouchCandidate, Touch  (stable contracts)
  config.py             config.yaml -> nested dataclasses, spec defaults as fallbacks
  main.py               pipeline wiring + the frame loop
  calibration/plane.py  RANSAC plane fit -> per-pixel expected surface depth
  ui/views.py           rendering: controller view, surface view
  ui/app.py             windows, display modes, hotkeys, ROI editor
tools/                  first_light, record_frames, replay, make_synthetic_recording
tests/                  pytest; conftest.py has the synthetic scene builders
calib/ recordings/ debug_dumps/    gitignored artifacts
```

## Invariants that are easy to break

- **Depth `0` means "no measurement", not "0mm away."** Treated as a distance it looks
  like an object jammed against the lens. Every stage must mask it out. This is the
  single easiest way to invent ghost touches.
- **Intrinsics come from the *processed* frame**, never the source stream profile. The
  decimation filter changes resolution and therefore fx/fy/ppx/ppy. Getting this wrong
  corrupts every deprojection and surfaces much later as a plane fit that won't converge.
- **Calibration order: aim the camera → fit the plane → calibrate the homography.** The
  plane depends only on camera pose; the homography depends on camera *and* projector.
- **Recordings store raw `uint16`**, converted to millimetres on load via the recorded
  `depth_scale`. Never hardcode 0.001 — it is per-device and a preset can change it.
- **Synthetic noise must be range-dependent *and* spatially correlated.** Flat i.i.d.
  gaussian noise is annihilated by detection's 3×3 morphological open — an isolated hot
  pixel needs its whole neighbourhood hot to survive — so a corpus built that way shows
  zero ghosts no matter how bad the thresholds are. `make_synthetic_recording.py` scales
  noise as z² and blurs it to a ~1.5px correlation length, which is what makes the
  scalar-vs-range-aware difference visible at all.
- **The surface model owns the height field** (`Surface.height_field`). `detection.py`
  consumes a height field and must not know whether it came from a plane, a snapshot, or
  a spatially high-passed membrane. Keep that seam.
- **`SurfaceModel.border_ring` is a `cached_property`.** If you mutate `roi_mask`, evict
  it (`model.__dict__.pop("border_ring", None)`) or detection uses a stale rim.
- **Outputs receive `tracker.current_touches()`, not `tracker.update()`'s return value.**
  `update` reports what *changed*; outputs need what *is*. TUIO's `alive` message must
  enumerate every live contact each frame, and a coasting contact missing from the wire
  flickers off and back on in every client.
- **Broadcast happens before rendering in the frame loop.** That keeps the spec's
  touch-to-emit latency budget free of the debug UI's render cost. Don't reorder them.
- **`cv2.imshow` silently recreates a window that has been closed.** So the frame loop
  must call `UI.window_closed()` *before* drawing; otherwise clicking the title-bar X
  reopens the window 33ms later in a loop that also defeats Task Manager's End Task
  (which just sends `WM_CLOSE`). Never move that check after the `imshow` calls.
- **`demo/paint.html` must be served over HTTP, not opened from disk.** Chrome and Edge
  treat a `file://` page as an opaque origin and block its WebSocket to localhost under
  Private Network Access. `demo_server.py` exists solely for this.
- **The control channel binds loopback only, and refuses anything else.** It can
  recalibrate the rig; the broadcast socket in `outputs/ws.py` deliberately binds
  `0.0.0.0` for clients. Opposite requirements, which is why they are separate sockets and
  why control commands are not inbound messages on the broadcast one.
- **Control commands are queued and drained by the frame loop, never executed on the
  socket thread.** They must be cheap, and anything needing the camera or surface sets a
  flag (`request_calibration()` and friends) for the loop to action at a safe point.
- **Sweeps and the ghost regression seed the RANSAC fit.** `build_surface_model` defaults
  to an unseeded generator, so the fitted plane — and whether a marginal blob clears the
  threshold — varies between runs. Two sweep rows fitted from different planes are not
  comparable, which is the whole premise of a sweep.
- **The tracker matches on `raw_xy`, never on the smoothed `cam_xy`.** One-Euro lags a
  fast contact by ~18px at 600px/s, which eats most of the 40px match radius before the
  finger has moved. Matching on the smoothed position makes crossing fingers swap IDs or
  spawn duplicates mid-stroke. Smoothing is for output; association uses measurements.
- Keep the dataclasses in `types.py` stable — they are the seams that make stages
  swappable.

## Status

Built: capture, plane calibration, range-aware detection, tracking, TUIO + WebSocket
outputs, the paint demo, UI (3 display modes), mock/replay, the membrane rig, an MCP
control surface, 233 tests. M0–M3 and M8 are met **against synthetic data only**. Nothing
has touched real hardware.

See the README for the milestone table and the prioritized next-session list.

Two things to hold in mind when picking up work here:

- **No number in this repo comes from a real camera yet.** The range-aware threshold
  validation is partly circular (synthetic noise generated from the same model the
  thresholds use), and the membrane rig has never seen fabric. Treat both as plausible,
  not proven, and let real recordings arbitrate.
- The projector arrives ~2026-08-01; until then the surface view uses a **provisional**
  mapping derived from the 4-corner ROI, which is a stand-in, not a calibration — see
  `mapping.py`.

## Deviations from the spec, and why

| Spec | Here | Reason |
|---|---|---|
| Build the mock camera first | Hardware first, mock built from real recordings | The camera was on hand; real stereo noise is what the thresholds must survive |
| Flat `debug_view.py` | `ui/` package | Needed controller/projector/combined display modes while no projector exists |
| decimation → spatial → temporal → hole-fill | Spatial+temporal wrapped in a disparity transform | Intel's recommended order; behaves better at finger edges. Toggle with `filters.disparity_domain` |
