# touchwall

Turns a RealSense depth camera aimed at any flat surface into a multi-touch input device.
Wall, table, floor — anything reasonably flat, at any camera angle, recalibratable in
about a minute.

It is a **server, not an app**: the pipeline broadcasts standard protocols and demo apps,
TouchDesigner patches and canvas engines are all just clients. Deterministic geometry and
classical CV only — no ML, no GPU, predictable latency.

See `docs/touch-input-pipeline-spec.md` for the full technical spec.

## Status

Working: capture, plane calibration, touch detection, tracking with stable IDs, operator
UI, record/replay, 89 tests. Milestones M0–M3 met against synthetic data, pending
validation on a real wall.

Not yet built: homography calibration (M4), TUIO/WebSocket outputs, the paint demo.

## Setup

Requires Python 3.10+. On Windows with no system Python:

```powershell
winget install -e --id Python.Python.3.12
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

No camera driver install is needed — the D4xx uses stock UVC and the `pyrealsense2` wheel
bundles the librealsense runtime.

## Running

```powershell
.venv\Scripts\python.exe tools\first_light.py       # verify the camera before anything else
.venv\Scripts\python.exe -m touchwall               # live
.venv\Scripts\python.exe -m touchwall --ui combined
```

Without hardware:

```powershell
.venv\Scripts\python.exe tools\make_synthetic_recording.py --overwrite
.venv\Scripts\python.exe -m touchwall --mock recordings\synthetic-touches
```

### First run

1. Aim the camera at the surface.
2. Clear the surface, press `[p]` — plane calibration. Want RMS <8mm, coverage >70%.
3. Press `[r]` and click **four** corners of the active area, `[enter]` to accept.
4. Touch the surface. Blobs appear in the controller view, points in the surface panel.

Hotkeys: `[p]` plane · `[r]` ROI · `[v]` depth/height view · `[m]` mask · `[s]` save
frame bundle · `[q]` quit.

## Display modes

`--ui controller` (default) puts everything on the laptop with the surface view inset.
`--ui projector` sends a fullscreen surface view to a second display. `--ui combined`
shows both side by side in one window.

## Development

Record at the wall once, then iterate offline against identical frames:

```powershell
.venv\Scripts\python.exe tools\record_frames.py five-fingers --seconds 15
.venv\Scripts\python.exe tools\replay.py five-fingers --headless
.venv\Scripts\python.exe -m pytest -q
```

All tunables live in `config.yaml`; see the field-tuning guide at the bottom of that file.
