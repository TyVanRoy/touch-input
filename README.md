# touchwall

Turns a RealSense depth camera aimed at any flat surface into a multi-touch input device.
Wall, table, floor — anything reasonably flat, at any camera angle, recalibratable in
about a minute.

It is a **server, not an app**: the pipeline broadcasts standard protocols and demo apps,
TouchDesigner patches and canvas engines are all just clients. Deterministic geometry and
classical CV only — no ML, no GPU, predictable latency.

See `docs/touch-input-pipeline-spec.md` for the full technical spec.

## Status

**233 tests passing.** The whole pipeline runs end to end with no hardware.

| Milestone | State |
|---|---|
| M0 mock pipeline | Done |
| M1 plane calibration | Done — **synthetic only**, needs a real wall |
| M2 detection | Done — **synthetic only**, needs a real wall |
| M3 tracking | Done — **synthetic only**, needs a real wall |
| M4 homography + paint demo | Client half done; calibration needs the projector |
| M4.5 `measure.py` | Not started — needs the projector |
| M5 field drill | Not started — needs hardware |
| M6 latency audit | Instrumented throughout; not yet measured on real capture |
| M7 `merge.py` | Not started — needs a second camera |
| M8 membrane detector | Done on synthetic data |
| M9 membrane on fabric | Not started — needs fabric |

Built: capture, plane calibration, range-aware detection, tracking with stable IDs,
TUIO + WebSocket outputs, the paint demo, a three-mode operator UI, record/replay, a
membrane (rear-fabric) rig validated against simulated bass, and an MCP server for driving
the rig and sweeping thresholds from an agent.

**Nothing has touched real hardware yet.** Every number below comes from synthetic data.

## Next session

The camera has never enumerated on USB — that's the blocker for most of what remains.

**Needs the camera (in priority order)**

1. `tools/first_light.py` — the hardware gate. Confirm USB 3.x, ~30fps, sane coverage.
2. Record the corpus: `empty-wall` (60s), `single-finger`, `five-fingers`,
   `hover-vs-touch`, `occlusion`. These become the regression fixtures.
3. **Validate range-aware thresholding.** `test_no_ghosts_on_the_real_empty_wall` is
   written and skipping until `recordings/empty-wall` exists. If real ghosts do *not*
   cluster at the far end of the wall, the noise model is wrong and should be
   reconsidered rather than retuned — see the note in `config.yaml`.
4. Tune against the real recordings, then run M2's acceptance tests. Use
   `sweep_thresholds` rather than hand-editing `config.yaml` — it scores a whole grid
   against identical frames and ranks the tradeoff.
5. Measure real touch-to-emit latency (M6).

**Needs the projector (~2026-08-01)**

6. `calibration/homography.py` — the real 6–9 point routine. Deletes the provisional
   ROI-quad mapping, which is a stand-in and labelled as such in the UI.
   **Cheaper than it looks:** `procedures.py` already has the touch-point plumbing —
   hold/release gating, median-of-samples per target, degenerate-quad rejection. What is
   missing is projected targets and `cv2.findHomography`, not a new state machine.
7. `tools/measure.py` (M4.5) — jitter, accuracy field, line-trace lag, inter-operator
   spread. Its Test 3 is what would have caught the One-Euro lag problem on hardware.

**Doable without hardware**

8. Membrane: slow temporal adaptation for tension drift and sag, with live-track
   neighbourhoods masked out so held touches don't dissolve into the baseline.
9. Membrane: range-aware `t_dent_on`, for the same reason the rigid rig needed it.
10. Capture is now the frame-loop bottleneck at ~33ms; render is down to ~14ms. Worth
    re-measuring the budget once real capture timings exist.
11. **A doc-drift test.** Documentation has now gone stale twice — once on the tuning
    knobs, once on the CLI — and both times it was caught by a hand-audit that happened to
    be run. Assert instead: every value in the docs' tables matches `Config()`, every
    argparse flag appears in `docs/operating-guide.md`, and every hotkey and MCP tool is
    documented somewhere. Those checks have been run ad hoc and passed; nothing enforces
    them. Roughly twenty minutes, and it converts a recurring manual chore into CI.

## Known gaps and cautions

- **The range-aware validation is partly circular.** The synthetic noise is generated
  from the same z² model the thresholds are derived from, so it tests the implementation,
  not the physics. Real data is the arbiter.
- **The surface view's mapping is provisional** until the projector arrives — four ROI
  corners stretched to a unit square, accurate only to where you clicked.
- **The membrane rig has never seen fabric.** Bass rejection, dent localization and the
  pressure axis are all validated against simulation.
- `t_dent_on_mm` and `t_min_mm` both have to clear the sensor noise floor, which grows as
  z². Neither is safe to copy between installs at different camera distances.

## Try it right now, with no hardware

```powershell
.venv\Scripts\python.exe tools\make_synthetic_recording.py --overwrite
.venv\Scripts\python.exe -m touchwall --mock recordings\synthetic-touches --ui combined
```

Then open **http://127.0.0.1:8080/paint.html**. Synthetic fingers paint coloured strokes
in the browser while the operator window shows the depth view, the tracked contacts and
the surface mapping side by side.

Open the demo over HTTP, not by double-clicking the file — browsers block WebSocket
connections from `file://` pages to localhost.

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

1. Aim the camera at the surface and lock the mount.
2. Mark the four corners of the active area on the surface — tape, chalk, whatever you can
   find again by touch.
3. **Press `[g]`** and follow the prompts: plane fit → idle check → touch each of the four
   corners in turn.
4. Touch the surface, or open the paint demo, to confirm.

`[c]` runs just the corner capture when the plane is still good. Corners are captured **by
touching them**, which beats clicking them in an oblique depth image — it defines the
reference points where the detector actually measures.

Hotkeys: `[g]` guided calibration · `[c]` capture corners · `[p]` plane only · `[r]` ROI by
mouse · `[v]` depth/height view · `[m]` mask · `[s]` save frame bundle · `[q]` quit.
`[esc]` cancels a running procedure rather than quitting.

**→ [`docs/operating-guide.md`](docs/operating-guide.md)** explains how to read the
display, what every colour and marker means, and how to tune. Read that one if you are
running the rig rather than working on the code.

## Driving it from an agent (MCP)

An MCP server exposes the rig to an agent — for diagnosing ghost touches, sweeping
thresholds, and calibrating without memorising hotkeys.

```powershell
# terminal 1 — the rig. Opens a control channel on 127.0.0.1:8766.
.venv\Scripts\python.exe -m touchwall --mock recordings\synthetic-touches

# terminal 2 — the MCP server
.venv\Scripts\python.exe -m touchwall.mcp_server
```

To register it with Claude Code, add to `.mcp.json` in the repo root (already checked in):

```json
{ "mcpServers": { "touchwall": {
    "command": ".venv/Scripts/python.exe", "args": ["-m", "touchwall.mcp_server"] } } }
```

Then ask things like *"why am I getting ghost touches?"* or *"sweep k_noise from 2 to 3
against the empty-wall recording"*.

**Tools that need the rig running:** `status`, `touches`, `diagnostics`,
`get_live_config`, `set_live_config`, `calibrate_plane`, `set_roi`, `save_debug_bundle`,
`stop_pipeline`.

**Tools that need nothing at all** — no camera, no projector, no pipeline:
`list_recordings`, `replay_recording`, `sweep_thresholds`, `get_file_config`.

That second group is most of the value. `sweep_thresholds` evaluates a whole grid of
threshold values against **identical frames** and ranks the tradeoff, which is the tedious
part of tuning and needs no hardware:

```
sweep_thresholds("empty-wall", {"range_aware.k_noise": [2.0, 2.5, 3.0]}, expected_contacts=5)
```

Two things worth knowing:

- **The control channel is loopback-only, on purpose.** It can recalibrate the rig, so it
  refuses to bind anything but `127.0.0.1` — at an event on venue wifi, an open control
  port is somebody stopping the show. Tunnel over SSH if you need it remotely, or set
  `--control-token` on a shared machine. Disable entirely with `--no-control`.
- **`set_live_config` does not write `config.yaml`.** Live edits apply from the next frame
  and vanish on restart, so an agent experimenting can't leave the rig in a state nobody
  can explain later.

`calibrate_plane` refuses if contacts are currently detected — calibrating with a hand in
frame biases the surface model and the failure is subtle. Pass `force=true` to override.

## Outputs

Both always-on, both stateless — clients connect and disconnect freely.

- **WebSocket** `:8765` — per-frame JSON:
  `{"t":…,"touches":[{"id":12,"phase":"move","x":0.43,"y":0.77,"pressure":0.6}]}`
- **TUIO 1.1** UDP `:3333` — `/tuio/2Dcur` alive/set/fseq, which TouchDesigner,
  Processing, Max and openFrameworks ingest natively.

Disable with `--no-outputs`; skip the demo HTTP server with `--no-demo`.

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
