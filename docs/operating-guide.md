# Operating guide

How to run the touch server and read what it shows you. For *what the system is*, see
`touch-input-pipeline-spec.md`. For working on the code, see `CLAUDE.md`.

---

## 1. Starting it

Open a terminal in the repo root. **Always use the venv interpreter explicitly** — there
is no system Python on this machine, and bare `python` hits the Microsoft Store alias stub
and fails with a confusing message.

### With no camera (right now)

```powershell
.venv\Scripts\python.exe -m touchwall --mock recordings\synthetic-touches --ui combined
```

Then open **http://127.0.0.1:8080/paint.html**.

Synthetic fingers replay through the real pipeline. The plane calibrates itself from the
recording, so there is nothing to set up.

### With the camera

```powershell
.venv\Scripts\python.exe tools\first_light.py     # hardware gate -- run this first
.venv\Scripts\python.exe -m touchwall
```

`first_light.py` answers the questions that otherwise get misdiagnosed as pipeline bugs:
is the camera there, is it on a USB 3 link, is it delivering the frame rate we asked for,
and is the depth image mostly real measurements rather than holes.

### Options

| Flag | Effect |
|---|---|
| `--mock recordings\<name>` | Replay a recording instead of the camera |
| `--ui controller` | One window, surface view as an inset (default) |
| `--ui combined` | One window, controller and surface side by side |
| `--ui projector` | Controller on the laptop, fullscreen surface on display 2 |
| `--no-outputs` | Do not start the TUIO/WebSocket servers |
| `--no-demo` | Do not serve `demo/paint.html` |
| `--demo-port N` | Port for the demo HTTP server (default 8080) |
| `--no-control` | Do not open the agent control channel (see §12) |
| `--control-port N` | Control channel port (default 8766, loopback only) |
| `--control-token S` | Require this token on control requests, for a shared machine |
| `--config PATH` | Use a different config file |
| `-v`, `--verbose` | Verbose; logs every touch down and up |

> **Do not double-click `demo/paint.html`.** Browsers block WebSocket connections from
> `file://` pages to localhost, so the demo will sit on "connecting" forever while the
> server is perfectly healthy. Always go through `http://127.0.0.1:8080/paint.html`.

---

## 2. First run on a real wall

Order matters: **aim → plane → active area → homography**. The plane fit depends only on
where the camera is pointing; the homography depends on the camera *and* the projector.
Move the camera and you redo both; move the projector and you redo only the homography.

### The guided way (recommended)

1. **Aim the camera** at the surface and lock the mount down. A sagging clamp silently
   ruins the calibration later.
2. **Mark the four corners** of the active area on the surface — tape, chalk, existing
   architectural features, anything you can find again by touch.
3. **Press `[g]`** and follow the on-screen prompts. It runs, in order:
   - **Plane fit** — keep the surface clear. Fails with a reason if RMS is over 8mm or
     coverage under 70%.
   - **Idle check** — keeps watching a clear surface for ~2s and fails if false touches
     get through, naming the threshold to raise. This is the M2 ghost check, done at the
     cheapest possible moment rather than discovered mid-session.
   - **Four corners** — touch each in the order prompted (top-left, top-right,
     bottom-right, bottom-left), hold until it registers, then lift.
4. **Touch the surface**, or open the paint demo, to confirm.

`[esc]` cancels at any point. `[c]` runs just the corner capture, for when only the active
area changed and the plane is still good.

### Why touch the corners rather than click them

`[c]` and `[g]` capture corners **by touching the surface**. `[r]` is the older path: you
click them with the **mouse, in the depth image** on the laptop. Prefer touching, for two
reasons:

- It defines the corners where the detector actually measures. Detection reports the
  centroid of a blob's closest-to-surface quartile, which sits slightly off the geometric
  fingertip because of the oblique view. Corners defined by *detected touches* fold that
  bias into the mapping instead of fighting it.
- A wall is a skewed quadrilateral in an oblique depth view. Twenty pixels of click error
  at the far edge is several centimetres of wall — precisely where the pixel footprint is
  largest.

`[r]` is still there for masking off an irregular region with more than four corners,
which the touch path does not do.

### The manual way

`[p]` for the plane, then `[r]` and mouse-click corners, `[enter]` to accept. Right-click
or `[backspace]` undoes a corner, `[esc]` cancels. Use **exactly four** corners where you
can — that is what produces the provisional mapping.

Calibration persists to `calib/surface.npz` and reloads on the next start.

---

## 3. Reading the controller view

By default this is the **height view**: not raw depth, but how far each pixel sticks out
in front of the calibrated surface. This is the view to tune against, because it shows
directly what the thresholds are cutting rather than leaving you to infer it from
behaviour. Press **`[v]`** for the raw depth colormap, which is better for aiming.

### Colours

| What you see | Means |
|---|---|
| Near-black | At or below `t_min_mm` (8mm) — the surface itself plus sensor noise |
| Red | Low in the touch band — a fingertip pressed right against the surface |
| Yellow | High in the touch band, near `t_max_mm` — about to be discarded as a hover |
| Cool dim blue-grey | Above the band: hovering hands, forearms, bodies. Brightens with distance |
| Magenta tint | The touch-band mask — the pixels that passed the threshold and went to blob detection |
| Dimmed region | Outside the ROI, ignored entirely |
| Yellow polygon | Your ROI, with numbered corners |

**A correctly calibrated plane makes the whole surface go flat black.** Blotches,
gradients or drifting patches there mean the plane fit is wrong, and everything downstream
will be wrong with it. That is the single most useful thing this view tells you.

### Markers

| Marker | Means |
|---|---|
| Faint grey circle | A raw per-frame blob from detection, no identity yet. Sized by pixel area |
| Bright circle + crosshair + `#N` | A tracked contact with a stable ID. Colour is keyed to the ID |
| Trailing line | The contact's last 32 positions |
| Thin hollow circle marked "coast" | The tracker is holding a contact whose blob briefly vanished — a *guess*, not a measurement |

The useful signal is the **difference** between the grey and the bright markers. A grey
blob with no bright marker on it is a contact the tracker is failing to pick up.

---

## 4. Reading the status panel

```
 30.0 fps  52.0 ms/frame  [mock synthetic-touches]
   capture 33.0  detect  4.9  track  0.1  render 13.8
 touches 5   blobs 5   rejected 28
 plane RMS 0.5mm, 100% coverage
 mapping: provisional (ROI quad)
```

| Line | What to watch for |
|---|---|
| Per-stage timings | The latency budget, measured rather than estimated. `render` is the debug UI's own cost and does **not** count against touch-to-emit latency, because broadcast happens before rendering |
| `touches` | Confirmed, tracked contacts |
| `blobs` | Raw candidates this frame, before tracking |
| `rejected` | Blobs thrown out by the area or border filters. If this climbs while you are touching, the area window is wrong for the camera distance |
| Plane line | Green is healthy, red failed its checks. Want RMS <8mm, coverage >70% |
| Mapping line | Says `provisional` until a real homography exists |

---

## 5. Reading the surface view

Normalized `[0..1]²` — projector space. This is what the projector will eventually
display; for now it lives on your screen. Grid lines mark 10% intervals, brighter at the
centre. Each contact appears as a ring labelled with its ID, in the same colour as the
controller view, so you can match them up.

A contact mapping **outside** the surface is drawn red rather than silently clamped —
callers need to be able to tell "at the edge" from "off the surface".

> **The yellow PROVISIONAL MAPPING warning is important.** Until the projector arrives,
> the mapping is just your four ROI corners stretched to a unit square. It is a stand-in
> so the view is legible, not a calibration, and its accuracy is only as good as where you
> clicked. The real 6–9 point homography replaces it and the warning disappears.

---

## 6. The paint demo

Every touch ID gets a hue, golden-angle stepped so adjacent IDs never look similar. Stroke
width runs *inverse* to speed — a slow deliberate stroke draws fat, a fast flick draws
thin — scaled by pressure. The ring is the live cursor. **Double-tap a corner to clear.**

Pressure here is depth into the touch band, not force: a depth camera cannot measure force.
1.0 means right against the surface, 0.0 means at the top of the band.

If you are watching the mock loop, the colours change each time it repeats. That is
correct — IDs are never recycled within a session, so each loop gets fresh IDs and hues.

---

## 7. Hotkeys

| Key | Action |
|---|---|
| `g` | **Guided calibration** — plane, idle check, four touched corners |
| `c` | **Capture corners** by touch (needs an existing plane fit) |
| `p` | Plane calibration only (clear the surface first) |
| `r` | Redraw the ROI by mouse, in the depth image |
| `v` | Toggle height / depth view |
| `m` | Toggle the touch-band mask overlay |
| `s` | Save a frame bundle to `debug_dumps/` for offline analysis |
| `h` | Homography calibration (arrives with the projector) |
| `q` or `Esc` | Quit |

During ROI editing: click to add a corner, right-click or `[backspace]` to undo,
`[enter]` to accept, `[esc]` to cancel. `[q]` does not quit while editing.

**While a guided procedure runs, `[esc]` cancels the procedure rather than quitting** —
someone with their hands on the wall reaching for "stop this" should not take the server
down. `[q]` still quits.

Closing the window with its X also exits cleanly.

---

## 8. Consuming the output

Both outputs are always-on and stateless — connect and disconnect whenever.

**WebSocket** `ws://<host>:8765`, one message per frame:

```json
{"t": 1234567.89,
 "touches": [{"id": 12, "phase": "move", "x": 0.4312, "y": 0.7719, "pressure": 0.6}]}
```

`x`/`y` are normalized surface coordinates and are **not** clamped. An empty `touches`
array is how you learn everything lifted.

**TUIO 1.1** UDP `:3333`, `/tuio/2Dcur` with the standard alive/set/fseq pattern —
TouchDesigner, Processing, Max and openFrameworks ingest this natively. Note TUIO 2Dcur
carries no pressure field; use the WebSocket if you need it.

---

## 9. Tuning

### The threshold floor is per-pixel by default

`touch.threshold_mode` is **`range_aware`**, which means the touch band's floor is computed
per pixel from the depth-noise model rather than taken from `t_min_mm`:

```
sigma_z(z)  = z^2 * subpixel_err / (fx * baseline)     # fx, baseline read from the device
T_min[u,v]  = clamp(k_noise * sigma_z * temporal_gain, t_min_floor, t_min_ceiling)
```

Stereo noise grows with the *square* of distance, so on a wall viewed obliquely the far
corners are several times noisier than the near edge and one number cannot suit both.

**So in `range_aware` mode, editing `t_min_mm` does nothing.** The knobs are
`touch.range_aware.k_noise` (how many sigma of margin), `t_min_floor` and `t_min_ceiling`.
Set `threshold_mode: scalar` to go back to a single `t_min_mm` for the whole frame.

Expect ghosts to appear **at the far end of the wall specifically**. If they are spread
evenly across it, something else is wrong — most likely a stale plane fit.

The area window scales as 1/z² alongside it, because the same fingertip covers far fewer
pixels at the far end. `area_min_px`/`area_max_px` are quoted at
`touch.range_aware.area_ref_mm`.

> This is validated on synthetic data only, and that validation is partly circular — the
> synthetic noise is generated from the same model the thresholds use. A 60-second
> `empty-wall` recording on the real rig is what settles it.

### The two knobs that still matter

- **`t_max_mm`** (35) — the ceiling, and still a single number. Raise it if touches drop
  mid-press; too high and hovering starts registering.
- **`confirm_frames`** (2) — how many consecutive frames a blob must survive before it is
  announced. This is what absorbs single-frame noise blobs, and it is the reason a handful
  of raw ghost blobs never reach a client.

In `scalar` mode, `t_min_mm` is the floor again: set it from the plane fit's reported
**RMS** and clear it with margin.

Different surfaces genuinely need different bands. Smooth drywall and textured concrete
are not the same problem, and retuning is a 30-second config edit by design.

**Do not tune against a live camera.** Your hand moves between runs, so nothing is
comparable. Record a clip, then iterate offline against identical frames:

```powershell
.venv\Scripts\python.exe tools\record_frames.py five-fingers --seconds 15
.venv\Scripts\python.exe tools\replay.py five-fingers --headless
```

`--headless` prints touch counts per frame with no window. A tuning change that does not
move that number did nothing.

Full symptom-to-knob tables live in `.claude/skills/touchwall/references/tuning.md`.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `python` not found | Store alias stub | Use `.venv\Scripts\python.exe` |
| `0 device(s)` | Not plugged in, or a dead cable | Blue/SS port, the active cable that shipped with it, no hub |
| USB 2.1 reported | Cable or port | Different port; bandwidth-starved depth otherwise |
| Demo stuck on "connecting" | Opened via `file://` | Use `http://127.0.0.1:8080/paint.html` |
| Ghost touches on an empty wall | Stale plane, or `t_min_mm` under the noise floor | Recalibrate with `[p]`; raise `t_min_mm` |
| Touches drop mid-stroke | Contact leaving the band | Raise `t_max_mm` slightly; raise `tracker.coast_ms` |
| Nothing detected at all | No surface model | Clear the surface and press `[p]` |
| Surface view empty | No mapping | Press `[r]` and click **four** corners |
| Plane fit unhealthy | Crooked aim, clutter, or a non-flat surface | Re-aim; draw an ROI excluding floor and ceiling |
| Port already in use | A previous instance is still running | Close it, or pass `--no-outputs` |
| Ghosts only at the far end | Expected; the noise floor rises with range | Raise `range_aware.k_noise`, or move the camera closer |
| Ghosts spread evenly | *Not* a threshold problem | Recalibrate the plane with `[p]` |
| Editing `t_min_mm` changes nothing | `threshold_mode` is `range_aware` | Tune `range_aware.*`, or switch to `scalar` |
| Far-end touches ignored | `t_min_ceiling` clamping too hard at range | Move closer; the far band is genuinely narrow |
| Agent reports `not_running` | The pipeline isn't up, or `--no-control` was passed | Start `python -m touchwall`; offline tools work regardless |
| Live config change didn't take effect | It's a startup-only path | Check `restart_required` in the reply; restart the rig |
| Config edits vanished on restart | `set_live_config` never writes the file | Edit `config.yaml` to persist |

---

## 11. The membrane rig

A second configuration exists in the code: `rig: membrane_rear`. Stretched fabric under
tension, depth camera **behind** it viewing face-on, rear projection. A touch is a
*deformation* — the finger dents the membrane toward the camera rather than crossing a
plane in front of it.

Switch with `rig: membrane_rear` in `config.yaml`. Calibration is the same gesture — clear
the surface, press `[p]` — but it captures the relaxed membrane rather than fitting a
plane, and saves to `calib/membrane.npz`.

What differs for the operator:

- **Pressure is real.** Dent depth is a physical quantity, not a position within a band.
  `dent_full_scale_mm` is per-fabric and must be calibrated per install, since tension
  varies every time the frame is assembled.
- **Bass is the enemy.** Subwoofers make the whole membrane breathe. That is removed by
  subtracting a spatially blurred copy of the deformation each frame, so global motion
  cancels while a fingertip survives. `baseline_sigma_mm` controls the separation and is
  the parameter to retune per fabric — it depends on the frame size and tension, which set
  the membrane's mode wavelength.
- **A margin of the frame edge is ignored**, because the blur cannot see past the boundary
  and the estimate there is unreliable. On a real rig that margin is where the fabric meets
  the frame anyway.
- **No hover, no hands, no bodies.** The camera sees only the surface. Those tiers need the
  front-facing rig; the two compose.

> **Never tested on fabric.** Every claim above is validated against simulation only. See
> `.claude/skills/touchwall/references/membrane.md` before working on it.

---

## 12. Driving it from an agent

The rig opens a control channel on `127.0.0.1:8766` and an MCP server exposes it, so you
can ask an agent to diagnose and tune instead of memorising hotkeys:

```powershell
.venv\Scripts\python.exe -m touchwall --mock recordings\synthetic-touches   # terminal 1
.venv\Scripts\python.exe -m touchwall.mcp_server                            # terminal 2
```

`.mcp.json` in the repo root registers it with Claude Code. Then ask things like *"why am
I getting ghost touches?"* or *"sweep k_noise from 2 to 3 against the empty-wall clip."*

**Useful without the rig running at all** — no camera, no projector, no pipeline:
`list_recordings`, `replay_recording`, `sweep_thresholds`, `get_file_config`. The sweep is
the fastest way to tune: it scores a whole grid of threshold values against identical
frames and ranks the tradeoff, which repeatedly editing `config.yaml` cannot do.

**With the rig running:** `status`, `touches`, `diagnostics`, `get_live_config`,
`set_live_config`, `calibrate_plane`, `set_roi`, `save_debug_bundle`, `stop_pipeline`, and
the guided procedures — `start_calibration`, `calibration_status`, `cancel_calibration`.

### Calibrating through an agent

The same procedures `[g]` and `[c]` run are available over MCP, which suits the two-person
case: one person at the wall with their hands on the surface, one at the laptop (or the
person at the wall talking to an agent).

The agent calls `start_calibration`, then polls `calibration_status` and **reads each
`prompt` aloud** — the person touching corners cannot see the screen. `state` goes
`running` → `done`, or `failed` with a `message` saying what to change. It is asynchronous
by nature: the corner steps wait on a human, so it will not complete within one call.

Three things to know before you use it at the wall:

- **The control channel is loopback-only and refuses to bind anything else.** It can
  recalibrate the rig, so at an event on venue wifi an open control port is somebody
  stopping the show. Tunnel over SSH if you need it remotely, add `--control-token` on a
  shared machine, or `--no-control` to switch it off.
- **`set_live_config` does not write `config.yaml`.** Edits apply from the next frame and
  vanish on restart. Persist anything you want to keep by editing the file yourself.
- **`calibrate_plane` refuses when contacts are detected**, because calibrating with a hand
  in frame biases the model and the failure is subtle. `force=true` overrides.
