# Touch Input Pipeline — Technical Spec

*Companion to The Wall — Project Overview. This document specifies the touch server: the standalone software that turns a RealSense D456 aimed at a surface into a stream of tracked, projector-space multi-touch events. The repo is built from this spec.*

**Status:** Implementation spec v1.0
**Target hardware:** RealSense D456 (D455-class), any projector, laptop (no GPU required)
**Language/stack:** Python 3.10+, `pyrealsense2`, NumPy, OpenCV; `python-osc` (TUIO), `websockets`

---

## 0. Design goals

1. **Surface-agnostic:** works on any reasonably flat surface (wall, table, floor) at any camera angle, recalibratable in ~1 minute. Nothing assumes verticality.
2. **Modular:** each pipeline stage is an independent, testable module with a narrow interface. The camera, the surface model, the tracker, and the outputs are all swappable.
3. **No ML:** deterministic geometry + classical CV only. Predictable latency, no model dependencies.
4. **Server, not app:** the pipeline broadcasts standard protocols (TUIO/UDP + WebSocket/JSON). Demo apps, TouchDesigner patches, and the future canvas engine are all just clients.
5. **Field-ready:** one command to launch; config in one file; on-screen debug view; the whole rig goes from unpacked to painting in <10 minutes on an unfamiliar wall.

---

## 1. Architecture

```
┌─────────────┐   depth frames    ┌──────────────┐  touch candidates  ┌──────────┐
│  capture.py  │ ────────────────▶ │ detection.py │ ─────────────────▶ │ tracker  │
│ (RealSense)  │                   │ (plane sub + │                    │   .py    │
└─────────────┘                    │  blobs)      │                    └────┬─────┘
       ▲                           └──────▲───────┘                         │ touch events
       │ config: stream profile           │ surface model                   ▼ (id, x, y, phase)
┌──────┴───────┐                   ┌──────┴───────┐                   ┌───────────┐
│  config.yaml │                   │ calibration/ │                   │ mapping.py│
└──────────────┘                   │  plane.py    │                   │(homography│
                                   └──────────────┘                   │ cam→proj) │
                                                                      └────┬──────┘
                                                     projector-space touches│
                                              ┌──────────────┬─────────────┴──┐
                                              ▼              ▼                ▼
                                        outputs/tuio.py  outputs/ws.py   debug_view.py
                                        (UDP :3333)      (WS :8765)      (OpenCV window)
```

**Data flow contract between stages** (keep these dataclasses stable):

```python
TouchCandidate: cam_xy: (float, float)   # pixel coords in depth image
                depth_mm: float          # distance above surface
                area_px: int

Touch:          id: int
                phase: str               # "down" | "move" | "up"
                cam_xy: (float, float)
                surf_xy: (float, float)  # normalized projector space [0..1]
                pressure: float          # 0..1 from proximity band (optional)
```

---

## 2. Module specs

### 2.1 `capture.py` — camera interface

- Open the D456 via `pyrealsense2`: **depth stream 848×480 @ 30fps** (best depth-quality mode for D455-class; 640×480 acceptable fallback). RGB stream optional (off by default — not needed for touch, saves USB bandwidth).
- Apply on-device/SDK filters in this order: `decimation` (optional, off by default), `spatial` (light: alpha≈0.5, delta≈20), `temporal` (alpha≈0.4, delta≈20, persistence=3), `hole_filling` (mode 1). Temporal filter matters most — raw stereo depth is noisy frame-to-frame and the filter buys touch stability cheaply. Tune later; expose all in config.
- Emit `(depth_frame_mm: np.ndarray[H,W] float32, timestamp)` per frame.
- Handle hot-replug: on device disconnect, retry loop with logging, never crash the server.
- **Interface:** `Camera.frames() -> generator`, so a mock camera (recorded `.npy` frames) can drive the whole pipeline for development without hardware. Build the mock first.

### 2.2 `calibration/plane.py` — surface model

Two supported surface models; start with (a):

**(a) Plane fit (default).**
1. Operator clears the surface, presses key.
2. Capture N=30 frames; per-pixel median → clean depth map.
3. Deproject a random sample (~5k) of pixels to 3D camera-space points (SDK intrinsics: `rs2_deproject_pixel_to_point`).
4. **RANSAC plane fit** (threshold ~8mm, ~200 iters) so stray objects/bodies in frame don't corrupt the model. Keep inlier plane `(n, d)`.
5. Precompute per-pixel **expected surface depth** `D_surf[u,v]` by ray-plane intersection for every pixel. Store as an array — runtime touch detection is then pure array math.

**(b) Depth snapshot (fallback for non-flat surfaces).** `D_surf` = the median depth map itself (no plane assumption). Works on curved/irregular surfaces; more sensitive to camera shift. Config flag.

- Persist calibration to disk (`calib/surface.npz`) with a timestamp; auto-load on start; hotkey to recalibrate live.
- **Validity metric:** report RMS of inliers and % inlier coverage; warn if <70% of the designated ROI fits the plane (crooked aim, obstruction).
- Support an operator-drawn **ROI polygon** (click corners in debug view): pixels outside are ignored entirely (masks off floor, ceiling, people beside the wall).

### 2.3 `detection.py` — touch candidates

Per frame, pure NumPy:

1. `height = D_surf - depth_frame` (positive = closer to camera than surface, i.e. something in front of the wall).
2. **Touch band:** `mask = (height > T_min) & (height < T_max)` with defaults `T_min=8mm`, `T_max=35mm`. Below `T_min` is sensor noise / the surface itself; above `T_max` is a hovering hand or a body, not a touch.
   - Optional **hover band** (35–120mm) as a second mask for hover/glow features later; emit as separate candidate type, off by default.
3. Morphological open (3×3) to kill speckle → `cv2.connectedComponentsWithStats`.
4. Filter components by area: `A_min=40px`, `A_max=1500px` at 848×480 (fingertip → palm-edge scale; tune to camera distance — expose in config). Reject blobs touching the ROI border option (arms crossing in from outside).
5. For each surviving blob, the touch point = centroid of its **closest-to-surface quartile** of pixels (more stable than plain centroid, biases toward the fingertip actually pressing).
6. Emit `TouchCandidate` list.

**Note on angle:** because the camera views the surface obliquely, a finger's blob smears slightly along the view axis. The closest-quartile centroid largely compensates; residual bias is absorbed by the homography (it's calibrated with the same fingers that will use it).

### 2.4 `tracker.py` — identity & lifecycle

Greedy nearest-neighbor matcher, per frame:

- Match candidates to live tracks within `R_match=40px` (config), closest-first.
- Unmatched candidate → new track: phase `down` (require `M_confirm=2` consecutive frames before emitting `down` — kills one-frame ghosts).
- Matched → `move`; apply **One-Euro filter** to position (min_cutoff≈1.0, beta≈0.007 — tune by feel) for smoothing without perceptible lag. Plain EMA is an acceptable v0.
- Unmatched track → **coasting**: keep alive `T_coast=200ms`, position frozen (or velocity-extrapolated, config). If a candidate reappears within `R_recover=60px` → silently re-link (occlusion survived). Else after coast expiry → `up`.
- Track IDs monotonically increasing ints; never recycled within a session.
- Per-frame budget: this must run in <2ms for 20 tracks. It will.

### 2.5 `mapping.py` — camera → projector space

- **Model:** single 3×3 homography `H` mapping depth-image pixel coords → normalized projector coords `[0..1]²`. A homography is exact for plane-to-plane, which is our situation by construction.
- **Calibration routine (`calibrate_homography.py`, interactive):**
  1. Server tells the client (or a built-in fullscreen window on the projector output) to display crosshair 1 of K.
  2. Operator touches the crosshair; server takes the median of the touch position over ~0.5s of contact; advance to next.
  3. K=4 minimum (corners, inset ~8% from edges), **K=6–9 recommended** (adds center + midpoints; least-squares `cv2.findHomography` absorbs lens distortion residue and sloppy touches).
  4. Report reprojection error; warn if >0.01 normalized (~1cm on a 1m wall). Persist `calib/homography.npz`.
- Runtime: `surf_xy = normalize(H @ cam_xy)`; clamp/flag out-of-bounds.
- **Invariant to remember:** homography depends on *both* camera pose and projector pose. Move either → recalibrate (60s). Plane calibration depends only on camera → aim camera first, then plane, then homography.

### 2.6 `outputs/` — broadcast

- **`tuio.py`:** TUIO 1.1 `/tuio/2Dcur` profile over UDP :3333 (the multitouch lingua franca — TouchDesigner, Processing, most creative tools ingest natively). alive/set/fseq message pattern per spec.
- **`ws.py`:** WebSocket server :8765 broadcasting per-frame JSON:
  ```json
  {"t": 1234567.89, "touches": [{"id": 12, "phase": "move", "x": 0.4312, "y": 0.7719, "pressure": 0.6}]}
  ```
  This is what quick web demos consume.
- Both always-on; both stateless (clients can connect anytime).

### 2.7 `debug_view.py` — operator eyes

OpenCV window showing: depth colormap, ROI polygon, touch-band mask overlay, tracked touches (ID + trail), plane-fit stats, FPS/latency counters. Hotkeys: `[p]` plane recal, `[h]` homography recal, `[r]` ROI redraw, `[s]` save frame bundle for offline debugging, `[q]` quit. This window is the field tool — invest in it.

### 2.8 `demo/paint.html` — the client

Single-file web app (canvas + WebSocket): each touch ID gets a hue; strokes with velocity-mapped width and a particle trail; double-tap corner to clear. Fullscreened on the projector output, it *is* the Orlando demo. Deliberately trivial — the server is the product.

---

## 3. Configuration (`config.yaml`)

All tunables in one file, hot-reloadable where cheap:

```yaml
camera:   {width: 848, height: 480, fps: 30, filters: {...}}
surface:  {model: plane, roi: [...], recal_hotkey: p}
touch:    {t_min_mm: 8, t_max_mm: 35, area_min_px: 40, area_max_px: 1500,
           confirm_frames: 2, hover_band: off}
tracker:  {match_px: 40, coast_ms: 200, recover_px: 60,
           one_euro: {min_cutoff: 1.0, beta: 0.007}}
outputs:  {tuio_port: 3333, ws_port: 8765}
```

**Field-tuning guide (the two knobs that matter):**
- Ghost touches / flicker → raise `t_min_mm` (surface texture/noise) or `confirm_frames`.
- Touches drop while finger is down → raise `t_max_mm` slightly, raise `coast_ms`, check temporal filter.
- Different surfaces genuinely need different bands (smooth drywall vs. textured concrete) — retuning is a 30-second config edit, by design.

---

## 4. Repo layout

```
touchwall/
  touchwall/
    capture.py  detection.py  tracker.py  mapping.py
    calibration/plane.py  calibration/homography.py
    outputs/tuio.py  outputs/ws.py
    debug_view.py  config.py  main.py
  demo/paint.html
  tools/record_frames.py  tools/replay.py     # mock-camera dev workflow
  calib/            # gitignored artifacts
  config.yaml
  README.md
```

`main.py` wires the pipeline and runs the loop. Target: `python -m touchwall` = whole system up.

---

## 5. Milestones & acceptance tests

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Mock-camera pipeline | Recorded frames replay through detection→tracker→WS; unit tests on synthetic blobs |
| M1 | Live depth + plane calib | Plane RMS <8mm on a real wall; recal in <60s |
| M2 | Touch detection | 5+ simultaneous touches, no ghosts over 60s idle, no dropouts during slow strokes |
| M3 | Tracking | IDs stable through crossing fingers; coasting survives a 150ms hand-over-hand occlusion |
| M4 | Homography + paint demo | Reprojection <1cm; drawn line lands under the finger along the full wall |
| M5 | Field drill | Unpack → aimed → plane → homography → painting **<10 min**, twice in a row, on a wall not used for development |
| M6 | Latency audit | Touch-to-pixel (camera capture → WS emit) measured <45ms; feel-test with paint app + projector |

Latency accounting: ~33ms capture interval + ~5ms filters/detection + ~1ms track/map/emit ≈ **~40ms server-side**, leaving headroom for client render + projector lag inside the 80ms product budget.

---

## 6. Known pitfalls (pre-answered)

- **USB bandwidth:** depth-only streaming avoids most D4xx USB woes; use the 5m *active* cable; plug straight into the laptop (no hubs).
- **Projector light:** invisible to stereo IR depth — but *do* verify no IR content is emitted by lamp projectors at close range (check depth noise with projector on/off during Orlando).
- **Sunlight:** direct sun degrades D4xx depth (IR washout). Night events fine; daytime outdoor needs shade over the wall — test, don't assume.
- **Surface materials:** very dark matte or IR-absorbing surfaces return weak stereo texture; the D456's projected IR pattern usually covers it, but validate on the actual wall material; the plane-fit coverage metric will expose problems immediately.
- **Camera mount creep:** a sagging clamp silently ruins the homography. Rigid mount, and glance at the debug reprojection marker between sets.
- **Multiple people ≠ multiple problems:** the tracker doesn't know or care about people; only blob geometry matters. Reaching *across* someone triggers coasting — already handled.

---

## 7. Extension seams (designed-in, not built)

- **Second camera:** run a second full pipeline instance with its own calibrations; add `merge.py` deduping touches within ~3cm in projector space. No sync hardware.
- **Hover tier:** the 35–120mm band already computed in detection; enable + emit as `hover` phase.
- **Surface model (b)** enables curved/irregular surfaces (props, sculptural walls) with zero pipeline changes.
- **Wand tier:** an IR-bright dot on the wall appears in the *IR image* (not depth) — a future `wand.py` can share capture, mapping, tracker, and outputs, adding only dot detection. The architecture anticipates it.
