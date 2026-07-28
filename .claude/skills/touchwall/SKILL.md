---
name: touchwall
description: Domain knowledge for the touchwall depth-camera touch pipeline — RealSense/depth-sensing behaviour, the coordinate geometry (plane fitting, deprojection, homography), the output protocols, the membrane (rear-fabric) rig, the MCP control channel, and the field-tuning playbook. Use when working on capture, calibration, detection, tracking, mapping, outputs or the operator UI in this repo; when touch detection misbehaves (ghost touches, dropped contacts, drifting positions, jittery blobs, laggy strokes); when calibrating a plane or homography; when choosing or changing threshold values in config.yaml; when running a threshold sweep against a recording; when driving the rig from an agent or working on its MCP server or control channel; when the debug window will not close; when a TUIO or WebSocket client sees nothing; when working on the fabric/rear-projection rig or bass-induced false touches; or when diagnosing a RealSense camera that will not stream, streams slowly, or returns holes.
---

# touchwall

A depth camera aimed obliquely at a flat surface, turned into multi-touch events.
`docs/touch-input-pipeline-spec.md` is the spec; `CLAUDE.md` covers repo mechanics and
commands. This skill is the domain knowledge that neither of those carries.

## The one-paragraph model

Calibration builds a **surface model**. At runtime it produces a **height field** — how far
each pixel sticks out toward the camera — and a finger in contact is a small region of that
field standing proud of the rest. Everything after is bookkeeping: rejecting regions of the
wrong size or shape, giving them stable identities across frames, and mapping their pixel
positions into projector space.

The two rigs differ only in how the height field is produced, and `detection.py` is
deliberately ignorant of which:

- **`front_rigid`** — a plane fit gives `D_surf[u,v]`, and `height = D_surf - depth`. A
  touch sits in a band whose ceiling is `t_max_mm` and whose floor is **per-pixel** by
  default, derived from the depth-noise model (see `references/tuning.md`).
- **`membrane_rear`** — the field is the deformation of fabric, spatially high-passed so
  that the membrane moving as a whole cancels out (see `references/membrane.md`).

That framing resolves most design questions. If a change doesn't make the height field more
accurate or the region selection more discriminating, it probably isn't worth making.

## Diagnostic routing

Match the symptom, then read the reference file named.

| Symptom | Likely cause | Read |
|---|---|---|
| Ghost touches on an empty surface | `t_min_mm` under the noise floor; stale plane; holes read as objects | `references/tuning.md` |
| Touches drop out mid-stroke | Finger leaving the band; temporal filter off; occlusion | `references/tuning.md` |
| Position lands off the fingertip | Oblique blob smear; provisional vs calibrated mapping | `references/geometry.md` |
| IDs swap, or a stroke breaks into several | Match radius, coast duration, smoothing lag | `references/tuning.md` |
| Plane fit won't converge / poor coverage | Wrong intrinsics; non-flat surface; ROI includes floor | `references/geometry.md` |
| Camera absent, slow, or full of holes | USB link speed; cable; surface material; sunlight | `references/hardware.md` |
| Depth noisy frame to frame | Filter chain, especially temporal | `references/hardware.md` |
| Window will not close / reopens itself | `cv2.imshow` recreates closed windows | `references/outputs-and-ui.md` |
| A client receives nothing, or contacts flicker | Snapshot vs event stream; `file://` origin | `references/outputs-and-ui.md` |
| Anything on the fabric / rear-projection rig | Spatial high-pass, dent detection, bass | `references/membrane.md` |
| False touches on every bass hit | Baseline width, or a temporal model crept in | `references/membrane.md` |
| Driving the rig from an agent; MCP tools | Control channel, command surface, sweeps | `references/mcp-and-control.md` |
| Tuning thresholds against a recording | Use `sweep_thresholds`, not repeated live edits | `references/mcp-and-control.md` |
| Calibrating a rig on an unfamiliar surface | Guided procedures; corners by touch, not mouse | `references/mcp-and-control.md` |
| Everything is subtly wrong after a change | Check the invariants in `CLAUDE.md` first | `CLAUDE.md` |

## Working rules

**Reproduce before tuning.** Never tune against a live camera — your hand moves between
runs. Record a clip, then iterate against identical frames: `tools/replay.py <name>
--headless` for a single setting, or `sweep_thresholds` (MCP, or `touchwall.analysis.sweep`)
to evaluate a whole grid at once and rank the tradeoff. A tuning change that doesn't move
those numbers didn't do anything. Neither path needs hardware.

**Two failure modes, opposed.** Ghosts (detecting nothing) and dropouts (missing
something real) trade off against each other. Every threshold change makes one better and
the other worse. Always check both: the `empty-wall` recording guards ghosts, the
`five-fingers` and `hover-vs-touch` recordings guard dropouts. Quote both when reporting
a tuning result.

**Prefer geometry to heuristics.** The pipeline is deliberately deterministic. Before
adding a special case, ask whether the surface model or the intrinsics are wrong — they
usually are. Accumulated heuristics are how this kind of system becomes untunable.

**Latency is a feature.** Budget is ~40ms server-side of an 80ms product budget: ~33ms
capture interval, ~7ms detection, ~1ms track/map/emit. The frame loop in `main.py` is
instrumented per stage and the numbers are on screen. Anything added to the per-frame
path needs to justify its milliseconds.

**Assume the operator is on a ladder.** This runs at live events. Failures must degrade,
not crash: the camera reconnects on replug, a failed plane fit keeps the previous model,
a missing config falls back to spec defaults. Preserve that behaviour.

## References

- `references/hardware.md` — RealSense D400 behaviour, the filter chain, USB, materials,
  lighting, and what each failure looks like.
- `references/geometry.md` — coordinate systems, deprojection, RANSAC plane fitting,
  ray-plane intersection, the homography and why it's exact here.
- `references/tuning.md` — symptom-to-knob playbook, calibration procedures, the
  acceptance tests per milestone, and the field drill.
- `references/outputs-and-ui.md` — the WebSocket and TUIO contracts, why outputs get a
  snapshot rather than the event stream, and the OpenCV HighGUI traps.
- `references/membrane.md` — the rear-fabric rig: why bass and fingers separate by spatial
  frequency, the measured tuning tables, and what has never been tested.
- `references/mcp-and-control.md` — driving the rig from an agent: the command surface, the
  loopback-only control channel, and how threshold sweeps rank results.
