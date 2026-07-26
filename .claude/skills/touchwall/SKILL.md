---
name: touchwall
description: Domain knowledge for the touchwall depth-camera touch pipeline — RealSense/depth-sensing behaviour, the coordinate geometry (plane fitting, deprojection, homography), and the field-tuning playbook. Use when working on capture, calibration, detection, tracking, mapping or the operator UI in this repo; when touch detection misbehaves (ghost touches, dropped contacts, drifting positions, jittery blobs); when calibrating a plane or homography; when choosing or changing threshold values in config.yaml; or when diagnosing a RealSense camera that will not stream, streams slowly, or returns holes.
---

# touchwall

A depth camera aimed obliquely at a flat surface, turned into multi-touch events.
`docs/touch-input-pipeline-spec.md` is the spec; `CLAUDE.md` covers repo mechanics and
commands. This skill is the domain knowledge that neither of those carries.

## The one-paragraph model

Calibration builds `D_surf[u,v]` — the depth the camera *would* read at every pixel if
nothing were in front of the surface. At runtime, `height = D_surf - depth` is how far
each pixel sticks out toward the camera. A finger touching the wall is a small blob of
pixels sitting 8–35mm proud of it. Everything else in the pipeline is bookkeeping:
rejecting blobs that are the wrong size or shape, giving them stable identities across
frames, and mapping their pixel positions into projector space.

That framing resolves most design questions. If a change doesn't make the height map
more accurate or the blob selection more discriminating, it probably isn't worth making.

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
| Everything is subtly wrong after a change | Check the invariants in `CLAUDE.md` first | `CLAUDE.md` |

## Working rules

**Reproduce before tuning.** Never tune against a live camera — your hand moves between
runs. Record a clip, then iterate with `tools/replay.py <name> --headless`, which prints
touch counts per frame over identical input. A tuning change that doesn't move that
number didn't do anything.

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
