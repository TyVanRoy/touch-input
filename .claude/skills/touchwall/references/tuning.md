# Tuning and field procedures

## Start here: sweep, don't hand-edit

The fastest way to tune is **not** editing `config.yaml` and re-running. Use the sweep:

```
sweep_thresholds("empty-wall", {"range_aware.k_noise": [2.0, 2.5, 3.0]}, expected_contacts=5)
```

It evaluates every combination against **identical frames** and ranks the tradeoff — which
repeated live edits fundamentally cannot do, because your hand is somewhere different each
run. Available as an MCP tool or directly via `touchwall.analysis.sweep`. Needs no camera,
no projector, and no running pipeline; just a recording.

Ranked by confirmed ghost contacts, then raw ghost blobs, then contact retention, then
total IDs issued. Read all four — a row with zero ghosts that also drops fingers is not a
win. Full semantics, and why the `ids_issued` tiebreak matters, in
`references/mcp-and-control.md`.

**A sweep optimises one clip.** Confirm the winner against a recording with the opposite
failure mode before adopting it.

For a live rig, `diagnostics` beats `status` for anything ghost-related: it reports a 3×3
spatial grid, and *where* ghosts fall is what distinguishes a threshold problem from a
stale plane fit.

Hand-editing is still right when you are changing something a sweep cannot express — the
filter chain, the rig, the camera profile.

## Range-aware thresholds (the default)

`touch.threshold_mode: range_aware` derives `t_min` per pixel from the depth-noise model
instead of using one number everywhere:

```
sigma_z(z) = z^2 * subpixel_err / (fx * baseline)      # fx and baseline from the device
T_min[u,v] = clamp(k_noise * sigma_z * temporal_gain, t_min_floor, t_min_ceiling)
```

**Why it matters.** Stereo noise grows as z², so across a 1.0–2.8m wall the far corners
are roughly eight times noisier than the near edge. One threshold cannot serve both.
On synthetic data with that geometry, scalar mode issued **211 track IDs for 5 pressed
fingers**; range-aware issued 12 and confirmed exactly 5.

**Expect ghosts to be a far-corner phenomenon.** If they are uniform across the wall, the
cause is something else — a stale plane, or a surface that is not flat.

The area window scales as 1/z² alongside it, since the same fingertip covers far fewer
pixels at the far end. `area_min_px`/`area_max_px` are quoted at `area_ref_mm`.

**This is validated on synthetic data only, and that validation is partly circular** — the
synthetic noise is generated from the same model the thresholds use. The real test is a
60s `empty-wall` recording on the actual rig. If ghosts do not cluster at the far end
there, the model is wrong and should be reconsidered rather than retuned. Fall back with
`threshold_mode: scalar`.

At short range every pixel floors at `t_min_floor`, so a close-mounted rig behaves almost
identically to scalar. The feature only differs where it matters.

## The two knobs that matter

Everything else is secondary. Both live in `config.yaml` under `touch:`.

- **`t_min_mm`** (default 8) — the floor. Below it is sensor noise and the surface itself.
  Raise it to kill ghosts; raise it too far and light contacts stop registering.
- **`t_max_mm`** (default 35) — the ceiling. Above it is a hovering hand or a body.
  Raise it if touches drop mid-press; raise it too far and hovering starts registering.

Different surfaces genuinely need different bands. Smooth drywall and textured concrete
are not the same problem. Retuning is a 30-second config edit, by design — that is not a
workaround, it's the intended workflow.

Set `t_min_mm` from evidence, not taste: run the plane calibration and read the reported
**RMS**. `t_min_mm` must clear it with margin. RMS 3mm → 8mm is fine. RMS 7mm → you need
~15mm, or better, move the camera closer.

## Symptom → knob

| Symptom | First check | Then |
|---|---|---|
| Ghost touches on an empty surface | Is the plane model stale? Recalibrate with `[p]` | Raise `t_min_mm`; raise `confirm_frames` |
| Ghosts only near the frame edge | `reject_border` off, or ROI too generous | Enable `reject_border`; redraw ROI with `[r]` |
| Ghosts in one fixed spot | A hole being filled, or a surface defect | Check the `[v]` height view there; tighten the ROI |
| Touch drops out mid-stroke | Temporal filter actually on? | Raise `t_max_mm` slightly; raise `coast_ms` |
| Touch never registers | Contact height below `t_min_mm` | Lower `t_min_mm` toward RMS; check camera distance |
| Blob detected but wrong size | `area_min_px`/`area_max_px` scaled for a different distance | Read the px count in the debug overlay and set the window around it |
| Palm registers as a touch | `area_max_px` too high | Lower it; the overlay shows the actual area |
| Position offset from the fingertip | Provisional vs calibrated mapping | See `geometry.md`; provisional is only as good as the clicked ROI |
| Jittery position at rest | One-Euro `min_cutoff` too high | Lower `one_euro.min_cutoff` (more smoothing when still) |
| Position lags during fast drags | One-Euro `beta` too low | Raise `one_euro.beta` (cutoff rises faster with speed) |
| IDs swap when fingers cross | `match_px` too large for the finger spacing | Lower `match_px`; check blobs are resolving separately |
| A stroke breaks into several IDs | Coast too short, or `match_px` too small | Raise `coast_ms`; raise `match_px`/`recover_px` |
| Contacts linger after lifting | `coast_ms` too long | Lower `coast_ms` (costs occlusion tolerance) |

Areas are quoted at 848×480 and **scale with camera distance** — a fingertip at 1m covers
roughly four times the pixels it does at 2m. Always re-check the area window after moving
the camera. The debug overlay prints each blob's actual area next to it, so read the
number rather than guessing.

## Calibration procedures

**Guided (`[g]`, or `start_calibration` over MCP)** — the one to prefer. Runs plane fit →
idle check → four touched corners, with pass/fail at each step. `[c]` runs just the corner
capture when the plane is still good. Corners are captured **by touch**, which is more
accurate than mouse-clicking them in an oblique depth image; see
`references/mcp-and-control.md`.

**Plane only** (`[p]`, ~30 frames, about a second):
1. Clear the surface completely — no hands, no props.
2. Press `[p]`. The overlay counts frames; keep clear until it finishes.
3. Read the reported RMS and coverage. Want RMS <8mm and coverage >70%.
4. Saved to `calib/surface.npz`, auto-loaded next start.

Depends only on camera pose. Re-run whenever the camera moves.

**ROI by mouse** (`[r]`): click corners in the depth image, `[enter]` to accept,
right-click or `[backspace]` to undo, `[esc]` to cancel. Masks off the floor, ceiling, and
people beside the wall — everything outside is ignored entirely. **Use exactly 4 corners**
where you can: that also yields the provisional mapping. Prefer `[c]` unless you need more
than four corners to mask an irregular region.

**Homography** (`[h]`): not built yet — arrives with the projector milestone. Touch each
of K projected crosshairs; median of ~0.5s of contact per point; K=6–9. Warn above 0.01
normalized reprojection error.

## Debug view

`[v]` toggles depth ↔ height. **The height view is the tuning view**: the surface is
near-black, the touch band is a hot ramp, and hovering hands are cool and dim. What the
thresholds are cutting is directly visible rather than inferred.

`[m]` toggles the mask overlay. `[s]` saves a frame bundle (depth + `D_surf` + candidates)
to `debug_dumps/` for offline analysis. `[q]` quits.

## Acceptance tests

| # | Milestone | Passes when |
|---|---|---|
| M0 | Mock pipeline | Recorded frames replay through detection; unit tests green |
| M1 | Live plane calib | RMS <8mm on a real wall; recalibration in <60s |
| M2 | Detection | 5+ simultaneous touches; **no ghosts over 60s idle**; no dropouts during slow strokes |
| M3 | Tracking | IDs stable through crossing fingers; coasting survives 150ms occlusion |
| M4 | Homography + demo | Reprojection <1cm; the drawn line lands under the finger across the whole wall |
| M5 | Field drill | Unpack → aimed → plane → homography → painting in **<10 min**, twice, on an unfamiliar wall |
| M6 | Latency | Camera capture → WS emit **<45ms** measured; feel-test with the paint app |

M2's ghost test is automated: record 60s of empty wall as `recordings/empty-wall` and
`tests/test_pipeline.py::test_no_ghosts_on_the_real_empty_wall` asserts zero detections
across every frame. It skips until that recording exists.

## The recording corpus

Record these once at the wall; they become the regression fixtures.

| Name | Contents | Guards |
|---|---|---|
| `empty-wall` | 60s, nothing touching | Ghosts |
| `single-finger` | One fingertip, slow strokes | Dropouts, position accuracy |
| `five-fingers` | Full hand, simultaneous | Multi-touch, area window |
| `hover-vs-touch` | Approach, hover, land, lift | Sets `t_min_mm`/`t_max_mm` honestly |
| `occlusion` | Hand passing over hand | Tracker coasting (M3) |

## Field drill order

Aim the camera → plane calibration `[p]` → ROI `[r]` → homography `[h]` → tune the band
against the actual surface. Target under 10 minutes on a wall you've never seen. Practise
it before it matters.
