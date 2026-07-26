# The membrane rig

Rear-fabric sensing: tensioned fabric on a frame, depth camera **behind** it viewing
face-on, rear projection. A touch is a deformation — the finger dents the membrane toward
the camera and never crosses the surface.

Implemented in `touchwall/membrane.py`. Selected with `rig: membrane_rear`. Specified in
`docs/touch-input-pipeline-addendum-v1.1.md` §4.

**No fabric has ever been stretched.** Everything below is validated against simulation.
Treat the numbers as plausible, not measured.

## Why it is worth having

Not the primary product — the front rigid rig works on any venue's existing wall — but the
geometry is strictly better where it applies:

- **Face-on**, so the grazing-angle smear term vanishes and the pixel footprint is uniform
  across the whole surface. Range is short and constant.
- **Occlusion is structurally impossible.** Every body is behind an opaque membrane, so the
  camera sees clean surface regardless of crowd size.
- **No hover ambiguity.** No press means no dent means no touch. The whole ghost-touch
  class largely disappears.
- **Pressure for free.** Dent depth *is* pressure — a real expressive axis the rigid wall
  cannot provide.

And what it cannot do: it sees only the surface. No hover, no hands, no bodies, no wands.
Those tiers need the front rig, and the two compose through a future `merge.py`.

## The central idea: spatial, not temporal

At a rave the subwoofers make the whole membrane breathe. A fixed reference surface would
report a whole-screen touch on every kick drum. This is *the* engineering problem of the rig.

Breathing and dents separate by **spatial frequency, not time**. Membrane resonance modes
are low spatial frequency — whole-screen or half-screen bulges, metres across. A fingertip
dent is high spatial frequency, centimetres across. So:

```
deformation = rest_depth - depth          # positive = dented toward the camera
baseline    = heavy_blur(deformation)     # the membrane's current global shape
signal      = deformation - baseline      # spatial high-pass
```

**Why not a temporal background model.** Two fatal problems: it would lag a bass transient
by its whole window length, and it would slowly absorb a stationary held touch until the
contact dissolved under the finger. The spatial version has zero temporal lag by
construction — `test_high_pass_has_no_temporal_lag` and
`test_a_held_touch_does_not_dissolve` pin both properties.

## Tuning

### `baseline_sigma_mm` — the separation width

Must be wide relative to a finger and narrow relative to a membrane mode. Measured against
a 20mm mode of ~1.9m wavelength with a 25mm finger dent:

| sigma | residual of a 20mm mode | dent retained |
|---|---|---|
| 36mm | 0.4mm | 71% |
| 72mm | 1.4mm | 90% |
| **90mm** | **2.0mm** | **92%** ← default |
| 200mm | 8.4mm | 98% |

**The addendum's suggested 150–250mm is about twice too wide.** Below ~70mm the blur starts
eating the finger; above ~120mm the bass leaks through. Retune per fabric — the right value
depends on the mode wavelength, which depends on frame size and tension.

### `t_dent_on_mm` — must clear the sensor noise floor

The spatial high-pass removes membrane motion but passes per-pixel stereo noise straight
through, so this needs the same treatment as `t_min_mm` on the rigid rig. At 1.5m with
2.3mm noise:

| `t_dent_on` | false dents per 30 idle frames |
|---|---|
| 4mm | **1389** ← 1.8 sigma, the addendum's implied figure |
| 6mm | 10 |
| **8mm** | **0** ← ~3.5 sigma, default |

Noise grows as z², so scale this if the camera sits further back. **This is not yet
range-aware and should be** — see the README's next-session list.

### Other parameters

- `edge_margin_sigmas` (1.5) — how much of the frame edge to distrust. The blur sees
  reflected data near the boundary, where residual measured ~2.5× the interior. On a real
  rig that margin is where the fabric meets the frame.
- `t_dent_off_mm` — hysteresis for release. Together with a short refractory period this is
  what suppresses the fabric's ringing after a finger lifts. The spatial high-pass already
  removes most ring energy, since ringing modes are low spatial frequency.
- `nms_radius_px` — minimum separation between two distinct dents.
- `dent_full_scale_mm` — pressure 1.0 at this depth. **Per fabric.** Calibrate by having
  the operator press hard a few times; never copy between installs.

## Detection

A dent is a smooth analytic bump, not a hard-edged blob, so the rigid rig's
closest-quartile centroid is the **wrong estimator**. Instead: Gaussian-smooth, threshold,
take local maxima by dilation compare, then refine each peak sub-pixel by fitting a
parabola through three samples per axis. Averaging over the shape rather than thresholding
it is what buys the accuracy.

Measured over 300 randomized trials with a bass mode running: 300/300 found, mean error
**0.91mm**, 95th percentile 1.88mm, against the addendum's 3mm target — and better than the
front rig's predicted 7–12mm bias, as §4.3 expects.

Use `MORPH_RECT` for the NMS dilation, not `MORPH_ELLIPSE`: OpenCV decomposes rectangular
morphology into separable passes, making it ~6× faster at a 12px radius, and the only
difference is marginally wider suppression at the diagonal corners.

## Hardware cautions, before anyone buys fabric

- **Verify the membrane is IR-opaque.** Some fabrics transmit IR, in which case the camera
  sees people through it and the whole premise collapses. Test before committing.
- Stereo needs texture; the D456's projected IR pattern supplies it on plain fabric.
- **Position the camera off-axis from the rear projector** to avoid its hotspot.
- Requires a frame, rear clearance and rear projection — it changes the product's venue
  story, which is why the front rig stays primary.

## Known gaps

1. No slow temporal adaptation for tension drift and sag. When added, live-track
   neighbourhoods must be **masked out of the update**, or held touches will dissolve.
2. `t_dent_on_mm` is a scalar and should be range-aware.
3. A resting palm or forearm is *mid* spatial frequency and may survive a high-pass tuned
   to kill whole-screen modes. Area limits still have to do work.
4. Untested against real fabric, real bass, and real hands.
