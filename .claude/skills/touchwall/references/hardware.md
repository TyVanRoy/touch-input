# Hardware: RealSense D400-series depth

Target unit is a **D456** (D455-class: ~95mm stereo baseline, IP65 housing). Everything
here applies to D455/D435 too, with the caveat that a shorter baseline means worse depth
at range.

## How the depth actually works

Active stereo. Two IR imagers plus an IR pattern projector; depth comes from matching the
pattern between the two views. Consequences that matter:

- **Depth error grows with the square of distance.** Roughly `err ∝ Z²/(baseline · focal)`.
  At 1m a D455 is accurate to a couple of millimetres; at 3m it's centimetres. Since the
  touch band is only 27mm wide, **camera distance is the dominant accuracy lever** — a rig
  that works at 1.5m may be untunable at 4m. Mount close if you can.
- **It needs texture to match.** The projected IR pattern usually supplies it, but a very
  dark matte or IR-absorbing surface swallows the pattern and returns holes.
- **Visible-light projectors are invisible to it.** Stereo IR doesn't see the projected
  image, which is why projection onto the touch surface works at all. *Do* verify a lamp
  projector isn't emitting IR at close range — check depth noise with the projector on
  and off.
- **Sunlight washes out the pattern.** Direct sun degrades depth badly. Night events are
  fine; daytime outdoors needs shade over the wall. Test, don't assume.

## Streaming

Depth-only, 848×480 @ 30fps. This is the native/optimal mode for D455-class hardware;
640×480 is an acceptable fallback. RGB is off by default — touch doesn't need it and it
costs USB bandwidth.

**USB link speed is the number one silent failure.** A D4xx on a USB 2.1 link still
streams — just at a fraction of the bandwidth — and the resulting frame drops get
misdiagnosed as pipeline slowness for hours. `tools/first_light.py` prints the negotiated
`usb_type_descriptor` and warns loudly if it isn't 3.x. Use the active cable that shipped
with the camera, straight into the machine, no hubs.

**Depth scale is per-device.** `depth_sensor.get_depth_scale()` returns metres per unit
(usually 0.001, i.e. 1mm). A preset can change it. Never hardcode it — `capture.py` reads
it at start and recordings store it in `meta.json`.

**So is the stereo baseline.** `rs.option.stereo_baseline` reports it in millimetres, and
`capture.py` stores it on `Intrinsics.baseline_m`. Range-aware thresholding needs it, since
depth noise goes as `z² / (fx · baseline)`. It differs across D4xx models, so a hardcoded
constant would skew the noise estimate everywhere — the same class of mistake as assuming
the depth scale. Recordings persist it; ones made before this existed fall back to
`touch.range_aware.assumed_baseline_m`.

## The post-processing chain

Order matters. `capture.py::_build_filters` implements:

```
decimation (off) → depth→disparity → spatial → temporal → disparity→depth → hole filling
```

- **Temporal is the one that matters.** Raw stereo depth jitters several millimetres
  frame to frame. Without temporal filtering a stationary fingertip flickers in and out
  of the touch band and every contact strobes. `alpha=0.4, delta=20, persistence=3`.
  If touches are unstable, check this filter is actually on before touching thresholds.
- **The disparity wrap** (`filters.disparity_domain`) runs spatial and temporal smoothing
  in disparity space, where stereo error is linear, then converts back. This is Intel's
  recommended order and behaves better at depth discontinuities — i.e. at the edges of
  fingers. The spec lists the simpler depth-domain order; set the flag false to compare.
- **Decimation is off** by default. It reduces resolution, costing detail at fingertip
  scale, *and* it changes the intrinsics. If you ever enable it, intrinsics must be read
  from the processed frame profile — `capture.py::_prime` already does this.
- **Hole filling (mode 1)** fills small gaps from a neighbour. Useful, but be aware it
  invents data: a filled hole can look like surface where there is none.

Filters carry state. The first several frames after `pipeline.start()` are not
representative — `WARMUP_FRAMES = 10` are discarded before intrinsics are read or
calibration begins.

## Failure signatures

| What you see | Cause | Fix |
|---|---|---|
| `0 device(s)` | Not plugged in, or dead cable | Blue/SS port, active cable, no hub, replug |
| USB 2.1 in first_light | Cable or port | Different port; the shipped active cable |
| ~15fps when 30 requested | Bandwidth (usually USB 2) | Same as above; or drop to 640×480 |
| Large black regions in depth | Dark/IR-absorbing material, or sunlight | Test the actual wall material; shade it |
| Coverage <60% on a flat wall | Too far away, or aimed past the surface | Move closer; re-aim; draw an ROI |
| Depth present but very noisy | Temporal filter off, or too far | Re-enable filters; reduce distance |
| Camera vanishes mid-session | Cable strain, power | `RealSenseCamera` auto-reconnects and logs; fix the mount |

## Membrane rig, before buying fabric

If the rear-fabric rig is ever built, two hardware checks come first:

- **Verify the membrane is IR-opaque.** Some fabrics transmit IR, in which case the camera
  sees people through it and the rig's central advantage — structurally impossible
  occlusion — evaporates. Test before committing to material.
- **Position the camera off-axis from the rear projector** to avoid its hotspot.

Stereo still needs texture, which the D456's projected IR pattern supplies on plain fabric.
See `references/membrane.md`.

## Mounting

A sagging clamp silently ruins the homography — the plane fit too, if it moves enough.
Rigid mount. Glance at the debug view's reprojection between sets. Camera pose changes
invalidate *both* calibrations; projector pose changes invalidate only the homography.
