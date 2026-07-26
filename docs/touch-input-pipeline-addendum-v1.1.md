# Touch Input Pipeline — Addendum v1.1

*Deltas and additions to* **Touch Input Pipeline — Technical Spec (v1.0)**. *Everything here post-dates the original spec. Read v1.0 first; this document assumes the repo already exists and describes what to add, change, or design around.*

**Audience:** the code agent building/extending `touchwall`.
**Nothing here invalidates v1.0.** The pipeline stages, data contracts, and outputs stand. This adds (1) a quantitative performance model to test against, (2) a measurement tool, (3) a refined multi-camera plan, and (4) a second rig configuration that requires one new surface-model implementation.

---

## 1. Expected performance — use this as the test oracle

An error budget was derived analytically for the D456 at 848×480, 87° HFOV, top-center mount, ~3×2m wall (touch ranges ≈1.0m at top to ≈2.8m at bottom corners). These are **predictions, not measurements** — the point of §2 is to falsify them. But they define what "working correctly" looks like, and code should not be tuned to beat numbers the physics forbids.

**Per-source terms:**

| Source | Magnitude | Notes for implementation |
|---|---|---|
| Angular pixel footprint | 1.79 mrad/px → 1.8mm @1m, 3.6mm @2m, 5.0mm @2.8m | Blob centroid over 50–150 px gives ~0.3px localization → contributes only 1–2mm |
| Stereo depth noise σ_z | ~2mm @1m, ~7.5mm @2m, ~15mm @2.8m (roughly halved by temporal filter) | Does **not** translate the touch point laterally; it flickers the in-band mask edges → 1–3mm centroid jitter |
| Grazing-angle smear | 2–4mm bias, worst at bottom of wall | This is what the closest-quartile centroid exists to suppress |
| Plane + homography residual | 3–6mm, spatially varying | Calibrated with human touches, so it partially absorbs the finger term below |
| Human finger contact patch / pose | 5–10mm | **Dominant accuracy term.** The sensor out-resolves the finger |

**Predicted totals (mid-wall, ~2m):** jitter σ ≈ **2–4mm** raw, **1–3mm** after One-Euro. Absolute placement bias ≈ **7–12mm**. Bottom corners degrade to ≈4–6mm jitter, 10–20mm bias. Top-center is the sweet spot and beats all of this.

**Headline prediction, stated falsifiably:** static jitter σ ≈ 2–4mm; absolute accuracy in the **1cm class**, ~2cm worst corner. That is comfortably inside what painting and ≥3–4cm UI targets require.

### 1.1 The actionable consequence: thresholds should vary with range

At 2.8m the depth noise (~15mm raw, ~7mm filtered) **approaches the 8mm `t_min` touch threshold**. A single global `t_min` is therefore either too loose at the top of the wall or too tight at the bottom. Expect ghost touches to be a bottom-corner phenomenon specifically, and expect any fix that raises `t_min` globally to cost sensitivity where the wall is closest.

**Add: range-aware thresholding.** `D_surf[u,v]` is already known per pixel at calibration time, so precompute a per-pixel threshold field instead of a scalar:

```
T_min[u,v] = clamp(k_noise * sigma_z(D_surf[u,v]), t_min_floor, t_min_ceiling)
sigma_z(z) ≈ z² * subpixel_err / (focal_px * baseline_m)     # ≈ 0.08px, 447px, 0.095m for D455-class
```

Config: `touch.threshold_mode: scalar | range_aware`, `k_noise` (start at 2.5), `t_min_floor: 6`, `t_min_ceiling: 20`. Default to `range_aware` once validated. Same treatment optionally for `area_min_px`, which should scale as 1/z².

This is a ~20-line change that makes the far corners usable and is directly derived from the noise model above.

---

## 2. `tools/measure.py` — accuracy & precision characterization (milestone M4.5)

New tool, sits between M4 (homography + paint demo) and M5 (field drill). Purpose: measure what the rig actually does, produce artifacts we can compare against §1, and give a repeatable regression test for future changes (new filters, second camera, membrane rig).

Runs as a client of the touch server (WebSocket), plus a fullscreen window on the projector output for targets. Writes raw samples to CSV and a summary report + plots to `measurements/<timestamp>/`.

**Test 1 — Static jitter.** Project a marker at 5 positions (4 corners inset ~10%, center). Operator holds a still touch for 10s each. Log all samples. Report per-position: σx, σy, σ_radial, and the same with filtering disabled (`--raw`) to isolate the One-Euro contribution.

**Test 2 — Accuracy field.** Project a **5×5 crosshair grid using points not used for homography calibration** (this is essential — reusing calibration points measures the fit, not the system). Operator touches each; take the median over ~0.5s of contact. Record bias vector = (reported − true). Output a **quiver plot and a magnitude heatmap over the wall**. This single image immediately shows whether corners degrade as predicted, and whether residual bias is structured (calibration error — correctable) or random (finger/noise — not).

**Test 3 — Line trace (precision in motion).** Operator traces a physically taped straightedge (horizontal, vertical, and one diagonal). Fit a line to the reported points; report perpendicular deviation RMS + 95th percentile, and **lag**: cross-correlate reported position against a constant-velocity model to estimate the filter's effective delay in ms. This is the test that exposes One-Euro tuning; jitter tests alone will happily reward over-smoothing.

**Test 4 — Human variation.** Repeat Test 2 with a second and third person's hands. Report the spread of per-point bias across operators. This isolates the finger-pose term, which §1 predicts is dominant — if inter-operator spread is small, our estimate was wrong and the calibration/geometry terms matter more than expected.

**Report format:** per wall region (3×3 grid), emit σ, mean |bias|, 95th-percentile |bias|, plus a single-page summary comparing **measured vs. predicted** from §1. Deviations are informative and should be logged, not tuned away: jitter worse than predicted → depth filtering or threshold; bias worse but jitter fine → calibration or finger pose; both fine but line-trace bad → filter lag.

**Acceptance:** the tool runs end-to-end unattended except for the human touching things, and produces the same artifacts on a re-run for regression comparison.

---

## 3. Second camera, same side (refinement of v1.0 §7)

Confirmed as the straightforward path: both cameras top-of-wall, each aimed to cover roughly half, independent full pipelines (own plane fit, own homography), merged in normalized projector space.

**Value:** primarily coverage and occlusion redundancy. Accuracy improves mainly because each camera now works at **shorter range** — halving the max range roughly quarters the depth noise, which is a large win for the previously-worst corners. In the overlap region, averaging two independent estimates reduces jitter by ~√2.

**`merge.py` implementation notes:**
- Match touches across cameras within ~30mm in wall space (in normalized units, so scale by wall dimensions from config).
- **Weight by inverse variance, not equally:** `w_i ∝ 1/σ_z²(range_i)`, i.e. the camera that is closer to that touch dominates. Ranges are known per-touch from `D_surf`.
- ID reconciliation: maintain a merged-ID table; a merged track keeps its ID when one camera drops it (this is free occlusion recovery and strictly better than single-camera coasting).
- Emit only merged touches downstream; keep per-camera streams available on a debug port.
- Overlap seam is where bugs will live — `measure.py` Test 2 across the seam is the acceptance test.

---

## 4. Second rig configuration: the **membrane rig** (rear-fabric sensing)

A genuinely different sensing modality, evaluated and considered promising enough to design for. **Not the primary product** — the front rigid-wall rig stays primary because it works on any venue's existing wall — but the software should not be structurally hostile to it.

**Concept:** stretch fabric (spandex/scrim) under tension on a frame; depth camera **behind** the screen viewing it face-on; rear projection. A touch is a **physical deformation** — the finger dents the membrane toward the camera. The finger never crosses the surface; it displaces it.

### 4.1 Why it's attractive

- **Face-on geometry:** camera views the surface perpendicular rather than raking along it. Grazing smear term → ~0. Pixel footprint uniform across the whole surface. Shorter, more uniform range.
- **Occlusion is structurally impossible:** all bodies are on the far side of an opaque membrane. The camera sees clean surface, always, regardless of crowd size.
- **No hover ambiguity:** no press means no dent means no touch. The ghost-touch class of bugs largely disappears; `t_min` can be set on physical deformation, not sensor noise.
- **Pressure for free:** dent depth *is* pressure. This is a real expressive axis the rigid wall cannot provide.
- **Homography is nearly affine** in face-on view; calibration is better conditioned.

### 4.2 Costs and hard problems (software must handle #2 and #3)

1. **Logistics:** requires a frame, rear clearance, and rear projection. Changes the product's venue story.
2. **Bass-driven membrane motion.** At a rave, the subwoofers will make the entire membrane breathe. The reference surface is no longer static — a fixed `D_surf` will produce whole-screen false touches on every kick drum. **This is the central engineering problem of the rig.**
3. **Ringing.** The fabric oscillates locally after release, and drags with friction under slow strokes.
4. **Material check:** some fabrics transmit IR — verify the membrane is IR-opaque, or the camera will see people through it. Stereo needs texture; the D456's IR pattern projector supplies it on plain fabric. Position the camera off-axis from the rear projector to avoid its hotspot.

### 4.3 The key algorithmic idea: spatial high-pass, not just temporal

Bass breathing and finger dents are separable **by spatial frequency, not by time.** Membrane resonance modes are low-spatial-frequency (whole-screen or half-screen bulges); a fingertip dent is high-spatial-frequency (a few cm wide). So:

```
height   = D_surf - depth                     # as in v1.0
baseline = heavy_gaussian_blur(height, sigma ≈ 15–25cm in surface units)
signal   = height - baseline                  # spatial high-pass
mask     = signal > T_dent
```

The blur must be wide relative to a finger and narrow relative to a membrane mode. This removes global breathing **every frame, with zero temporal lag** — which matters, because a temporal-adaptive background would also absorb a stationary held touch and would lag a bass transient by exactly the window length.

Add a **secondary slow temporal adaptation** (running median over ~2–5s) for tension drift and sag, with live-track neighborhoods **masked out of the update** so held touches don't dissolve into the background.

**Detection changes for dents.** A dent is a smooth bump, not a hard-edged finger blob, so the v1.0 closest-quartile centroid is the wrong estimator. Use instead:
- Gaussian-smooth `signal`, find local maxima above `T_dent`, non-max-suppress within ~2cm.
- **Sub-pixel refine by fitting a parabola** to the 3×3 (or 5×5) neighborhood of each peak. This averages over many pixels of a smooth analytic shape and should give localization well below the pixel footprint — predict **sub-3mm jitter**, likely better than the front rig.
- `pressure = clamp(peak_height / dent_full_scale)`, where `dent_full_scale` is per-fabric and set during calibration (operator presses "hard" a few times). Tension varies per install, so this must be calibrated, not hardcoded.
- Ringing suppression: hysteresis (`T_dent_on` > `T_dent_off`) plus a short refractory period (~150ms) on the released location. The spatial high-pass already removes most ring energy, since ringing modes are low-spatial-frequency.

**Tradeoff to note:** the membrane rig **cannot see hover, hands, wands, or bodies** — it sees only the surface. Those tiers require the front-facing camera. The two rigs compose: rear camera does touch + pressure, front rig does everything else, both feed the same `merge.py`.

---

## 5. Structural recommendations for the repo

These keep both rigs (and future surfaces) in one codebase without forking:

1. **Make `SurfaceModel` an interface**, not a function. Implementations: `PlaneSurface` (v1.0 default), `SnapshotSurface` (v1.0 fallback), `MembraneSurface` (§4 — dynamic, spatial high-pass, exposes `pressure_scale`). Each provides `height_field(depth_frame) -> np.ndarray` and owns its own calibration/persistence. `detection.py` consumes a height field and should not know which model produced it.
2. **Make `TouchDetector` pluggable** alongside it: `QuartileBlobDetector` (rigid) and `PeakDentDetector` (membrane). Same `TouchCandidate` output contract.
3. **Promote `pressure` to a first-class field** end-to-end (it's already optional in the v1.0 dataclass and in the WS JSON). Front rig can fill it from proximity within the band; membrane rig fills it properly. TUIO 2Dcur has no pressure field — put it in the WS JSON, and consider a TUIO 2Dblb or custom OSC address if a client needs it.
4. **Introduce rig profiles in config:** `rig: front_rigid | membrane_rear | dual`, selecting surface model, detector, and default parameter set. Field tuning stays a config edit, per v1.0's design goal.
5. **Keep the mock-camera path working** for all of the above — synthetic dent fields (Gaussian bumps + a low-frequency sinusoidal "bass" term) let the membrane detector be developed and unit-tested **before any fabric exists**. Do this: it's the cheapest possible validation of §4.3.

---

## 6. Milestone updates

| # | Milestone | Acceptance |
|---|---|---|
| M4.5 | `tools/measure.py` + first characterization run | Reports produced; measured vs. predicted (§1) written up; range-aware thresholding validated or rejected on evidence |
| M7 | `merge.py` + second camera | Seam-crossing strokes show no ID breaks or position discontinuity in a Test-2 sweep |
| M8 | Membrane detector on synthetic data | `PeakDentDetector` + spatial high-pass recovers dents at <3mm error with a simulated bass mode of ±20mm at 40–80Hz spatial-mode scale |
| M9 | Membrane rig on real fabric | Touch works with subs at performance volume; pressure axis calibrated and stable over 30 min |
