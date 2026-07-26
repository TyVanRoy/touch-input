# Geometry

Four coordinate systems. Confusing two of them is the cause of most positional bugs.

| Space | Units | Where |
|---|---|---|
| Depth image pixels `(u, v)` | px, origin top-left | `TouchCandidate.cam_xy` |
| Camera 3D `(X, Y, Z)` | mm, Z along the optical axis | plane fitting only |
| Height above surface | mm, positive = toward camera | `DetectionResult.height_mm` |
| Normalized surface | `[0..1]²` | `Touch.surf_xy`, all outputs |

## Deprojection

Pixel + depth → 3D camera-space point:

```
X = (u - ppx) / fx * Z
Y = (v - ppy) / fy * Z
Z = depth
```

Plain pinhole, and **exact for our case**: the D400 depth stream is already rectified, so
its distortion model is `none` and this matches `rs2_deproject_pixel_to_point` identically.
`plane.py::deproject` is the vectorized version — thousands of points at calibration time,
never per-frame.

Intrinsics must come from the **processed** frame profile. Decimation changes resolution
and therefore all four parameters.

## Plane fitting

The plane is `n · X + d = 0` with `n` a unit normal, `d` in millimetres.

**Why RANSAC and not least squares.** During calibration the operator's own body, a
ladder, or a bag will be in frame. Least squares would quietly tilt the plane toward
them; a tilt of a few millimetres across the wall is enough to break an 8mm threshold.
RANSAC's inlier fraction also *tells* you when the surface isn't a plane, which is a
diagnostic worth having.

`plane.py::fit_plane_ransac`:
1. Sample `iterations` random point triplets; each defines a candidate plane via a cross
   product. Degenerate (collinear) triplets are neutralized, not skipped, so the scoring
   stays a single vectorized pass.
2. Score all candidates at once — `(n_points, iterations)` distances. 200 × 5000 is one
   million-element array, cheaper than a Python loop.
3. Take the best by inlier count, then **refit on the whole inlier set by SVD**. The
   winning triplet identifies *which* points belong to the plane; three points are a poor
   estimate of *where* it is.

Both `n` and `-n` describe the same plane, so tests compare `abs(n_found · n_true)`.

**Health metrics.** `rms_mm` is the spread of inliers about the fit — the noise floor
`t_min_mm` has to clear. `coverage` is the inlier fraction. Below 70% means crooked aim,
clutter, or a genuinely non-flat surface. `SurfaceModel.is_healthy()` renders both as one
operator-readable line.

## Ray-plane intersection → `D_surf`

The step that makes runtime detection pure arithmetic. Each pixel defines a ray through
`dir = ((u-ppx)/fx, (v-ppy)/fy, 1)`. Substituting `t·dir` into the plane equation:

```
t = -d / (n · dir)
```

Because `dir_z = 1`, `t` **is** the depth we expect to measure at that pixel. So
`D_surf[v,u] = -d / (n · dir)` — computed once at calibration, over the whole grid.

Two pixels are excluded: `|n · dir| ≈ 0` (ray parallel to the plane — the surface is
edge-on and a numerical wobble swings the depth enormously) and `t ≤ 0` (intersection
behind the camera).

Runtime becomes `height = D_surf - depth`, one subtraction.

## Oblique viewing and the fingertip

The camera views the surface at an angle by construction. A finger therefore images as an
**elongated blob smeared along the view axis** — the tip touches the wall, the rest of the
finger rises away from it and appears further along the blob.

The plain centroid of that shape sits halfway up the finger, not on the contact point. So
`detection.py` takes the centroid of the blob's **closest-to-surface quartile** — the 25%
of pixels with the smallest height. That stays on the tip. Residual bias is absorbed by
the homography, which is calibrated with the same fingers that will use it.

`tests/conftest.py::press_wedge` builds exactly this shape, and
`test_contact_point_sits_on_the_fingertip_not_the_finger` pins the behaviour.

## The homography

A single 3×3 matrix maps depth-image pixels to normalized surface coordinates. **Exact
for our situation by construction** — plane to plane — so no lens model is needed;
least squares over enough correspondences absorbs the residue.

- K=4 minimum (corners, inset ~8%); **K=6–9 recommended** (adds centre and midpoints).
- Report reprojection error; warn above 0.01 normalized (~1cm on a 1m wall).
- Depends on **both** camera and projector pose. Move either → recalibrate. The plane
  depends only on the camera. Hence: aim, then plane, then homography.

**Provisional mapping** (`mapping.py::provisional_from_roi`) exists because the projector
isn't here yet. It maps the four operator-clicked ROI corners to the unit square, which
makes the surface view legible with no projector. It is **not a calibration** — the
corners are clicked by eye in the depth image, so its error is the operator's aim. The UI
labels it as provisional in yellow. Delete the crutch once real homography calibration
lands; do not let its error get blamed on the tracker.

`order_quad` normalizes corner winding (TL, TR, BR, BL) because operators click in
whatever order they like, and inconsistent winding produces a mirrored or rotated surface.

## The membrane rig's geometry, by contrast

Worth knowing even if you never touch that rig, because it isolates which error terms come
from the *oblique view* rather than from depth sensing generally. Viewing the surface
face-on from behind removes the grazing-smear term entirely, makes the pixel footprint
uniform across the whole surface, keeps range short and constant — so `sigma_z` no longer
varies across the frame and range-aware thresholding becomes unnecessary — and leaves the
homography nearly affine, which is much better conditioned to fit.

Predicted localization is correspondingly better: sub-3mm, versus the front rig's 7–12mm
absolute bias. See `references/membrane.md`.
