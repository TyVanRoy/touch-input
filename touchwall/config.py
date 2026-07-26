"""Configuration loading.

Every default here matches the values in config.yaml and the spec, so the pipeline runs
correctly with no config file at all. That matters in the field: a corrupted or missing
yaml degrades to sane behaviour rather than a stack trace.
"""

from __future__ import annotations

from dataclasses import MISSING, Field, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"
CALIB_DIR = REPO_ROOT / "calib"
RECORDINGS_DIR = REPO_ROOT / "recordings"


@dataclass
class DecimationConfig:
    enabled: bool = False
    magnitude: int = 2


@dataclass
class SpatialConfig:
    enabled: bool = True
    alpha: float = 0.5
    delta: int = 20
    magnitude: int = 2


@dataclass
class TemporalConfig:
    enabled: bool = True
    alpha: float = 0.4
    delta: int = 20
    persistence: int = 3


@dataclass
class HoleFillingConfig:
    enabled: bool = True
    mode: int = 1


@dataclass
class FiltersConfig:
    decimation: DecimationConfig = field(default_factory=DecimationConfig)
    disparity_domain: bool = True
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    hole_filling: HoleFillingConfig = field(default_factory=HoleFillingConfig)


@dataclass
class CameraConfig:
    width: int = 848
    height: int = 480
    fps: int = 30
    filters: FiltersConfig = field(default_factory=FiltersConfig)


@dataclass
class RansacConfig:
    threshold_mm: float = 8.0
    iterations: int = 200
    sample_size: int = 5000


@dataclass
class SurfaceConfig:
    model: str = "plane"  # plane | snapshot
    calib_frames: int = 30
    ransac: RansacConfig = field(default_factory=RansacConfig)
    min_coverage: float = 0.70
    roi: list[list[int]] | None = None


@dataclass
class HoverBandConfig:
    enabled: bool = False
    min_mm: float = 35.0
    max_mm: float = 120.0


@dataclass
class RangeAwareConfig:
    """Per-pixel thresholds derived from the depth-noise model.

    Stereo depth noise grows as z^2, so on an obliquely-viewed wall the far corners are
    several times noisier than the near edge. A single scalar t_min is therefore either
    too loose near or too tight far. See addendum section 1.1.
    """

    k_noise: float = 2.5          # threshold at this many sigma above the noise floor
    t_min_floor: float = 6.0      # never go below this, however clean the near field is
    t_min_ceiling: float = 20.0   # never go above this, or the far band closes up
    subpixel_err_px: float = 0.08  # stereo matching precision, D4xx-class
    temporal_gain: float = 0.5    # empirical noise reduction from the temporal filter
    assumed_baseline_m: float = 0.095  # used only when the device does not report one
    scale_area: bool = True       # scale the area window as 1/z^2 as well
    area_ref_mm: float = 2000.0   # range the configured area_min/max are quoted at


@dataclass
class TouchConfig:
    t_min_mm: float = 8.0
    t_max_mm: float = 35.0
    area_min_px: int = 40
    area_max_px: int = 1500
    confirm_frames: int = 2
    reject_border: bool = True
    # range_aware by default: on synthetic data with the real rig's geometry, a scalar
    # threshold issues 211 track IDs for 5 fingers. See the note in config.yaml, including
    # why that comparison is not yet a validation of the underlying physics.
    threshold_mode: str = "range_aware"  # scalar | range_aware
    range_aware: RangeAwareConfig = field(default_factory=RangeAwareConfig)
    hover_band: HoverBandConfig = field(default_factory=HoverBandConfig)


@dataclass
class OneEuroConfig:
    min_cutoff: float = 1.0
    # 0.05 rather than the spec's 0.007: measured lag at 0.007 is ~8px on a slow stroke,
    # about 29mm at 2m, for jitter the finger's own contact patch already swamps.
    # See the table in config.yaml.
    beta: float = 0.05


@dataclass
class TrackerConfig:
    match_px: float = 40.0
    coast_ms: float = 200.0
    recover_px: float = 60.0
    coast_extrapolate: bool = False
    one_euro: OneEuroConfig = field(default_factory=OneEuroConfig)


@dataclass
class MembraneConfig:
    """The rear-fabric rig. See touchwall/membrane.py and addendum section 4."""

    # Spatial high-pass width. Must be wide relative to a finger and narrow relative to a
    # membrane resonance mode -- that separation is the whole basis of the rig.
    #
    # The addendum suggests 150-250mm; measured against a 20mm mode of ~1.9m wavelength
    # with a 25mm finger dent, that is about twice too wide. Interior residual by sigma:
    #
    #   sigma   residual of a 20mm mode   dent retained
    #    36mm            0.4 mm               71 %
    #    72mm            1.4 mm               90 %
    #    90mm            2.0 mm               92 %      <- default
    #   200mm            8.4 mm               98 %      <- addendum's suggestion
    #
    # Below ~70mm the blur starts eating the finger; above ~120mm the bass leaks through.
    # Retune per fabric: the right value depends on the mode wavelength, which depends on
    # the frame size and tension.
    baseline_sigma_mm: float = 90.0

    # The baseline is unreliable within a blur radius of the frame edge, where the blur
    # sees reflected data instead of membrane. Distrust that margin rather than raising
    # the dent threshold everywhere to cover it.
    edge_margin_sigmas: float = 1.5
    smooth_px: float = 2.0

    # Hysteresis: a dent must reach t_dent_on to register and fall below t_dent_off to
    # release, which suppresses the fabric's ringing after a finger lifts.
    #
    # t_dent_on must clear the sensor noise floor with margin, exactly as t_min does on
    # the rigid rig -- the spatial high-pass removes the membrane's motion but passes
    # per-pixel stereo noise straight through. Measured at 1.5m with sd 2.3mm noise:
    #
    #   t_dent_on   false dents per 30 idle frames
    #     4 mm            1389        <- 1.8 sigma. The addendum's implied figure.
    #     6 mm              10
    #     8 mm               0        <- ~3.5 sigma, default
    #
    # Scale it with range if the camera sits further back; noise grows as z^2.
    t_dent_on_mm: float = 8.0
    t_dent_off_mm: float = 5.0
    nms_radius_px: int = 12
    min_area_px: int = 20
    reject_border: bool = True
    dent_full_scale_mm: float = 25.0  # per-fabric; calibrate, never assume


@dataclass
class OutputsConfig:
    tuio_port: int = 3333
    ws_port: int = 8765


@dataclass
class UIConfig:
    mode: str = "controller"  # controller | projector | combined
    projector_display: int = 1
    show_mask: bool = True
    colormap: str = "jet"


@dataclass
class Config:
    # Which physical rig this config describes. Selects the surface model and detector;
    # everything downstream of the height field is identical either way.
    #   front_rigid   camera in front of a rigid wall, touch is an object in the band
    #   membrane_rear camera behind tensioned fabric, touch is a deformation
    rig: str = "front_rigid"

    camera: CameraConfig = field(default_factory=CameraConfig)
    surface: SurfaceConfig = field(default_factory=SurfaceConfig)
    touch: TouchConfig = field(default_factory=TouchConfig)
    membrane: MembraneConfig = field(default_factory=MembraneConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Config":
        path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return _build(cls, data)


def _build(cls: type, data: Any) -> Any:
    """Recursively construct a dataclass from nested dicts.

    Unknown keys are ignored rather than fatal: an old config against new code should
    still start, just without the new features.
    """
    if not isinstance(data, dict):
        return cls()

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        nested = _nested_dataclass(f)
        kwargs[f.name] = _build(nested, data[f.name]) if nested else data[f.name]
    return cls(**kwargs)


def _nested_dataclass(f: Field) -> type | None:
    """The dataclass type of a field, or None if it is a plain value.

    Read off the default_factory rather than the annotation, because `from __future__
    import annotations` turns f.type into a string.
    """
    if f.default_factory is MISSING:
        return None
    candidate = f.default_factory()
    return type(candidate) if is_dataclass(candidate) else None
