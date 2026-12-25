"""FGS1r frozen-model selection for the drivers.

The production model is products/fgs1r_model.npz with ``sse_mode="gp"`` and
the star-selector (SSE) calibration covariance propagated into the normal
points (:func:`picklefgs.science.sse_np_cov`).  Override through the environment:

    PICKLEFGS_SSE_MODE      = trend | interp | smooth | gp   (default gp)
    PICKLEFGS_SSE_PROPAGATE = 1 | 0                          (default 1; gp only)

:func:`tag` is the suffix for cache pickles, '_<label>_<model sha8>', so a
cache can never be reloaded under a different model.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

MODEL = Path(__file__).resolve().parents[2] / "products/fgs1r_model.npz"
PLATE_SHAPE = MODEL.with_name("fgs1r_plate_shape.json")  #: scripts/plate_shape.py
VETTING = MODEL.with_name("reference_vetting.json")  #: scripts/vet_references.py
MODES = ("trend", "interp", "smooth", "gp")
DEFAULT_MODE = "gp"


def sse_mode() -> str:
    m = os.environ.get("PICKLEFGS_SSE_MODE", "").strip().lower() or DEFAULT_MODE
    if m not in MODES:
        raise ValueError(f"PICKLEFGS_SSE_MODE must be one of {MODES}, got {m!r}")
    return m


def path() -> Path:
    return MODEL


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plate_shape_path() -> Path:
    """Scale and shear trend measured with the current model.  They are a gauge of the
    polynomial fit, so a file made for another model is refused."""
    made_for = json.loads(PLATE_SHAPE.read_text())["model_sha256"]
    if made_for != sha256(path()):
        raise ValueError(f"{PLATE_SHAPE.name} belongs to another model: run scripts/plate_shape.py")
    return PLATE_SHAPE


def propagate() -> bool:
    """SSE covariance propagation switch (gp mode only)."""
    return os.environ.get("PICKLEFGS_SSE_PROPAGATE", "1").strip() not in ("0", "false", "no")


def load(**overrides):
    """Production FrozenModel for the selected mode (plus dataclass overrides)."""
    from picklefgs import science as sc

    overrides.setdefault("sse_mode", sse_mode())
    if overrides["sse_mode"] == "gp":
        overrides.setdefault("sse_propagate", propagate())
    return dataclasses.replace(sc.FrozenModel.load(path()), **overrides)


def label() -> str:
    mode = sse_mode()
    return mode + ("" if mode != "gp" or propagate() else "noprop")


def model_hash() -> str:
    """First 8 hex digits of the model file's SHA-256."""
    return sha256(path())[:8]


def tag() -> str:
    """Cache suffix identifying both the mode and the exact model file."""
    return f"_{label()}_{model_hash()}"


def is_default() -> bool:
    return label() == DEFAULT_MODE
