"""pickle-fgs: open-source reduction pipeline for HST Fine Guidance Sensor astrometry.

Reduces raw HST FGS telemetry to calibrated epoch astrometry with propagated
covariances, ready for downstream orbit fitting. See spec/ for the design library.

The clean-route public API (raw FITS -> reduction -> epoch-astrometry export)
is re-exported below and listed in ``__all__``. Supporting modules
(``lockstate``, ``latcol``, ``driftprobe``, ``walkdown``, ``deadtime``,
``acqdiag``, ``dejitter``, ``viz``) remain importable as submodules
(e.g. ``import picklefgs.viz``); ``viz`` additionally requires matplotlib
(installed via the ``dev`` extra).
"""

from . import (
    crossfilter,
    crossmatch,
    dva,
    export,
    fitdata,
    geometry,
    io,
    refframe,
    science,
)

__all__ = [
    "io",
    "crossfilter",
    "crossmatch",
    "refframe",
    "geometry",
    "dva",
    "fitdata",
    "science",
    "export",
]

__version__ = "0.0.1"
