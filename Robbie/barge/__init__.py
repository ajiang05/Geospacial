"""Mississippi River grain barge freight forecasting (MAIF student quant team).

Pipeline (each stage is its own module; see README.md):

    barge.data      -> point-in-time weekly panel (USDA AMS rates, USGS/USACE stage,
                       NWS forecasts, lock tonnage, export inspections, diesel)
    barge.network   -> min-cost network flow LP of barge capacity -> net_* features
    barge.models    -> make_features + model zoo (baselines, InteractionOLS, BSTS, GBM, ...)
    barge.backtest  -> walk-forward + leave-one-drought-out validation, DM tests
    barge.viz       -> PNG figures + self-contained plotly dashboard

Submodules are imported lazily so ``import barge`` stays cheap (models pulls in
prophet/torch when they are installed).
"""
from __future__ import annotations

import importlib
from typing import Any

__all__ = ["config", "data", "network", "models", "backtest", "viz"]
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:  # PEP 562 lazy submodule access: barge.models, ...
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
