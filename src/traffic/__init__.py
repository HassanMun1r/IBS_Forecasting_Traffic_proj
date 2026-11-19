"""Shared, group-agreed code for the GB road-collision forecasting project.

Every member's notebook imports this package, so all models are trained on the same series, evaluated on the same
rolling origins and scored with the same metrics. That is the "group-agreed validation and evaluation strategy" in code.
"""
import os
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent.parent)
# Parallel backtests run in fresh worker processes (joblib/loky). Exporting the source directory lets those workers
# import this package too.
if _SRC not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_SRC, os.environ.get("PYTHONPATH", "")) if p)
