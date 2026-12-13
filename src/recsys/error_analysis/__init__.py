"""Targeted diagnostics and fixed-candidate feature ablations."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
