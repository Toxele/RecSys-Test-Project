"""Expanded candidate pools and time-ordered selector experiments."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("POLARS_MAX_THREADS", "2")
