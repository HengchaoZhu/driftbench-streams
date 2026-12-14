"""Loaders for the real-world benchmarks. They read a local CSV path; nothing is downloaded here.

Prediction time point: t. Only features known at t and labels with index <= t - delay are used. Rows with a
missing feature or label are dropped before the lags are built, so lags count stream steps. Column scaling
uses the warm-up rows only, so no evaluated row (t >= warmup) depends on a label revealed after t - delay;
rows inside the warm-up share the warm-up statistics.
Bike Sharing: `casual` and `registered` sum to the target and are excluded. Lagged targets are the only
dynamic features; they are built from the label series itself so the engine's delay must be >= max lag
for them to be leak-free -> we expose lags as *separate* inputs computed with the configured delay.
"""
from __future__ import annotations

import csv

import numpy as np

from aas.data.synthetic import Stream

BIKE_FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
BIKE_EXCLUDED = {"casual", "registered", "cnt", "instant", "dteday"}


def _read_csv(path: str) -> tuple[list[str], np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    return header, body


def _lagged(y: np.ndarray, lags: list[int], delay: int) -> np.ndarray:
    """Lag features shifted by `delay` so the value used at t is y[t - delay - lag], known at t."""
    cols = []
    for lag in lags:
        shift = delay + lag
        col = np.full(len(y), np.nan)
        col[shift:] = y[:-shift] if shift > 0 else y
        cols.append(col)
    return np.column_stack(cols)


def _assemble(feats: np.ndarray, y: np.ndarray, lags: list[int], delay: int) -> tuple[np.ndarray, np.ndarray]:
    keep = ~np.isnan(feats).any(axis=1) & ~np.isnan(y)  # drop incomplete rows first so that lags count stream steps
    feats, y = feats[keep], y[keep]
    return np.hstack([feats, _lagged(y, list(lags), delay)]), y


def _finish(X: np.ndarray, y: np.ndarray, name: str, delay: int, warmup: int) -> Stream:
    keep = ~np.isnan(X).any(axis=1)  # the leading rows whose lags reach before the start of the series
    X, y = X[keep], y[keep]
    ref = X[:warmup]  # scaling statistics from the warm-up rows only (the lag columns are past labels)
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    X = (X - mu) / np.where(sd > 0, sd, 1.0)
    return Stream(X=X, y=y, regime=np.zeros(len(y), dtype=int), change_points=[], name=name, delay=delay, warmup=warmup,
                  meta={"n": len(y), "d": X.shape[1]})


def load_bike_sharing(path: str, delay: int = 0, warmup: int = 500, lags: list[int] = (1, 24)) -> Stream:
    header, body = _read_csv(path)
    idx = {h: i for i, h in enumerate(header)}
    missing = [c for c in BIKE_FEATURES + ["cnt"] if c not in idx]
    if missing:
        raise ValueError(f"bike csv missing columns {missing}")
    feats = np.array([[float(r[idx[c]]) for c in BIKE_FEATURES] for r in body])
    y = np.array([float(r[idx["cnt"]]) for r in body])
    X, y = _assemble(feats, y, lags, delay)
    return _finish(X, y, "bike_sharing", delay, warmup)


def load_appliances(path: str, delay: int = 0, warmup: int = 500, lags: list[int] = (1, 6), target: str = "Appliances") -> Stream:
    header, body = _read_csv(path)
    idx = {h: i for i, h in enumerate(header)}
    if target not in idx:
        raise ValueError(f"appliances csv missing {target}")
    feat_cols = [c for c in header if c not in {"date", target, "rv1", "rv2"}]
    feats = np.array([[float(r[idx[c]]) for c in feat_cols] for r in body])
    y = np.array([float(r[idx[target]]) for r in body])
    X, y = _assemble(feats, y, lags, delay)
    return _finish(X, y, "appliances", delay, warmup)
