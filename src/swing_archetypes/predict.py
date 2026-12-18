"""Does a hitter's swing type say anything about next season's results?

For each target (wOBA, xwOBA, barrel %, K %, whiff %) we compare
out-of-sample models for season N+1:

* ``prior``          the hitter's own season-N value of the target
* ``prior + type``   ... plus season-N swing type (one-hot)
* ``prior + swing``  ... plus the six season-N swing metrics
* ``type only``      swing type alone, no prior stats

Folds are grouped by hitter so no hitter is in train and test at once, and the
whole cross-validation is repeated with different fold splits. Fits and scores
are weighted by season-N+1 plate appearances.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from .data import FEATURES
from .stability import season_pairs

TARGETS = ["woba", "xwoba", "barrel_rate", "k_rate", "whiff_rate"]


def _design(pairs: pd.DataFrame, target: str, spec: str, k: int) -> np.ndarray:
    cols = []
    if spec in ("prior", "prior + type", "prior + swing"):
        cols.append(pairs[[target]].to_numpy(dtype=float))
    if spec in ("prior + type", "type only"):
        onehot = np.eye(k)[pairs["swing_type"].astype(int)][:, 1:]  # drop one level
        cols.append(onehot)
    if spec == "prior + swing":
        cols.append(pairs[list(FEATURES)].to_numpy(dtype=float))
    return np.hstack(cols)


def _weighted_r2(y, yhat, w) -> float:
    ybar = np.average(y, weights=w)
    return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2)


def _weighted_rmse(y, yhat, w) -> float:
    return float(np.sqrt(np.average((y - yhat) ** 2, weights=w)))


SPECS = ["prior", "prior + type", "prior + swing", "type only"]


def next_season_value(df: pd.DataFrame, k: int, targets=TARGETS, min_pa: int = 150,
                      n_repeats: int = 20, n_splits: int = 5, seed: int = 7) -> pd.DataFrame:
    """Out-of-sample R^2 and RMSE for each target and model spec.

    Also reports, for each spec, the mean gain in R^2 over ``prior`` and the
    share of repeats in which that gain was positive.
    """
    cols = list(dict.fromkeys(list(targets) + list(FEATURES) + ["swing_type", "pa"]))
    pairs = season_pairs(df, cols)
    pairs = pairs[(pairs["pa"] >= min_pa) & (pairs["pa_next"] >= min_pa)]
    rows = []
    for target in targets:
        p = pairs.dropna(subset=[target, target + "_next"]).reset_index(drop=True)
        y = p[target + "_next"].to_numpy(dtype=float)
        w = p["pa_next"].to_numpy(dtype=float)
        groups = p["player_id"].to_numpy()
        r2 = {s: [] for s in SPECS}
        rmse = {s: [] for s in SPECS}
        for rep in range(n_repeats):
            cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
            preds = {s: np.empty_like(y) for s in SPECS}
            for train, test in cv.split(p, y, groups):
                for s in SPECS:
                    X = _design(p, target, s, k)
                    m = LinearRegression().fit(X[train], y[train], sample_weight=w[train])
                    preds[s][test] = m.predict(X[test])
            for s in SPECS:
                r2[s].append(_weighted_r2(y, preds[s], w))
                rmse[s].append(_weighted_rmse(y, preds[s], w))
        base = np.array(r2["prior"])
        for s in SPECS:
            gain = np.array(r2[s]) - base
            rows.append({
                "target": target, "spec": s, "n": len(p),
                "hitters": int(p["player_id"].nunique()),
                "r2": float(np.mean(r2[s])), "rmse": float(np.mean(rmse[s])),
                "r2_gain_vs_prior": float(gain.mean()),
                "gain_positive_share": float((gain > 0).mean()) if s != "prior" else float("nan"),
            })
    return pd.DataFrame(rows)


def type_profiles(df: pd.DataFrame, names: list[str], cols: list[str]) -> pd.DataFrame:
    """PA-weighted (swing-weighted for swing columns) means of ``cols`` by type."""
    out = []
    for t, g in df.groupby("swing_type"):
        row = {"swing_type": int(t), "name": names[int(t)], "player_seasons": len(g),
               "hitters": g["player_id"].nunique()}
        for c in cols:
            weight = g["pa"] if c not in FEATURES else g["swings"]
            mask = g[c].notna() & weight.notna()
            row[c] = float(np.average(g.loc[mask, c], weights=weight[mask])) if mask.any() else np.nan
        out.append(row)
    return pd.DataFrame(out)
