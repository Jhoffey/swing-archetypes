"""How stable are swing metrics and swing types from one season to the next?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FEATURES


def season_pairs(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One row per hitter with both season N and N+1; columns get _next suffix."""
    base = df[["player_id", "name", "season"] + cols]
    nxt = base.drop(columns="name").assign(season=base["season"] - 1)
    return base.merge(nxt, on=["player_id", "season"], suffixes=("", "_next"))


def metric_carryover(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Year-to-year Pearson r for each metric, overall and per season pair."""
    features = list(features or FEATURES)
    pairs = season_pairs(df, features)
    rows = []
    for f in features:
        row = {"feature": f, "r_all": pairs[f].corr(pairs[f + "_next"]), "pairs": len(pairs)}
        for y, g in pairs.groupby("season"):
            row[f"r_{y}_{y + 1}"] = g[f].corr(g[f + "_next"])
        rows.append(row)
    return pd.DataFrame(rows)


def type_transitions(df: pd.DataFrame, names: list[str]) -> dict:
    """Transition counts between types in consecutive seasons, plus summaries.

    ``df`` needs columns player_id, season, swing_type, margin.
    """
    pairs = season_pairs(df, ["swing_type", "margin"])
    k = len(names)
    mat = np.zeros((k, k), dtype=int)
    for a, b in zip(pairs["swing_type"], pairs["swing_type_next"]):
        mat[int(a), int(b)] += 1
    kept = float(np.trace(mat) / mat.sum()) if mat.sum() else float("nan")

    # What share would keep their type if next year's type were drawn at
    # random from the same type frequencies?
    p_from = mat.sum(axis=1) / mat.sum()
    p_to = mat.sum(axis=0) / mat.sum()
    chance = float((p_from * p_to).sum())

    # Hitters who sit near a boundary change type more often. Split by how
    # clearly they fit their season-N type.
    pairs["fit"] = pd.qcut(pairs["margin"], 4, labels=["least clear", "2nd", "3rd", "most clear"])
    by_fit = (pairs.assign(kept=pairs["swing_type"] == pairs["swing_type_next"])
              .groupby("fit", observed=True)["kept"].mean())

    per_type = {names[i]: float(mat[i, i] / mat[i].sum()) if mat[i].sum() else float("nan")
                for i in range(k)}
    return {
        "matrix": mat.tolist(), "names": names, "pairs": int(mat.sum()),
        "kept_share": kept, "chance_share": chance,
        "kept_by_type": per_type,
        "kept_by_fit_quartile": {str(q): float(v) for q, v in by_fit.items()},
    }


def change_vs_change(df: pd.DataFrame, pairs_of_cols: list[tuple[str, str]],
                     min_pa: int = 150) -> pd.DataFrame:
    """When a swing metric changes from one season to the next, does a result
    move with it? Pearson r between the two year-over-year changes."""
    cols = sorted({c for pair in pairs_of_cols for c in pair} | {"pa"})
    pairs = season_pairs(df, cols)
    pairs = pairs[(pairs["pa"] >= min_pa) & (pairs["pa_next"] >= min_pa)]
    rows = []
    for feat, out in pairs_of_cols:
        d_feat = pairs[feat + "_next"] - pairs[feat]
        d_out = pairs[out + "_next"] - pairs[out]
        ok = d_feat.notna() & d_out.notna()
        rows.append({"feature": feat, "outcome": out, "n": int(ok.sum()),
                     "r": float(d_feat[ok].corr(d_out[ok])),
                     "slope": float(np.polyfit(d_feat[ok], d_out[ok], 1)[0])})
    return pd.DataFrame(rows)
