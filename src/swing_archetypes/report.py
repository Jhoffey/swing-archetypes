"""Run the full analysis and write results/ files used by the notebook and site."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cluster import fit_kmeans, select_k
from .data import DESCRIPTORS, FEATURES, OUTCOMES, load_seasons
from .predict import next_season_value, type_profiles
from .stability import change_vs_change, metric_carryover, type_transitions

SEASONS = [2024, 2025, 2026]
CHANGE_PAIRS = [
    ("bat_speed", "barrel_rate"), ("bat_speed", "xwoba"),
    ("attack_angle", "launch_angle"), ("attack_angle", "barrel_rate"),
    ("swing_length", "whiff_rate"), ("swing_length", "k_rate"),
    ("attack_direction", "pull_rate"), ("contact_depth", "pull_rate"),
]


def _clean(obj):
    """Make numpy / NaN values JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 4)
    return obj


def hitter_table(df: pd.DataFrame, model, n_comps: int = 3) -> pd.DataFrame:
    """One row per hitter-season with type, fit, percentiles and closest comps."""
    out = df.copy()
    out["swing_type"] = model.predict(out)
    out["margin"] = model.margin(out)
    out["type_name"] = [model.names[t] for t in out["swing_type"]]
    for f in FEATURES:
        out[f + "_pct"] = out.groupby("season")[f].rank(pct=True).mul(100).round()
    z = model.scaler.transform(out[model.features].to_numpy(dtype=float))
    comps = []
    for season, idx in out.groupby("season").indices.items():
        zz = z[idx]
        dist = np.sqrt(((zz[:, None, :] - zz[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        nearest = np.argsort(dist, axis=1)[:, :n_comps]
        ids = out["player_id"].to_numpy()[idx]
        for row, nn in zip(idx, nearest):
            comps.append((row, [int(ids[j]) for j in nn]))
    out["comps"] = pd.Series(dict(comps))
    return out


def _examples(g: pd.DataFrame, season: int, clear_cut: float, n: int = 6) -> list[str]:
    """Regulars who fit the type well: hitters whose fit clarity is above the
    median of all hitter-seasons, sorted by plate appearances."""
    g = g[(g["season"] == season) & (g["margin"] >= clear_cut)]
    return g.sort_values("pa", ascending=False)["name"].head(n).tolist()


def run(raw_dir: Path, results_dir: Path, n_boot: int = 30, n_repeats: int = 20) -> dict:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df = load_seasons(raw_dir, SEASONS)

    k, k_scores = select_k(df, n_boot=n_boot)
    model = fit_kmeans(df, k)
    hitters = hitter_table(df, model)

    transitions = type_transitions(hitters, model.names)
    carry = metric_carryover(hitters)
    pred = next_season_value(hitters, k, n_repeats=n_repeats)
    profiles = type_profiles(hitters, model.names,
                             list(FEATURES) + list(OUTCOMES) + list(DESCRIPTORS))
    changes = change_vs_change(hitters, CHANGE_PAIRS)

    results = {
        "seasons": SEASONS,
        "n_player_seasons": len(hitters),
        "n_hitters": int(hitters["player_id"].nunique()),
        "features": {f: {"label": lab, "unit": u} for f, (lab, u) in FEATURES.items()},
        "outcomes": OUTCOMES,
        "descriptors": {f: {"label": lab, "unit": u} for f, (lab, u) in DESCRIPTORS.items()},
        "k": k,
        "k_selection": k_scores.to_dict(orient="records"),
        "types": [
            {"id": i, "name": model.names[i], "blurb": model.blurbs[i],
             "center_z": model.centers_z().iloc[i].to_dict(),
             "center": model.centers_raw().iloc[i].to_dict()}
            for i in range(k)],
        "profiles": profiles.to_dict(orient="records"),
        "transitions": transitions,
        "carryover": carry.to_dict(orient="records"),
        "prediction": pred.to_dict(orient="records"),
        "changes": changes.to_dict(orient="records"),
        "examples": {model.names[t]: _examples(g, SEASONS[-1], hitters["margin"].median())
                     for t, g in hitters.groupby("swing_type")},
        # Result stats' own year-to-year r, for comparison with swing measures.
        "outcome_carryover": metric_carryover(
            hitters[hitters["pa"] >= 150], ["woba", "xwoba", "barrel_rate", "k_rate", "whiff_rate"]
        ).to_dict(orient="records"),
    }
    results = _clean(results)
    (results_dir / "results.json").write_text(json.dumps(results, indent=1))

    keep = (["player_id", "name", "season", "bats", "swings", "pa", "swing_type", "type_name",
             "margin"] + list(FEATURES) + [f + "_pct" for f in FEATURES]
            + list(OUTCOMES) + list(DESCRIPTORS) + ["comps"])
    hitters[keep].to_csv(results_dir / "hitter_swing_types.csv", index=False)
    return {"results": results, "hitters": hitters[keep], "model": model}
