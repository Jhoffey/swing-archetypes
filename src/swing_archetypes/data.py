"""Load the cached Savant leaderboards and merge them into one hitter-season table."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# The swing-shape features used for clustering, with display labels and units.
FEATURES = {
    "bat_speed": ("Bat speed", "mph"),
    "swing_length": ("Swing length", "ft"),
    "attack_angle": ("Attack angle", "deg"),
    "attack_direction": ("Attack direction", "deg"),
    "swing_tilt": ("Swing path tilt", "deg"),
    "contact_depth": ("Contact point depth", "in"),
}

# Results we try to describe and predict. Percent columns are 0-100.
OUTCOMES = {
    "woba": "wOBA",
    "xwoba": "xwOBA",
    "barrel_rate": "Barrel %",
    "k_rate": "K %",
    "bb_rate": "BB %",
    "whiff_rate": "Whiff %",
    "hard_hit_rate": "Hard-hit %",
    "launch_angle": "Avg launch angle",
    "pull_rate": "Pull %",
    "gb_rate": "Ground-ball %",
}


# Stance and timing descriptors. Not used for clustering (they are missing for
# some hitters); used to describe what each swing type looks like.
DESCRIPTORS = {
    "foot_sep": ("Foot separation", "in"),
    "stance_angle": ("Stance angle", "deg"),
    "box_depth": ("Depth in box", "in"),
    "early_rate": ("Early %", "%"),
    "late_rate": ("Late %", "%"),
    "under_rate": ("Under the ball %", "%"),
    "over_rate": ("Over the ball %", "%"),
}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _flip_name(name: str) -> str:
    """'Judge, Aaron' -> 'Aaron Judge'."""
    if not isinstance(name, str) or "," not in name:
        return name
    last, first = (part.strip() for part in name.split(",", 1))
    return f"{first} {last}"


def load_season(raw_dir: Path, season: int) -> pd.DataFrame:
    """Merge one season's bat-tracking, swing-path and outcome leaderboards.

    Rows are hitters who appear on both bat-tracking boards; outcomes are
    left-joined and can be missing for hitters under the PA minimum.
    """
    raw_dir = Path(raw_dir)
    bt = _read(raw_dir / f"bt_{season}.csv")
    sp = _read(raw_dir / f"sp_{season}.csv")
    out = _read(raw_dir / f"out_{season}.csv")

    bt = bt.rename(columns={"id": "player_id", "avg_bat_speed": "bat_speed",
                            "swings_competitive": "swings"})
    bt = bt[["player_id", "name", "swings", "bat_speed", "swing_length",
             "squared_up_per_swing", "blast_per_swing"]]

    sp = sp.rename(columns={"id": "player_id", "avg_intercept_y_vs_batter": "contact_depth",
                            "side": "bats"})
    sp = sp[["player_id", "bats", "attack_angle", "attack_direction", "swing_tilt",
             "contact_depth", "ideal_attack_angle_rate"]]

    out = out.rename(columns={
        "k_percent": "k_rate", "bb_percent": "bb_rate", "barrel_batted_rate": "barrel_rate",
        "hard_hit_percent": "hard_hit_rate", "launch_angle_avg": "launch_angle",
        "whiff_percent": "whiff_rate", "pull_percent": "pull_rate",
        "groundballs_percent": "gb_rate"})
    keep = ["player_id", "pa"] + [c for c in OUTCOMES if c in out.columns]
    out = out[keep]

    df = bt.merge(sp, on="player_id", how="inner", validate="one_to_one")
    df = df.merge(out, on="player_id", how="left", validate="one_to_one")

    st_path, tm_path = raw_dir / f"st_{season}.csv", raw_dir / f"tm_{season}.csv"
    if st_path.exists():
        st = _read(st_path).rename(columns={
            "id": "player_id", "side": "bats", "avg_foot_sep": "foot_sep",
            "avg_stance_angle": "stance_angle", "avg_batter_y_position": "box_depth"})
        # Switch hitters get one stance row per side, while the swing-path
        # board lists them once (as "R") with both sides' swings pooled. Mark
        # them "S" and leave their stance blank rather than pick one side.
        sides = st.groupby("player_id")["bats"].nunique()
        switch = set(sides[sides > 1].index)
        df.loc[df["player_id"].isin(switch), "bats"] = "S"
        st = st[~st["player_id"].isin(switch)]
        st = st[["player_id", "foot_sep", "stance_angle", "box_depth"]].drop_duplicates("player_id")
        df = df.merge(st, on="player_id", how="left", validate="one_to_one")
    if tm_path.exists():
        tm = _read(tm_path).rename(columns={"id": "player_id"})
        tm = tm.drop_duplicates("player_id")
        for src, dst in [("early_percent", "early_rate"), ("late_percent", "late_rate"),
                         ("under_percent", "under_rate"), ("over_percent", "over_rate")]:
            tm[dst] = pd.to_numeric(tm[src], errors="coerce") * 100
        df = df.merge(tm[["player_id", "early_rate", "late_rate", "under_rate", "over_rate"]],
                      on="player_id", how="left", validate="one_to_one")
    for col in DESCRIPTORS:
        if col not in df.columns:
            df[col] = np.nan
    df["name"] = df["name"].map(_flip_name)
    df.insert(0, "season", season)

    numeric = list(FEATURES) + list(OUTCOMES) + list(DESCRIPTORS) + ["pa", "swings"]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_seasons(raw_dir: Path, seasons: list[int], min_swings: int = 100) -> pd.DataFrame:
    """Stack several seasons and drop hitter-seasons with too few swings or
    any missing swing feature."""
    df = pd.concat([load_season(raw_dir, s) for s in seasons], ignore_index=True)
    df = df[df["swings"] >= min_swings]
    df = df.dropna(subset=list(FEATURES))
    if df.duplicated(["player_id", "season"]).any():
        raise ValueError("duplicate player-season rows after merge")
    return df.reset_index(drop=True)


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna()
    if not mask.any():
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))
