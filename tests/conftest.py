import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _write_season(raw: Path, season: int, n: int, rng: np.random.Generator) -> None:
    ids = np.arange(1000, 1000 + n)
    names = [f"Last{i}, First{i}" for i in ids]
    # Two well-separated swing groups so clustering has something to find.
    grp = ids % 2
    pd.DataFrame({
        "id": ids, "name": names, "swings_competitive": rng.integers(150, 900, n),
        "avg_bat_speed": np.where(grp, 75, 68) + rng.normal(0, .5, n),
        "swing_length": np.where(grp, 7.8, 6.8) + rng.normal(0, .05, n),
        "squared_up_per_swing": rng.uniform(.15, .3, n), "blast_per_swing": rng.uniform(.05, .2, n),
    }).to_csv(raw / f"bt_{season}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "id": ids, "name": names, "side": "R",  # Savant lists switch hitters as R
        "avg_bat_speed": 0, "swing_tilt": np.where(grp, 36, 28) + rng.normal(0, .5, n),
        "attack_angle": np.where(grp, 14, 6) + rng.normal(0, .5, n),
        "attack_direction": np.where(grp, -4, 2) + rng.normal(0, .5, n),
        "ideal_attack_angle_rate": .5, "avg_intercept_y_vs_plate": 3,
        "avg_intercept_y_vs_batter": np.where(grp, 34, 28) + rng.normal(0, .5, n),
        "avg_batter_y_position": 28, "avg_batter_x_position": 27, "competitive_swings": 500,
    }).to_csv(raw / f"sp_{season}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "last_name, first_name": names, "player_id": ids, "year": season,
        "pa": rng.integers(160, 650, n), "k_percent": rng.uniform(10, 35, n),
        "bb_percent": rng.uniform(4, 15, n), "woba": rng.uniform(.25, .4, n),
        "xwoba": rng.uniform(.25, .4, n), "barrel_batted_rate": rng.uniform(2, 18, n),
        "hard_hit_percent": 40, "sweet_spot_percent": 33, "launch_angle_avg": 12,
        "exit_velocity_avg": 89, "whiff_percent": rng.uniform(15, 35, n),
        "pull_percent": 40, "groundballs_percent": 43, "flyballs_percent": 25,
    }).to_csv(raw / f"out_{season}.csv", index=False, encoding="utf-8-sig")
    # Stance: player 1003 is a switch hitter with a row per side.
    st = pd.DataFrame({"id": ids, "name": names, "bat_side": "R", "side": "R",
                       "avg_batter_y_position": 28, "avg_batter_x_position": 27,
                       "avg_foot_sep": 30.0, "avg_stance_angle": -10.0,
                       "avg_intercept_y_vs_batter": 30, "avg_intercept_y_vs_plate": 3})
    st.loc[st["id"] == 1003, "side"] = "L"
    extra = st[st["id"] == 1003].assign(side="R", avg_foot_sep=99.0)
    pd.concat([st, extra]).to_csv(raw / f"st_{season}.csv", index=False, encoding="utf-8-sig")
    # Timing board reports shares on a 0-1 scale; only some hitters appear.
    pd.DataFrame({"id": ids[:40], "name": names[:40], "year": season,
                  "early_percent": 0.2, "late_percent": 0.15, "under_percent": 0.25,
                  "over_percent": 0.1}).to_csv(raw / f"tm_{season}.csv", index=False, encoding="utf-8-sig")


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(1)
    for season in (2024, 2025, 2026):
        _write_season(raw, season, 60, rng)
    return raw
