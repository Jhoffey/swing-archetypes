import json

import numpy as np
import pandas as pd

from swing_archetypes.cluster import fit_kmeans, name_types, select_k, yoy_kappa
from swing_archetypes.data import FEATURES, _flip_name, load_season, load_seasons
from swing_archetypes.predict import next_season_value
from swing_archetypes.report import run
from swing_archetypes.site import build_site
from swing_archetypes.stability import season_pairs, type_transitions


def test_flip_name():
    assert _flip_name("Judge, Aaron") == "Aaron Judge"
    assert _flip_name("Witt Jr., Bobby") == "Bobby Witt Jr."
    assert _flip_name("Ohtani") == "Ohtani"


def test_load_season_merges_and_keeps_switch_hitter_side(raw_dir):
    df = load_season(raw_dir, 2024)
    assert len(df) == 60 and df["player_id"].is_unique
    assert set(FEATURES) <= set(df.columns)
    # 1003 bats L on the swing-path board, so the L stance row (30.0) is used.
    assert df.loc[df["player_id"] == 1003, "foot_sep"].item() == 30.0
    assert df.loc[df["player_id"] == 1003, "name"].item() == "First1003 Last1003"


def test_load_seasons_filters_swings(raw_dir):
    df = load_seasons(raw_dir, [2024, 2025], min_swings=500)
    assert (df["swings"] >= 500).all()
    assert not df.duplicated(["player_id", "season"]).any()


def test_fit_recovers_groups_and_orders_by_bat_speed(raw_dir):
    df = load_seasons(raw_dir, [2024, 2025, 2026])
    model = fit_kmeans(df, 2)
    labels = model.predict(df)
    fast = (df["player_id"] % 2 == 1).to_numpy()
    assert (labels[fast] == 0).all() and (labels[~fast] == 1).all()
    assert model.centers_raw()["bat_speed"].is_monotonic_decreasing
    assert (model.margin(df) >= 0).all()
    assert len(set(model.names)) == 2


def test_name_types_unique_even_when_centers_match():
    z = pd.DataFrame([dict.fromkeys(FEATURES, 0.0)] * 3)
    names, blurbs = name_types(z)
    assert len(set(names)) == 3
    assert blurbs[0].startswith("Close to league average")


def test_yoy_kappa_perfect_and_pairs():
    df = pd.DataFrame({"player_id": [1, 1, 2, 2, 3], "season": [2024, 2025, 2024, 2025, 2025]})
    same, kappa, n = yoy_kappa(df, np.array([0, 0, 1, 1, 0]))
    assert (same, n) == (1.0, 2) and kappa == 1.0


def test_season_pairs_only_consecutive():
    df = pd.DataFrame({"player_id": [1, 1, 2], "name": ["a", "a", "b"],
                       "season": [2024, 2026, 2024], "x": [1, 2, 3]})
    assert season_pairs(df, ["x"]).empty


def test_type_transitions_counts():
    df = pd.DataFrame({"player_id": [1, 1, 2, 2, 3, 3, 4, 4],
                       "name": list("aabbccdd"),
                       "season": [2024, 2025] * 4,
                       "swing_type": [0, 0, 0, 1, 1, 1, 1, 0],
                       "margin": [.1, .2, .3, .4, .5, .6, .7, .8]})
    tr = type_transitions(df, ["A", "B"])
    assert tr["matrix"] == [[1, 1], [1, 1]] and tr["pairs"] == 4
    assert tr["kept_share"] == 0.5 and abs(tr["chance_share"] - 0.5) < 1e-9


def test_prediction_runs_and_prior_gain_is_zero(raw_dir):
    df = load_seasons(raw_dir, [2024, 2025, 2026])
    model = fit_kmeans(df, 2)
    df["swing_type"] = model.predict(df)
    res = next_season_value(df, 2, targets=["woba", "k_rate"], n_repeats=2)
    assert set(res["spec"]) == {"prior", "prior + type", "prior + swing", "type only"}
    assert (res.loc[res["spec"] == "prior", "r2_gain_vs_prior"] == 0).all()


def test_select_k_never_picks_below_min(raw_dir):
    df = load_seasons(raw_dir, [2024, 2025, 2026])
    k, scores = select_k(df, ks=range(2, 5), n_boot=2)
    assert k >= 3 and list(scores["k"]) == [2, 3, 4]


def test_full_run_and_site(raw_dir, tmp_path):
    out = run(raw_dir, tmp_path / "results", n_boot=2, n_repeats=2)
    res = json.loads((tmp_path / "results" / "results.json").read_text())
    assert res["n_player_seasons"] == 180 and len(res["types"]) == res["k"]
    # Inject a name that would break out of the <script> block if not escaped.
    hitters = out["hitters"].copy()
    hitters.loc[0, "name"] = "</script><b>x"
    page = build_site(res, hitters, tmp_path / "index.html").read_text()
    assert page.count("</script>") == 1
    assert "__RESULTS__" not in page and "__HITTERS__" not in page
