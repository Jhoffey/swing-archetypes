"""Download season leaderboards from Baseball Savant and cache them as CSV.

Three leaderboards per season, all at the hitter-season level:

* ``bt``  bat tracking (bat speed, swing length, squared-up and blast rates)
* ``sp``  swing path / attack angle (swing tilt, attack angle, attack direction,
          contact point)
* ``out`` custom leaderboard with results (PA, K%, BB%, wOBA, xwOBA, barrel%...)
* ``st``  batting stance (foot separation, stance angle, depth in the box);
          switch hitters get one row per side
* ``tm``  swing timing and miss distance (early/late %, over/under %)
"""
from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlencode

import requests

BASE = "https://baseballsavant.mlb.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (swing-archetypes research script)"}

OUTCOME_FIELDS = [
    "pa", "k_percent", "bb_percent", "woba", "xwoba", "barrel_batted_rate",
    "hard_hit_percent", "sweet_spot_percent", "launch_angle_avg",
    "exit_velocity_avg", "whiff_percent", "pull_percent",
    "groundballs_percent", "flyballs_percent",
]


def _urls(season: int, min_swings: int, min_pa: int) -> dict[str, str]:
    common = {"gameType": "Regular", "seasonStart": season, "seasonEnd": season,
              "type": "batter", "minSwings": min_swings, "csv": "true"}
    return {
        "bt": f"{BASE}/leaderboard/bat-tracking?" + urlencode({**common, "minGroupSwings": 1}),
        "sp": f"{BASE}/leaderboard/bat-tracking/swing-path-attack-angle?" + urlencode(common),
        "out": f"{BASE}/leaderboard/custom?" + urlencode({
            "year": season, "type": "batter", "min": min_pa,
            "selections": ",".join(OUTCOME_FIELDS), "chart": "false", "csv": "true"}),
        "st": f"{BASE}/visuals/batting-stance?" + urlencode({
            "seasonStart": season, "seasonEnd": season, "minSwings": min_swings,
            "min": min_swings, "csv": "true"}),
        # This board takes a PHP-style array parameter, so build it by hand.
        "tm": f"{BASE}/leaderboard/bat-tracking/swing-timing-miss-distance?"
              f"type=batter&season%5B%5D={season}&csv=true",
    }


def fetch_season(season: int, out_dir: Path, *, min_swings: int = 100,
                 min_pa: int = 50, force: bool = False) -> dict[str, Path]:
    """Download one season's three leaderboards into ``out_dir``.

    Existing files are reused unless ``force`` is set.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, url in _urls(season, min_swings, min_pa).items():
        path = out_dir / f"{key}_{season}.csv"
        if force or not path.exists():
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            text = resp.content.decode("utf-8-sig")
            if not text.lstrip().startswith('"'):
                raise RuntimeError(f"Savant did not return CSV for {key} {season}")
            path.write_text(text, encoding="utf-8")
            time.sleep(1.0)  # be polite to Savant
        paths[key] = path
    return paths
