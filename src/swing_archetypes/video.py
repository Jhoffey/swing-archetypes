"""Pick one representative swing on video for each of the most typical hitters.

For a hitter, the "typical swing" is the ball in play whose pitch-level swing
measures sit closest to that hitter's own season averages. The clip is linked
on Baseball Savant (its sporty-videos page); nothing is downloaded or rehosted.

Needs two Savant requests per hitter: the hitter's season of pitches
(statcast_search CSV) and the game feed for the chosen pitch, which carries
the play_id that names the video.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from .fetch import BASE, HEADERS

# Pitch-level column for each season-level feature.
PITCH_COLS = {
    "bat_speed": "bat_speed",
    "swing_length": "swing_length",
    "attack_angle": "attack_angle",
    "attack_direction": "attack_direction",
    "swing_tilt": "swing_path_tilt",
}
VIDEO_URL = BASE + "/sporty-videos?playId={}"


def _get(url: str, cache: Path | None) -> bytes:
    if cache is not None and cache.exists():
        return cache.read_bytes()
    resp = requests.get(url, headers=HEADERS, timeout=90)
    resp.raise_for_status()
    time.sleep(1.0)  # be polite to Savant
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(resp.content)
    return resp.content


def hitter_pitches(player_id: int, season: int, cache_dir: Path | None = None) -> pd.DataFrame:
    url = f"{BASE}/statcast_search/csv?" + urlencode({
        "all": "true", "type": "details", "player_type": "batter",
        "hfSea": f"{season}|", "hfGT": "R|", "batters_lookup[]": player_id})
    cache = cache_dir / f"pitches_{player_id}_{season}.csv" if cache_dir else None
    text = _get(url, cache).decode("utf-8-sig")
    return pd.read_csv(io.StringIO(text))


def typical_swing(pitches: pd.DataFrame, season_avg: dict) -> pd.Series | None:
    """The ball in play whose swing is closest to the hitter's season averages.

    Distances are measured in units of the hitter's own pitch-to-pitch spread
    for each measure, so no one measure dominates. Bunts are excluded, and so
    are the slowest 10% of swings (roughly Savant's non-competitive swings).
    """
    cols = list(PITCH_COLS.values())
    p = pitches.dropna(subset=cols)
    bunt = (p["description"].astype(str).str.contains("bunt", case=False)
            | p.get("events", pd.Series("", index=p.index)).astype(str).str.contains("bunt", case=False)
            | p.get("des", pd.Series("", index=p.index)).astype(str).str.contains("bunt", case=False))
    p = p[~bunt]
    if p.empty:
        return None
    p = p[p["bat_speed"] >= p["bat_speed"].quantile(0.10)]
    bip = p[p["type"] == "X"]
    if bip.empty:
        return None
    sd = p[cols].std().replace(0, 1)
    target = pd.Series({PITCH_COLS[k]: v for k, v in season_avg.items() if k in PITCH_COLS})
    z = (bip[cols] - target[cols]) / sd
    return bip.loc[np.sqrt((z ** 2).sum(axis=1)).idxmin()]


def play_id_for(row: pd.Series, cache_dir: Path | None = None) -> str | None:
    """Look up the pitch's play_id in Savant's game feed."""
    game_pk = int(row["game_pk"])
    cache = cache_dir / f"gf_{game_pk}.json" if cache_dir else None
    feed = json.loads(_get(f"{BASE}/gf?game_pk={game_pk}", cache))
    for pitch in feed.get("team_home", []) + feed.get("team_away", []):
        if (pitch.get("batter") == int(row["batter"])
                and pitch.get("ab_number") == int(row["at_bat_number"])
                and pitch.get("pitch_number") == int(row["pitch_number"])):
            return pitch.get("play_id")
    return None


def build_videos(results: dict, hitters: pd.DataFrame, cache_dir: Path) -> dict:
    """For the last season's most typical hitters, find one typical swing each.

    Returns {player_id: {...clip info...}} for the hitters a clip was found for.
    """
    typical = {int(k): v for k, v in results["typical"].items()}
    season = max(typical)
    out = {}
    for type_name, rows in typical[season].items():
        for entry in rows:
            pid = entry["id"]
            row = hitters[(hitters["player_id"] == pid) & (hitters["season"] == season)]
            if row.empty:
                continue
            avg = row.iloc[0][list(PITCH_COLS)].to_dict()
            try:
                pick = typical_swing(hitter_pitches(pid, season, cache_dir), avg)
                play_id = play_id_for(pick, cache_dir) if pick is not None else None
            except (requests.RequestException, ValueError, KeyError) as err:
                print(f"  no clip for {entry['name']}: {err}")
                continue
            if not play_id:
                continue
            out[str(pid)] = {
                "season": season, "type": type_name, "url": VIDEO_URL.format(play_id),
                "date": str(pick["game_date"]), "pitch": str(pick.get("pitch_name", "")),
                "result": "" if pd.isna(pick.get("events")) else str(pick["events"]).replace("_", " "),
                "swing": {k: round(float(pick[c]), 1) for k, c in PITCH_COLS.items()},
            }
    return out
