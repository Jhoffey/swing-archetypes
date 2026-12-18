"""Download (if needed) and analyze bat-tracking data, then build the site.

    python scripts/run_all.py            # use cached CSVs in data/raw
    python scripts/run_all.py --refresh  # re-download from Baseball Savant
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swing_archetypes.fetch import fetch_season  # noqa: E402
from swing_archetypes.report import SEASONS, run  # noqa: E402
from swing_archetypes.site import build_site  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="re-download from Savant")
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap / CV repeats")
    args = ap.parse_args()

    raw = ROOT / "data" / "raw"
    for season in SEASONS:
        fetch_season(season, raw, force=args.refresh)
    out = run(raw, ROOT / "results",
              n_boot=10 if args.quick else 30, n_repeats=5 if args.quick else 20)
    build_site(out["results"], out["hitters"], ROOT / "site" / "index.html")
    r = out["results"]
    print(f"{r['n_player_seasons']} hitter-seasons, k = {r['k']}: "
          + "; ".join(t["name"] for t in r["types"]))
    print(f"Kept type year to year: {r['transitions']['kept_share']:.0%} "
          f"(chance {r['transitions']['chance_share']:.0%})")


if __name__ == "__main__":
    main()
