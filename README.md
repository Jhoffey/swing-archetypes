# Swing types from MLB bat tracking

Groups MLB hitters into swing types using Statcast bat tracking, then asks two questions: do hitters keep their type from one season to the next, and does the type say anything about next season's results?

**Results page:** https://jhoffey.github.io/research/swing-types/ (includes a hitter lookup)
**Walkthrough notebook:** [`notebooks/swing_archetypes.ipynb`](notebooks/swing_archetypes.ipynb)

## Findings (2024–2026, 1,534 hitter-seasons, 721 hitters)

1. **Swings form one continuous cloud, not separate species.** A Gaussian mixture fits best with a single component. The four types are a useful map of that cloud, chosen because four gave the most year-to-year agreement (Cohen's kappa 0.66).
2. **Swing measures barely move from year to year.** Year-to-year r: swing length 0.93, bat speed 0.92, swing path tilt 0.92, attack angle 0.85, contact depth 0.85, attack direction 0.79. That is on par with whiff % (0.85) and K % (0.78), and far steadier than xwOBA (0.62) or wOBA (0.41). The swing r values use all 796 back-to-back pairs with 100+ competitive swings; the outcome r values use the 603 pairs with 150+ PA in both seasons (see Limitations).
3. **Most hitters keep their type.** 75% have the same type the next season (25% by chance). Hitters who fit their type clearly keep it 91% of the time; hitters near a boundary keep it 55% of the time.
4. **The label adds almost nothing to a projection; the measurements do.** On top of a hitter's own prior-season stat, swing type adds at most 0.004 R² to next season's wOBA, xwOBA, barrel %, K % or whiff %. The six raw swing measures add up to 0.049 (barrel %) and 0.029 (xwOBA).
5. **When swings change, results move with them.** Year over year, each +1 mph of bat speed goes with +1.1 points of barrel % and +9 points of xwOBA. Each +1 ft of swing length goes with +7 points of whiff %. These are correlations, not causes.

| Type | What stands out | Most typical 2026 hitters (300+ PA) |
|---|---|---|
| Big steep uppercut, deep contact | Long, fast, steep swing, ball met deep | J.T. Realmuto, Ezequiel Tovar, Brady House |
| Flat swing | Fast bat on a flat plane and low attack angle | Ryan Jeffers, Joc Pederson, William Contreras |
| Uppercut, out in front | High attack angle, pull-side direction, contact far out front | Xander Bogaerts, Michael Conforto, Mike Yastrzemski |
| Compact level, deep contact | Short, slower, level swing; ball met deep, bat path toward the opposite field | Andrés Giménez, Jackson Holliday, Nathan Church |

## Data

All from [Baseball Savant](https://baseballsavant.mlb.com) leaderboards (MLB Advanced Media), regular seasons 2024–2026, hitters with at least 100 competitive swings:

| Board | Used for |
|---|---|
| Bat tracking | bat speed, swing length |
| Swing path / attack angle | attack angle, attack direction, swing path tilt, contact point depth |
| Custom leaderboard | PA, wOBA, xwOBA, barrel %, K %, BB %, whiff %, hard-hit %, launch angle, pull %, ground-ball % |
| Batting stance | foot separation, stance angle, depth in the box (descriptive only; left blank for switch hitters, who have one row per side) |
| Swing timing | early / late %, under / over the ball % (descriptive only) |

Raw CSVs are not committed; `scripts/run_all.py` downloads them into `data/raw/`.

## Method

* **Features.** Six season averages per hitter, standardized across all seasons together.
* **Clustering.** k-means with 50 random starts. k is chosen from 3–8 by the highest year-to-year Cohen's kappa, with bootstrap agreement (adjusted Rand index), silhouette and Gaussian-mixture BIC reported alongside (`results/results.json`, `k_selection`). Types are ordered by bat speed and named by rule from their centers, so re-runs give the same labels.
* **Stability.** Year-to-year Pearson r for each measure; a transition matrix of types between consecutive seasons; share kept versus the share expected by chance; share kept by quartile of fit clarity (distance to the second-nearest center minus distance to the nearest).
* **Most typical hitters.** For each type, the regulars (300+ PA) closest to the type's center. For each of them, a "typical swing" clip: the ball in play whose pitch-level bat speed, swing length, attack angle, attack direction and swing path tilt sit closest to the hitter's own season averages (distance in units of the hitter's own pitch-to-pitch spread; bunts and the slowest 10% of swings excluded). Clips are linked on Baseball Savant, not rehosted.
* **Prediction.** Hitters with 150+ PA in back-to-back seasons. Linear models for season N+1 from season N, weighted by N+1 PA. Five folds grouped by hitter, repeated 20 times with different splits. Specs: prior stat only; plus swing type; plus the six swing measures; swing type alone.

## Limitations

Found in a December 2026 review and re-checked on `results/hitter_swing_types.csv`. The published method and numbers are unchanged; these are known weak spots.

* **Seasons are standardized together.** League averages drift (mean bat speed 71.15, 71.55, 71.86 mph in 2024–26), so part of the year-to-year type switching is the league moving, not the hitter. With z-scores taken within each season, the year-to-year kappa at k = 4 rises from 0.661 to 0.676 and the type shares stay flat across seasons.
* **k = 4 is not a clear winner.** Resampling hitters (300 bootstraps, labels held fixed), k = 4 had the highest year-to-year kappa in only 55% of resamples (k = 2 in 28%, k = 6 in 10%). Treat four types as a presentation choice.
* **The swing-versus-outcome comparison in Finding 2 uses different samples.** Swing-measure r comes from 796 hitter pairs (100+ competitive swings), outcome r from 603 pairs (150+ PA in both seasons). On the 603-pair sample the swing r values are slightly higher (0.83–0.94), so the conclusion holds, but the two columns are not the same hitters.
* **Small samples count as much as large ones.** Hitter-seasons are not weighted or shrunk by swing count. Back-to-back pairs where the smaller season has 250 or fewer competitive swings keep their type 68% of the time, against 77% for pairs with more, so part of the type switching is sampling noise.
* The case for four types is modest. Its year-to-year kappa (0.661) is only slightly above k = 2 (0.646) and k = 6 (0.638), and it is measured on the same data used to fit the types.
* At four types, refits on resampled data agree with the full fit at ARI 0.60, so the borders between types move. Read the fit clarity alongside the label.
* Bat speed and swing length are partly talent, so the biggest split is swing size. Clustering on shape alone is a natural follow-up.
* Swing path tilt depends on pitch height; attack direction and contact depth depend on pitch location and timing.
* Types are fit on all seasons at once, so the stability test asks whether a hitter lands in the same region of one shared map.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_all.py            # download (first run), analyze, build site/index.html
python scripts/run_all.py --refresh  # re-download from Savant
python scripts/run_all.py --videos   # also pick a typical-swing video for each most typical hitter
pytest                               # unit tests on synthetic data
```

Outputs: `results/results.json` (all summary numbers), `results/hitter_swing_types.csv` (every hitter-season with type, fit, percentiles and closest comps), `site/index.html` (self-contained results page).

## Layout

```
src/swing_archetypes/
  fetch.py      download Savant leaderboards
  data.py       merge boards into one hitter-season table
  cluster.py    choose k, fit k-means, name types
  stability.py  year-to-year carryover and type transitions
  predict.py    next-season prediction tests
  report.py     run everything, write results/
  site.py       build the static results page
  video.py      pick one typical swing on video per most typical hitter
scripts/run_all.py
notebooks/swing_archetypes.ipynb
tests/
```

Code: MIT. Data belongs to MLB Advanced Media; this project uses it for non-commercial research.
