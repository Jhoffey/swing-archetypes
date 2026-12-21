"""Build the static results page (one self-contained HTML file).

The page uses the portfolio's stylesheet (vendored in site/site.css and inlined
here) so it drops into jhoffey.github.io unchanged, and it embeds the results
and hitter table as JSON so it needs no server.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FEATURES

REPO_URL = "https://github.com/Jhoffey/swing-archetypes"
HITTER_OUTCOMES = ["woba", "xwoba", "barrel_rate", "k_rate", "whiff_rate"]


def _r(x, nd=3):
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), nd)


def _hitter_records(hitters: pd.DataFrame) -> list[dict]:
    margin_pct = hitters["margin"].rank(pct=True)
    recs = []
    for (i, row), mp in zip(hitters.iterrows(), margin_pct):
        rec = {
            "id": int(row["player_id"]), "n": row["name"], "s": int(row["season"]),
            "b": row["bats"], "t": int(row["swing_type"]), "fit": _r(mp, 2),
            "pa": None if pd.isna(row["pa"]) else int(row["pa"]),
            "sw": int(row["swings"]),
            "m": {f: _r(row[f], 2) for f in FEATURES},
            "p": {f: None if pd.isna(row[f + "_pct"]) else int(row[f + "_pct"]) for f in FEATURES},
            "o": {o: _r(row[o], 3) for o in HITTER_OUTCOMES},
            "c": list(row["comps"]),
        }
        recs.append(rec)
    return recs


def _json_for_script(obj) -> str:
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def build_site(results: dict, hitters: pd.DataFrame, out_path: Path,
               repo_url: str = REPO_URL, videos: dict | None = None) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    css = (Path(__file__).resolve().parents[2] / "site" / "site.css").read_text()
    html = (TEMPLATE
            .replace("/*SITE_CSS*/", css)
            .replace("__RESULTS__", _json_for_script(results))
            .replace("__HITTERS__", _json_for_script(_hitter_records(hitters)))
            .replace("__VIDEOS__", _json_for_script(videos or {}))
            .replace("__REPO__", repo_url)
            .replace("__BUILT__", date.today().strftime("%B %Y")))
    out_path.write_text(html, encoding="utf-8")
    return out_path


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Grouping MLB hitters into swing types with Statcast bat tracking: how stable the types are and what they predict.">
<title>Swing types from MLB bat tracking · Jason Hoffmann</title>
<meta property="og:type" content="article">
<meta property="og:site_name" content="Jason Hoffmann Baseball Analytics">
<meta property="og:title" content="Swing types from MLB bat tracking · Jason Hoffmann">
<meta property="og:description" content="Grouping MLB hitters into swing types with Statcast bat tracking: how stable the types are and what they predict.">
<meta property="og:url" content="https://jhoffey.github.io/research/swing-types/">
<meta property="og:image" content="https://jhoffey.github.io/assets/img/headshot.jpg">
<meta name="twitter:card" content="summary">
<link rel="icon" type="image/jpeg" href="../../assets/img/headshot.jpg">
<link rel="apple-touch-icon" href="../../assets/img/headshot.jpg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/*SITE_CSS*/

/* Page-specific: swing types. Type identity uses the first four categorical
   slots in fixed order; above/below-average bars use the blue/red diverging pair. */
.viz-root {
  --t0: #257de0; --t1: #f47230; --t2: #00b894; --t3: #f2a600;
  --pos: #2370cd; --neg: #ec4647; --mid: #efefef;
  --seq-lo: #cce3fd; --seq-hi: #0f4a96;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    --t0: #338ced; --t1: #e76624; --t2: #00a888; --t3: #d28e05;
    --pos: #338ced; --neg: #eb6263; --mid: #383838;
    --seq-lo: #1d2a3a; --seq-hi: #6aabf1;
  }
}
:root[data-theme="dark"] .viz-root {
  --t0: #338ced; --t1: #e76624; --t2: #00a888; --t3: #d28e05;
  --pos: #338ced; --neg: #eb6263; --mid: #383838;
  --seq-lo: #1d2a3a; --seq-hi: #6aabf1;
}
.page-main { display: grid; grid-template-columns: minmax(0, 1fr); gap: 44px; min-width: 0; }
.wide { min-width: 0; }
.wide { max-width: 1080px; }
.types { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 480px), 1fr)); gap: 14px; margin: 14px 0; }
.type { background: var(--surface); border: 1px solid var(--line); border-top: 4px solid var(--tc); padding: 16px; display: grid; gap: 10px; align-content: start; min-width: 0; }
.type h3 { margin: 0; display: flex; align-items: center; gap: 8px; }
.type p { margin: 0; font-size: .9rem; }
.type .ex { font-size: .85rem; color: var(--muted); }
.typical { margin: 0; padding-left: 20px; font-size: .88rem; display: grid; gap: 3px; }
.typical li { padding-left: 2px; }
.typical .d { font-family: var(--mono); font-size: .72rem; color: var(--muted); }
.vid { font-family: var(--mono); font-size: .75rem; white-space: nowrap; margin-left: 6px; }
.typ-h { font-family: var(--mono); font-size: .68rem; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.chip { display: inline-block; width: 12px; height: 12px; border-radius: 3px; background: var(--tc); flex: none; }
.tchip { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }
.zrows { display: grid; gap: 4px; }
.zrow { display: grid; grid-template-columns: 130px 1fr 58px; align-items: center; gap: 8px; font-size: .8rem; }
.zrow .lab { color: var(--muted); }
.zrow .v { font-family: var(--mono); text-align: right; font-size: .75rem; }
.ztrack { position: relative; height: 12px; background: linear-gradient(90deg, transparent calc(50% - 1px), var(--line) calc(50% - 1px), var(--line) calc(50% + 1px), transparent calc(50% + 1px)); }
.zbar { position: absolute; top: 1px; height: 10px; border-radius: 4px; }
.stats { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 6px; }
.stat { background: var(--bg); padding: 6px 8px; display: grid; gap: 0; }
.stat .k { font-family: var(--mono); font-size: .65rem; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.stat .v { font-family: var(--mono); font-size: .95rem; font-variant-numeric: tabular-nums; }
.lookup { background: var(--surface); border: 1px solid var(--line); padding: 16px; display: grid; gap: 14px; margin: 14px 0; }
.lookup .ctl { display: flex; gap: 10px; flex-wrap: wrap; align-items: end; }
.lookup label { display: grid; gap: 4px; font-family: var(--mono); font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
.lookup input, .lookup select { font: inherit; font-size: .95rem; padding: 7px 10px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); min-width: 0; text-transform: none; letter-spacing: 0; }
.lookup input { width: min(320px, 70vw); }
.hcard { display: grid; gap: 12px; }
.hcard .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
.hcard h3 { margin: 0; }
.prow { display: grid; grid-template-columns: 150px 1fr 110px; align-items: center; gap: 10px; font-size: .85rem; }
.prow .lab { color: var(--muted); }
.prow .v { font-family: var(--mono); font-size: .78rem; text-align: right; white-space: nowrap; }
.ptrack { height: 10px; background: var(--bg); border-radius: 4px; position: relative; }
.pbar { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; background: var(--pos); }
.hist { display: flex; gap: 8px; flex-wrap: wrap; font-size: .85rem; }
.hist span { border: 1px solid var(--line); padding: 3px 8px; display: inline-flex; gap: 6px; align-items: center; }
.muted { color: var(--muted); }
.hbars { display: grid; gap: 6px; margin: 8px 0; }
.hbar { display: grid; grid-template-columns: 150px 1fr 60px; gap: 10px; align-items: center; font-size: .85rem; }
.hbar .track { height: 14px; position: relative; }
.hbar .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 0 4px 4px 0; background: var(--pos); }
.hbar .v { font-family: var(--mono); font-size: .78rem; text-align: right; }
.hbar .ref { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--ink); }
.legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: .8rem; color: var(--muted); margin: 4px 0; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin-right: 6px; }
.gbars { display: grid; gap: 10px; margin: 8px 0; }
.grow { display: grid; grid-template-columns: 110px 1fr; gap: 10px; align-items: center; font-size: .85rem; }
.gpair { display: grid; gap: 2px; }
.gline { display: grid; grid-template-columns: 1fr 64px; gap: 8px; align-items: center; }
.gtrack { height: 12px; position: relative; background: linear-gradient(90deg, var(--line) 0 2px, transparent 2px); }
.gfill { position: absolute; top: 0; bottom: 0; border-radius: 0 4px 4px 0; }
.gline .v { font-family: var(--mono); font-size: .75rem; text-align: right; }
.matrix td, .matrix th { text-align: center; }
.matrix td.cell { font-family: var(--mono); min-width: 64px; }
.matrix th.rowh { text-align: left; }
[data-tip]:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
#tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink); border: 1px solid var(--line); padding: 6px 9px; font-size: .8rem; box-shadow: 0 2px 8px rgba(0,0,0,.15); max-width: 260px; display: none; }
@media (max-width: 560px) {
  .zrow { grid-template-columns: 100px 1fr 50px; }
  .prow { grid-template-columns: 100px 1fr 90px; }
  .hbar { grid-template-columns: 110px 1fr 50px; }
  .stats { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
</style>
</head>
<body class="viz-root">
<div class="wrap">
  <div class="top"><a href="../../">← Jason Hoffmann · portfolio</a>
    <nav><a href="../../research/">Research</a><a href="__REPO__">Code</a><a href="../../#about">Contact</a></nav></div>
  <main class="page-main">
<div class="article">

<div class="eyebrow"><span class="seam"></span>Research · __BUILT__</div>
<h1>Swing types from MLB bat tracking</h1>
<p class="lede" id="lede"></p>

<div class="toc"><b>On this page</b><ol>
<li><a href="#summary">Summary</a></li>
<li><a href="#types">The swing types</a></li>
<li><a href="#lookup">Look up a hitter</a></li>
<li><a href="#stability">Do hitters keep their type?</a></li>
<li><a href="#predict">What a swing type predicts</a></li>
<li><a href="#method">Method and limits</a></li></ol></div>

<h2 id="summary">Summary</h2>
<ul id="summary-list"></ul>

<h2 id="types">The swing types</h2>
<p id="types-intro"></p>
</div>
<div class="article wide"><div class="types" id="type-cards"></div></div>
<div class="article">
<p class="cap">Bars show how far each type's average sits from the league average, in standard deviations (SD). Blue is above average, red below. Attack direction is negative toward the pull side; contact point depth is larger when the ball is met farther out in front.</p>
<div class="tbl"><table id="profile-table"></table></div>
<p class="cap">Averages are weighted by plate appearances for results and by competitive swings for swing measures. Stance and timing come from Savant's batting-stance and swing-timing boards. Timing is missing for about 30% of hitter-seasons, and stance is left blank for switch hitters, whose two sides can't be pooled.</p>

<h2 id="lookup">Look up a hitter</h2>
<p>Type a name to see a hitter's swing type, how clearly they fit it, where each measure ranks among hitters with 100+ competitive swings that season, and the three hitters with the most similar swings. Accents are optional.</p>
<div class="lookup">
  <div class="ctl">
    <label>Hitter<input id="q" list="names" placeholder="e.g. Aaron Judge" autocomplete="off"></label>
    <label>Season<select id="season"></select></label>
  </div>
  <datalist id="names"></datalist>
  <div id="hcard" class="hcard"><p class="muted">Pick a hitter above.</p></div>
</div>

<h2 id="stability">Do hitters keep their type?</h2>
<p id="carry-intro"></p>
<div class="chart"><div class="t">Year-to-year correlation of each swing measure</div><div class="s" id="carry-sub"></div><div class="hbars" id="carry-bars"></div></div>
<p id="kept-text"></p>
<div class="chart"><div class="t">Share who keep their type the next season, by how clearly they fit it</div><div class="s">Hitters split into four equal groups by how much closer they are to their own type's center than to the next closest. The black line marks the share expected by chance.</div><div class="hbars" id="fit-bars"></div></div>
<h3>Where hitters go the next season</h3>
<p class="cap">Rows are the season-N type, columns the season N+1 type. Darker cells hold more hitters.</p>
<div class="tbl"><table class="matrix" id="matrix"></table></div>

<h2 id="predict">What a swing type predicts</h2>
<p id="predict-intro"></p>
<div class="chart"><div class="t">Gain in next-season R² over a hitter's own prior-season stat</div><div class="s">Out-of-sample, hitters grouped into folds so no hitter is in training and test data at once. Averaged over repeated fold splits. A negative value means the extra inputs made predictions worse, and shows no bar.</div>
<div class="legend"><span><i style="background:var(--t0)"></i>Add swing type</span><span><i style="background:var(--t1)"></i>Add the six swing measures</span></div>
<div class="gbars" id="gain-bars"></div></div>
<div class="tbl"><table id="pred-table"></table></div>
<h3>When a swing changes, do results follow?</h3>
<p id="change-intro"></p>
<div class="tbl"><table id="change-table"></table></div>

<h2 id="method">Method and limits</h2>
<ul id="method-list"></ul>
<h3>Choosing the number of types</h3>
<div class="tbl"><table id="k-table"></table></div>
<p class="cap">Year-to-year kappa measures how often hitters keep their type beyond what chance alone would give (0 = chance, 1 = always). Bootstrap agreement compares fits on resampled data with the full-data fit. The Gaussian-mixture column is the change in BIC against a single cluster; positive means a single cloud fits better.</p>
<p class="cap">Video clips open on Baseball Savant and belong to MLB. Data: <a href="https://baseballsavant.mlb.com/leaderboard/bat-tracking">Baseball Savant</a> bat-tracking, swing-path, batting-stance, swing-timing and custom leaderboards (MLB Advanced Media). Code and full results: <a href="__REPO__">__REPO__</a>.</p>
</div>
</main>
  <footer>Jason Hoffmann · built with Python (pandas, scikit-learn) · data from Baseball Savant</footer>
</div>
<div id="tip" role="tooltip"></div>
<script>
const R = __RESULTS__;
const H = __HITTERS__;
const V = __VIDEOS__;
const F = Object.keys(R.features);
const OUT = {woba: "wOBA", xwoba: "xwOBA", barrel_rate: "Barrel %", k_rate: "K %", whiff_rate: "Whiff %", launch_angle: "Avg launch angle", pull_rate: "Pull %", gb_rate: "Ground-ball %", bb_rate: "BB %", hard_hit_rate: "Hard-hit %"};
const TC = i => `var(--t${i})`;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = x => (x * 100).toFixed(0) + "%";
const fmt = (k, v) => v == null ? "–" : (["woba","xwoba"].includes(k) ? v.toFixed(3).replace(/^0/, "") : v.toFixed(1));
const unitFmt = (f, v) => v == null ? "–" : v.toFixed(f === "swing_length" ? 2 : 1) + " " + R.features[f].unit;
const last = R.seasons[R.seasons.length - 1];

// tooltip: mouse hover, keyboard focus and tap
const tip = $("tip");
let tipFrom = null;  // element whose tip was opened by focus or tap
const showTip = (t, cx, cy) => {
  tip.innerHTML = t.dataset.tip; tip.style.display = "block";
  const x = Math.max(8, Math.min(cx + 14, innerWidth - tip.offsetWidth - 8));
  const y = cy + 14 + tip.offsetHeight > innerHeight - 8 ? cy - tip.offsetHeight - 14 : cy + 14;
  tip.style.left = x + "px"; tip.style.top = Math.max(8, y) + "px";
};
const hideTip = () => { tip.style.display = "none"; tipFrom = null; };
const showTipAt = t => { const b = t.getBoundingClientRect(); tipFrom = t; showTip(t, b.left + Math.min(b.width, 40) / 2, b.bottom - 8); };
document.addEventListener("mousemove", e => {
  const t = e.target.closest("[data-tip]");
  if (t) { tipFrom = null; showTip(t, e.clientX, e.clientY); }
  else if (!tipFrom) tip.style.display = "none";
});
document.addEventListener("focusin", e => { const t = e.target.closest("[data-tip]"); if (t) showTipAt(t); else hideTip(); });
document.addEventListener("focusout", e => { if (e.target === tipFrom) hideTip(); });
document.addEventListener("click", e => {
  const t = e.target.closest("[data-tip]");
  if (t && !t.matches("a, button")) showTipAt(t);
  else if (!t) hideTip();
});
document.addEventListener("keydown", e => { if (e.key === "Escape") hideTip(); });
addEventListener("scroll", () => { if (tipFrom) showTipAt(tipFrom); }, {passive: true});
// make every tooltip reachable by keyboard; bars with no text get the tip as their name
const tipText = s => { const d = document.createElement("div"); d.innerHTML = s.replace(/<br>/g, ", "); return d.textContent; };
const tipify = root => root.querySelectorAll("[data-tip]").forEach(el => {
  if (!el.matches("a[href], button, input, select")) el.tabIndex = 0;
  if (!el.textContent.trim()) { el.setAttribute("role", "img"); el.setAttribute("aria-label", tipText(el.dataset.tip)); }
});

// lede + summary
const tr = R.transitions;
const carry = Object.fromEntries(R.carryover.map(c => [c.feature, c.r_all]));
const rmin = Math.min(...Object.values(carry)), rmax = Math.max(...Object.values(carry));
const oc = Object.fromEntries(R.outcome_carryover.map(c => [c.feature, c.r_all]));
const pr = (t, s) => R.prediction.find(p => p.target === t && p.spec === s);
$("lede").textContent = `I grouped ${R.n_hitters} MLB hitters (${R.n_player_seasons} hitter-seasons, ${R.seasons[0]}–${last}) into ${R.k} swing types using Statcast bat tracking: bat speed, swing length, attack angle, attack direction, swing path tilt and contact point. Then I tested whether hitters keep their type and whether the type says anything about next season.`;
const bestSwing = R.prediction.filter(p => p.spec === "prior + swing").sort((a, b) => b.r2_gain_vs_prior - a.r2_gain_vs_prior)[0];
const maxTypeGain = Math.max(...R.prediction.filter(p => p.spec === "prior + type").map(p => p.r2_gain_vs_prior));
const summary = [
  `<strong>Swings are one continuous cloud, not separate species.</strong> A Gaussian mixture fits best with a single cluster, so the ${R.k} types are a useful map of that cloud rather than natural groups. I picked ${R.k} because it gave the most year-to-year agreement.`,
  `<strong>Swing measures barely move from year to year.</strong> They correlate between r = ${rmin.toFixed(2)} and ${rmax.toFixed(2)} season to season, on par with whiff % (${oc.whiff_rate.toFixed(2)}) and steadier than wOBA (${oc.woba.toFixed(2)}).`,
  `<strong>Most hitters keep their type.</strong> ${pct(tr.kept_share)} have the same type the next season, against ${pct(tr.chance_share)} by chance. Hitters who fit their type clearly keep it ${pct(tr.kept_by_fit_quartile["most clear"])} of the time; hitters near a boundary only ${pct(tr.kept_by_fit_quartile["least clear"])}.`,
  `<strong>The label adds almost nothing to a projection, but the measurements do.</strong> On top of a hitter's own prior-season stat, the type adds at most ${maxTypeGain.toFixed(3)} R². The six raw swing measures add up to ${bestSwing.r2_gain_vs_prior.toFixed(3)} (${OUT[bestSwing.target]}). Types are for describing swings; the numbers are for projecting.`,
];
$("summary-list").innerHTML = summary.map(s => `<li><p>${s}</p></li>`).join("");

// typical-swing video links (Baseball Savant clips)
const vidLink = id => { const v = V[id]; if (!v) return "";
  const tip = `${esc(v.date)} · ${esc(v.pitch)}${v.result ? " · " + esc(v.result) : ""}<br>${Number(v.swing.bat_speed)} mph · ${Number(v.swing.swing_length)} ft · ${Number(v.swing.attack_angle)}° attack angle`;
  return `<a class="vid" href="${esc(v.url)}" target="_blank" rel="noopener" data-tip="${esc(tip)}">▶ swing</a>`; };

// type cards
$("types-intro").textContent = `Each type is named from where its average sits on the six measures. Under each type are the ${last} regulars whose swings sit closest to its center. Click a name to open them in the lookup, or ▶ swing to watch one of their typical swings on Baseball Savant: the ball in play whose bat speed, length, attack angle, attack direction and tilt came closest to that hitter's own season averages.`;
const prof = Object.fromEntries(R.profiles.map(p => [p.swing_type, p]));
$("type-cards").innerHTML = R.types.map(t => {
  const p = prof[t.id];
  const rows = F.map(f => {
    const z = t.center_z[f], w = Math.min(Math.abs(z), 1.5) / 1.5 * 50;
    const style = z >= 0 ? `left:50%;width:${w}%;background:var(--pos)` : `left:${50 - w}%;width:${w}%;background:var(--neg)`;
    return `<div class="zrow"><span class="lab">${R.features[f].label}</span><div class="ztrack"><div class="zbar" style="${style}" data-tip="${esc(R.features[f].label)}: ${unitFmt(f, t.center[f])}<br>${z >= 0 ? "+" : ""}${z.toFixed(2)} SD vs league"></div></div><span class="v">${z >= 0 ? "+" : ""}${z.toFixed(2)}</span></div>`;
  }).join("");
  const stats = ["xwoba", "barrel_rate", "k_rate", "whiff_rate", "pull_rate"].map(k => `<div class="stat"><span class="k">${OUT[k]}</span><span class="v">${fmt(k, p[k])}</span></div>`).join("");
  const typ = ((R.typical[last] || {})[t.name] || []).map(e => `<li><a href="#lookup" data-pick="${e.id}">${esc(e.name)}</a> <span class="d" data-tip="Distance from the type's center, in SD units across the six measures. Smaller = more typical.">${e.dist.toFixed(2)}</span>${vidLink(e.id)}</li>`).join("");
  return `<div class="type" style="--tc:${TC(t.id)}"><h3><span class="chip"></span>${esc(t.name)}</h3><p>${esc(t.blurb)}. ${p.player_seasons} hitter-seasons, ${p.hitters} hitters.</p><div class="zrows">${rows}</div><div class="stats">${stats}</div><div class="typ-h">Most typical ${last} hitters (${R.typical_min_pa}+ PA)</div><ol class="typical">${typ}</ol></div>`;
}).join("");

// profile table
const profCols = [...F, "xwoba", "woba", "barrel_rate", "k_rate", "whiff_rate", "launch_angle", "pull_rate", "gb_rate", ...Object.keys(R.descriptors)];
const withUnit = d => d.unit === "%" ? d.label : `${d.label} (${d.unit})`;
const colLabel = c => R.features[c] ? withUnit(R.features[c]) : R.descriptors[c] ? withUnit(R.descriptors[c]) : OUT[c];
$("profile-table").innerHTML = `<thead><tr><th>Measure</th>${R.types.map(t => `<th><span class="tchip" style="--tc:${TC(t.id)}"><span class="chip"></span>${esc(t.name)}</span></th>`).join("")}</tr></thead><tbody>` +
  profCols.map(c => `<tr><td>${colLabel(c)}</td>${R.types.map(t => `<td class="n">${fmt(c, prof[t.id][c])}</td>`).join("")}</tr>`).join("") + "</tbody>";

// lookup: keyed by player id; names normalized so accents are optional
const norm = x => x.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/\s+/g, " ").trim();
const byId = {};
H.forEach(h => (byId[h.id] = byId[h.id] || []).push(h));
const nameOf = {};
Object.values(byId).forEach(rows => { nameOf[rows[0].id] = rows[rows.length - 1].n; });
const nameCount = {};
Object.values(nameOf).forEach(n => nameCount[norm(n)] = (nameCount[norm(n)] || 0) + 1);
const label = id => {
  const n = nameOf[id];
  if (nameCount[norm(n)] < 2) return n;
  const rows = byId[id];
  return `${n} (bats ${rows[rows.length - 1].b}, ${rows[0].s === rows[rows.length - 1].s ? rows[0].s : rows[0].s + "–" + rows[rows.length - 1].s})`;
};
const idByKey = {};
Object.keys(byId).forEach(id => { idByKey[norm(label(id))] = +id; });
const sortKey = id => { const p = nameOf[id].split(" "); return p[p.length - 1] + " " + nameOf[id]; };
$("names").innerHTML = Object.keys(byId).sort((a, b) => sortKey(a).localeCompare(sortKey(b))).map(id => `<option value="${esc(label(id))}">`).join("");
const fitWord = f => f >= .75 ? "a very clear fit" : f >= .5 ? "a clear fit" : f >= .25 ? "a loose fit" : "near the boundary with another type";
const ord = v => { const n = Math.max(1, Math.round(v)), t = n % 100; return n + ((t >= 11 && t <= 13) ? "th" : ({1: "st", 2: "nd", 3: "rd"}[n % 10] || "th")); };
let shownId = null;
function showHitter() {
  const id = idByKey[norm($("q").value)];
  if (id == null) {
    if (nameCount[norm($("q").value)] > 1) { $("hcard").innerHTML = `<p class="muted">More than one hitter has this name. Pick one from the list.</p>`; shownId = null; }
    else if (norm($("q").value).length > 2) { $("hcard").innerHTML = `<p class="muted">No match yet. Pick a name from the list; hitters need 100 competitive swings in a season to appear.</p>`; shownId = null; }
    return;
  }
  const rows = byId[id].slice().sort((a, b) => a.s - b.s);
  const sel = $("season");
  const prev = shownId === id ? +sel.value : NaN;
  shownId = id;
  sel.innerHTML = rows.map(r => `<option value="${r.s}">${r.s}</option>`).join("");
  const h = rows.find(r => r.s === prev) || rows[rows.length - 1];
  sel.value = h.s;
  const t = R.types[h.t];
  const prow = F.map(f => `<div class="prow"><span class="lab">${R.features[f].label}</span><div class="ptrack"><div class="pbar" style="width:${h.p[f]}%" data-tip="${esc(R.features[f].label)}: ${unitFmt(f, h.m[f])}<br>${ord(h.p[f])} percentile, ${h.s}"></div></div><span class="v">${unitFmt(f, h.m[f])} · ${ord(h.p[f])}</span></div>`).join("");
  const stats = ["xwoba", "woba", "barrel_rate", "k_rate", "whiff_rate"].map(k => `<div class="stat"><span class="k">${OUT[k]}</span><span class="v">${fmt(k, h.o[k])}</span></div>`).join("");
  const hist = rows.map(r => `<span><span class="chip" style="--tc:${TC(r.t)}"></span>${r.s}: ${esc(R.types[r.t].name)}</span>`).join("");
  const bats = h.b === "S" ? "switch hitter" : "bats " + h.b;
  $("hcard").innerHTML = `<div class="head"><h3>${esc(nameOf[id])} <span class="muted" style="font-size:.9rem">${h.s} · ${bats} · ${h.sw} competitive swings${h.pa ? " · " + h.pa + " PA" : ""}</span></h3></div>
    <p><span class="tchip" style="--tc:${TC(h.t)}"><span class="chip"></span>${esc(t.name)}</span>: ${fitWord(h.fit)}.${V[id] && V[id].season === h.s ? " " + vidLink(id) : ""}</p>
    <div class="muted" style="font-size:.8rem">Measure and percentile among hitters with 100+ competitive swings that season</div>
    <div>${prow}</div>
    <div class="stats">${stats}</div>
    <p style="font-size:.9rem"><b>Most similar swings in ${h.s}:</b> ${h.c.map(c => `<a href="#lookup" data-id="${c}">${esc(label(c))}</a>`).join(", ")}</p>
    <div class="hist">${hist}</div>`;
  tipify($("hcard"));
}
$("type-cards").addEventListener("click", e => { const a = e.target.closest("[data-pick]"); if (a) { e.preventDefault(); shownId = null; $("q").value = label(+a.dataset.pick); showHitter(); $("lookup").scrollIntoView({behavior: "smooth"}); } });
$("q").addEventListener("input", showHitter);
$("season").addEventListener("change", showHitter);
$("hcard").addEventListener("click", e => { const a = e.target.closest("[data-id]"); if (a) { e.preventDefault(); $("q").value = label(+a.dataset.id); showHitter(); } });
const seed = H.filter(h => h.s === last).sort((a, b) => (b.pa || 0) - (a.pa || 0))[0];
if (seed) { $("q").value = label(seed.id); showHitter(); }

// stability
$("carry-intro").textContent = `Before asking whether types last, check the measures underneath them. Each bar is the correlation between a hitter's value in one season and the next, across ${R.carryover[0].pairs} back-to-back hitter-seasons.`;
$("carry-sub").textContent = `Pearson r, both season pairs combined. 1.0 would mean a hitter's value never changes relative to the league. For comparison (150+ PA both seasons): whiff % ${oc.whiff_rate.toFixed(2)}, K % ${oc.k_rate.toFixed(2)}, barrel % ${oc.barrel_rate.toFixed(2)}, xwOBA ${oc.xwoba.toFixed(2)}, wOBA ${oc.woba.toFixed(2)}.`;
$("carry-bars").innerHTML = R.carryover.map(c => `<div class="hbar"><span>${R.features[c.feature].label}</span><div class="track"><div class="fill" style="width:${c.r_all * 100}%" data-tip="${esc(R.features[c.feature].label)}<br>r = ${c.r_all.toFixed(3)} (${Object.keys(c).filter(k => k.startsWith("r_2")).map(k => k.slice(2).replace("_", "→") + ": " + c[k].toFixed(2)).join(", ")})"></div></div><span class="v">${c.r_all.toFixed(2)}</span></div>`).join("");
$("kept-text").innerHTML = `Types hold up too. Of ${tr.pairs} back-to-back hitter-seasons, ${pct(tr.kept_share)} kept the same type, against ${pct(tr.chance_share)} expected by chance. Each type keeps between ${pct(Math.min(...Object.values(tr.kept_by_type)))} and ${pct(Math.max(...Object.values(tr.kept_by_type)))} of its hitters. Most moves come from hitters who sat near a boundary to begin with:`;
const fq = tr.kept_by_fit_quartile;
$("fit-bars").innerHTML = Object.entries(fq).map(([q, v]) => `<div class="hbar"><span>${q === "least clear" ? "Least clear fit" : q === "most clear" ? "Clearest fit" : q + " quarter"}</span><div class="track"><div class="fill" style="width:${v * 100}%" data-tip="${pct(v)} kept their type"></div><div class="ref" style="left:${tr.chance_share * 100}%" data-tip="Chance: ${pct(tr.chance_share)}"></div></div><span class="v">${pct(v)}</span></div>`).join("");
const mx = Math.max(...tr.matrix.flat());
// Text on a matrix cell: the theme's ink or background colour, white or black,
// whichever contrasts most with the cell's actual colour (the same oklab
// color-mix of --seq-hi and --seq-lo that the CSS paints).
const hexRgb = h => { h = h.trim().replace("#", ""); if (h.length === 3) h = h.replace(/./g, c => c + c); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16) / 255); };
const toLin = c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
const toGam = c => c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
const rgbOklab = rgb => { const [r, g, b] = rgb.map(toLin);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s]; };
const oklabRgb = ([L, A, B]) => { const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3, m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3, s = (L - 0.0894841775 * A - 1.2914855480 * B) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s].map(c => Math.min(1, Math.max(0, toGam(c)))); };
const lum = rgb => { const [r, g, b] = rgb.map(toLin); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const contrast = (x, y) => { const a = lum(x), b = lum(y); return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); };
function cellInk(p) {
  const cs = getComputedStyle(document.body), hi = rgbOklab(hexRgb(cs.getPropertyValue("--seq-hi"))), lo = rgbOklab(hexRgb(cs.getPropertyValue("--seq-lo")));
  const bg = oklabRgb(hi.map((v, i) => v * p + lo[i] * (1 - p)));
  const opts = [["#fff", [1, 1, 1]], ["var(--ink)", hexRgb(cs.getPropertyValue("--ink"))], ["var(--bg)", hexRgb(cs.getPropertyValue("--bg"))], ["#000", [0, 0, 0]]];
  return opts.reduce((best, o) => contrast(bg, o[1]) > contrast(bg, best[1]) ? o : best)[0];
}
const paintMatrix = () => document.querySelectorAll("#matrix td.cell").forEach(td => { td.style.color = cellInk(+td.dataset.mix / 100); });
$("matrix").innerHTML = `<thead><tr><th class="rowh">From \\ to</th>${R.types.map(t => `<th><span class="tchip" style="--tc:${TC(t.id)}"><span class="chip"></span>${esc(t.name)}</span></th>`).join("")}<th>Kept</th></tr></thead><tbody>` +
  tr.matrix.map((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    return `<tr><th class="rowh"><span class="tchip" style="--tc:${TC(i)}"><span class="chip"></span>${esc(R.types[i].name)}</span></th>` +
      row.map((v, j) => { const mix = Math.round(v / mx * 85); return `<td class="cell" data-mix="${mix}" style="background:color-mix(in oklab, var(--seq-hi) ${mix}%, var(--seq-lo))" data-tip="${esc(R.types[i].name)} → ${esc(R.types[j].name)}<br>${v} hitters (${pct(v / tot)} of row)">${v}</td>`; }).join("") +
      `<td class="n">${pct(row[i] / tot)}</td></tr>`;
  }).join("") + "</tbody>";
paintMatrix();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paintMatrix);
new MutationObserver(paintMatrix).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

// prediction
const tgts = [...new Set(R.prediction.map(p => p.target))];
const n = R.prediction[0].n;
$("predict-intro").innerHTML = `For ${n} back-to-back hitter-season pairs (${R.prediction[0].hitters} hitters) with at least 150 PA in both seasons, I predicted next season's results from this season's. The baseline uses only the hitter's own prior-season value of the same stat. Then I added either the swing type or the six raw swing measures, and checked how much the out-of-sample R² improved.`;
const gmax = Math.max(...R.prediction.filter(p => p.spec !== "prior" && p.spec !== "type only").map(p => Math.abs(p.r2_gain_vs_prior)), 0.01);
$("gain-bars").innerHTML = tgts.map(t => {
  const line = (spec, ci, lab) => { const p = pr(t, spec), g = p.r2_gain_vs_prior, w = Math.max(g, 0) / gmax * 100;
    return `<div class="gline"><div class="gtrack"><div class="gfill" style="left:0;width:${w}%;background:${TC(ci)}" data-tip="${OUT[t]}: ${lab}<br>R² ${pr(t, "prior").r2.toFixed(3)} → ${p.r2.toFixed(3)} (${g >= 0 ? "+" : ""}${g.toFixed(4)})<br>Gain positive in ${pct(p.gain_positive_share)} of fold splits"></div></div><span class="v">${g >= 0 ? "+" : ""}${g.toFixed(3)}</span></div>`; };
  return `<div class="grow"><span>${OUT[t]}</span><div class="gpair">${line("prior + type", 0, "add swing type")}${line("prior + swing", 1, "add six swing measures")}</div></div>`;
}).join("");
const specLab = {"prior": "Prior-season stat", "prior + type": "+ swing type", "prior + swing": "+ six swing measures", "type only": "Swing type alone"};
$("pred-table").innerHTML = `<thead><tr><th>Next-season target</th>${Object.values(specLab).map(s => `<th>${s}</th>`).join("")}</tr></thead><tbody>` +
  tgts.map(t => `<tr><td>${OUT[t]}</td>${Object.keys(specLab).map(s => `<td class="n">${pr(t, s).r2.toFixed(3)}</td>`).join("")}</tr>`).join("") + `</tbody>`;
$("change-intro").textContent = "Among the same hitters, I compared each year-over-year change in a swing measure with the change in a related result. These are correlations within the same seasons, so they show what moves together, not what causes what.";
$("change-table").innerHTML = `<thead><tr><th>Change in</th><th>Change in</th><th>r</th><th>Per 1 unit of swing change</th></tr></thead><tbody>` +
  R.changes.map(c => `<tr><td>${R.features[c.feature].label}</td><td>${OUT[c.outcome]}</td><td class="n">${c.r.toFixed(2)}</td><td class="n">${c.slope >= 0 ? "+" : ""}${["woba","xwoba"].includes(c.outcome) ? (c.slope * 1000).toFixed(0) + " pts" : c.slope.toFixed(2)} per ${R.features[c.feature].unit}</td></tr>`).join("") + `</tbody>`;

// method
const method = [
  `Hitter-seasons with at least 100 competitive swings on Savant's bat-tracking boards, ${R.seasons[0]}–${last} regular seasons. Results come from Savant's custom leaderboard.`,
  `The six measures are standardized across all seasons together, then grouped with k-means (50 random starts). Types are ordered by bat speed and named by rule from their averages, so a re-run gives the same names.`,
  `Types are fit on all seasons at once, so the year-to-year test asks whether a hitter lands in the same region of one shared map, not whether a fresh clustering would agree.`,
  `The case for ${R.k} types is modest: its year-to-year kappa is only slightly above the alternatives, and it is measured on the same data used to fit the types.`,
  `The borders between types are soft. At ${R.k} types, refits on resampled data agree with the full-data fit at ${R.k_selection.find(s => s.k === R.k).bootstrap_ari.toFixed(2)} (adjusted Rand index), so read a hitter's fit clarity alongside the label.`,
  `Bat speed is partly talent rather than style, so the biggest split is fast-and-long against slow-and-short. Clustering on shape alone (without bat speed and length) is a natural next step.`,
  `Swing path tilt depends on pitch height, and attack direction and contact depth depend on pitch location and timing, so each partly reflects how a hitter was pitched.`,
  `The change-versus-change table is correlational. Better contact can raise measured bat speed on competitive swings, so the arrow can point both ways.`,
];
$("method-list").innerHTML = method.map(m => `<li><p>${m}</p></li>`).join("");
tipify(document);
$("k-table").innerHTML = `<thead><tr><th>Types (k)</th><th>Keep type</th><th>Year-to-year kappa</th><th>Bootstrap agreement</th><th>Silhouette</th><th>Mixture BIC vs 1</th></tr></thead><tbody>` +
  R.k_selection.map(s => `<tr${s.k === R.k ? ' style="background:var(--accent-soft)"' : ""}><td class="n">${s.k}${s.k === R.k ? " ✓" : ""}</td><td class="n">${pct(s.yoy_same_type)}</td><td class="n">${s.yoy_kappa.toFixed(3)}</td><td class="n">${s.bootstrap_ari.toFixed(2)}</td><td class="n">${s.silhouette.toFixed(3)}</td><td class="n">+${s.gmm_bic_vs_one_cluster.toFixed(0)}</td></tr>`).join("") + "</tbody>";
</script>
</body>
</html>
"""
