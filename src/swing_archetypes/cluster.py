"""Fit swing types (k-means on standardized swing features) and name them.

Model choice, in brief: a Gaussian mixture's BIC prefers a single component,
which says hitter swings form one continuous cloud, not separate species.
Swing types are therefore a partition of that cloud chosen for usefulness.
We pick k by how well types hold up year to year (Cohen's kappa between a
hitter's type in consecutive seasons) and check it with bootstrap agreement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .data import FEATURES

SEED = 2026


@dataclass
class SwingTypeModel:
    """A fitted scaler + k-means, with types ordered and named."""

    features: list[str]
    scaler: StandardScaler
    kmeans: KMeans
    order: np.ndarray            # order[new_label] = kmeans label
    names: list[str] = field(default_factory=list)
    blurbs: list[str] = field(default_factory=list)

    @property
    def k(self) -> int:
        return self.kmeans.n_clusters

    def _z(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(df[self.features].to_numpy(dtype=float))

    def distances(self, df: pd.DataFrame) -> np.ndarray:
        """Distance (in SD units) from each row to each type's center, in type order."""
        d = self.kmeans.transform(self._z(df))
        return d[:, self.order]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.distances(df).argmin(axis=1)

    def margin(self, df: pd.DataFrame) -> np.ndarray:
        """Second-closest minus closest center distance: how clearly a hitter fits."""
        d = np.sort(self.distances(df), axis=1)
        return d[:, 1] - d[:, 0]

    def centers_z(self) -> pd.DataFrame:
        c = self.kmeans.cluster_centers_[self.order]
        return pd.DataFrame(c, columns=self.features)

    def centers_raw(self) -> pd.DataFrame:
        c = self.scaler.inverse_transform(self.kmeans.cluster_centers_[self.order])
        return pd.DataFrame(c, columns=self.features)


def fit_kmeans(df: pd.DataFrame, k: int, features: list[str] | None = None,
               seed: int = SEED) -> SwingTypeModel:
    features = list(features or FEATURES)
    scaler = StandardScaler().fit(df[features].to_numpy(dtype=float))
    km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(
        scaler.transform(df[features].to_numpy(dtype=float)))
    # Order types by bat speed (fastest first) so labels do not depend on the
    # arbitrary order k-means returns.
    speed_idx = features.index("bat_speed") if "bat_speed" in features else 0
    order = np.argsort(-km.cluster_centers_[:, speed_idx], kind="stable")
    model = SwingTypeModel(features, scaler, km, order)
    model.names, model.blurbs = name_types(model.centers_z())
    return model


# ---------------------------------------------------------------- naming

def _size_word(z: pd.Series) -> str | None:
    size = (z["bat_speed"] + z["swing_length"]) / 2
    if size >= 0.4:
        return "Big"
    if size <= -0.4:
        return "Compact"
    return None


def _plane_word(z: pd.Series) -> str | None:
    if z["attack_angle"] >= 0.4 and z["swing_tilt"] >= 0.4:
        return "steep uppercut"
    if z["attack_angle"] >= 0.4:
        return "uppercut"
    if z["attack_angle"] <= -0.4 and z["swing_tilt"] <= -0.4:
        return "flat"
    if z["attack_angle"] <= -0.4:
        return "level"
    if z["swing_tilt"] >= 0.6:
        return "steep"
    if z["swing_tilt"] <= -0.6:
        return "flat-plane"
    return None


def _contact_word(z: pd.Series) -> str | None:
    # contact_depth: bigger = ball met farther out in front of the body.
    # attack_direction: more negative = bat moving toward the pull side.
    # Both point the same way when contact is early, so average them.
    front = (z["contact_depth"] - z["attack_direction"]) / 2
    if front >= 0.5:
        return "out in front"
    if front <= -0.5:
        return "deep contact"
    return None


def _describe(z: pd.Series) -> str:
    parts = []
    labels = {k: v[0].lower() for k, v in FEATURES.items()}
    for feat, val in z.sort_values(key=np.abs, ascending=False).items():
        if abs(val) < 0.4 or len(parts) == 3:
            break
        word = "high" if val > 0 else "low"
        if feat == "attack_direction":
            word = "opposite-field" if val > 0 else "pull-side"
            parts.append(f"{word} attack direction")
            continue
        if feat == "contact_depth":
            parts.append("contact out in front" if val > 0 else "contact deep")
            continue
        parts.append(f"{word} {labels[feat]}")
    return ", ".join(parts).capitalize() if parts else "Close to league average on every measure"


def name_types(centers_z: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Rule-based names from each type's center (in SD units), kept unique."""
    names, blurbs = [], []
    for _, z in centers_z.iterrows():
        shape = " ".join(w for w in (_size_word(z), _plane_word(z)) if w)
        contact = _contact_word(z)
        if shape and contact:
            name = f"{shape}, {contact}"
        elif shape:
            name = f"{shape} swing"
        elif contact:
            name = f"Average swing, {contact}"
        else:
            name = "Middle of the pack"
        name = name[0].upper() + name[1:]
        base, n = name, 2
        while name in names:
            name = f"{base} ({n})"
            n += 1
        names.append(name)
        blurbs.append(_describe(z))
    return names, blurbs


# ---------------------------------------------------------------- choosing k

def yoy_kappa(df: pd.DataFrame, labels: np.ndarray) -> tuple[float, float, int]:
    """Agreement of a hitter's type across consecutive seasons.

    Returns (share who keep their type, Cohen's kappa, number of pairs).
    """
    t = df[["player_id", "season"]].assign(t=labels)
    nxt = t.assign(season=t["season"] - 1)
    pairs = t.merge(nxt, on=["player_id", "season"], suffixes=("", "_next"))
    if pairs.empty:
        return float("nan"), float("nan"), 0
    same = float((pairs["t"] == pairs["t_next"]).mean())
    return same, float(cohen_kappa_score(pairs["t"], pairs["t_next"])), len(pairs)


def bootstrap_ari(X: np.ndarray, k: int, n_boot: int = 30, seed: int = SEED) -> float:
    """Mean agreement between the full-data fit and fits on bootstrap resamples."""
    rng = np.random.default_rng(seed)
    ref = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
    scores = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        m = KMeans(n_clusters=k, n_init=5, random_state=seed + b + 1).fit(X[idx])
        scores.append(adjusted_rand_score(ref, m.predict(X)))
    return float(np.mean(scores))


def select_k(df: pd.DataFrame, ks=range(2, 9), features: list[str] | None = None,
             n_boot: int = 30, min_k: int = 3) -> tuple[int, pd.DataFrame]:
    """Score each k and pick the one (>= min_k) with the best year-to-year kappa.

    k = 2 is scored but not eligible: it only splits big swings from small ones.
    """
    features = list(features or FEATURES)
    X = StandardScaler().fit_transform(df[features].to_numpy(dtype=float))
    rows = []
    gmm1 = GaussianMixture(1, covariance_type="full", random_state=SEED).fit(X).bic(X)
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        gmm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=SEED).fit(X)
        same, kappa, n_pairs = yoy_kappa(df, km.labels_)
        rows.append({
            "k": k, "yoy_same_type": same, "yoy_kappa": kappa, "pairs": n_pairs,
            "bootstrap_ari": bootstrap_ari(X, k, n_boot=n_boot),
            "silhouette": float(silhouette_score(X, km.labels_)),
            "gmm_bic_vs_one_cluster": float(gmm.bic(X) - gmm1),
        })
    scores = pd.DataFrame(rows)
    eligible = scores[scores["k"] >= min_k]
    best = int(eligible.loc[eligible["yoy_kappa"].idxmax(), "k"])
    return best, scores
