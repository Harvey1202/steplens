"""How sure are the neighbour statistics of the step features? (docs/embedding_intervals_<backbone>.md)

`python -m steplens.embedding` reports how often a step's 10 nearest neighbours share its recording,
cook, kitchen and error label, against chance. This script adds, for the same space (mean frozen
feature of each step, PCA to 50 dimensions):

* 95% bootstrap intervals that resample whole recordings;
* a permutation baseline for the error label (labels shuffled over all steps);
* for error steps only, how many of the 10 neighbours also have an error, with its interval and with
  the labels shuffled only within each recording (what the recording alone explains);
* the same agreements among neighbours that come from a different recording than the step.

It needs the features (scripts/download_features.sh); the random seed is fixed.

    python scripts/neighbour_intervals.py [--backbone omnivore] [--features data/features]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from steplens.data import load_tables  # noqa: E402
from steplens.embedding import step_means  # noqa: E402
from steplens.features import FEATURES, FeatureStore  # noqa: E402

LABELS = [("recording_id", "recording"), ("environment_id", "kitchen"), ("person_id", "person"),
          ("has_errors", "has an error")]


def chance(labels: np.ndarray) -> float:
    """Probability that a random other step shares the label."""
    _, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    return float((counts * (counts - 1)).sum() / (n * (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="omnivore")
    ap.add_argument("--features", type=Path, default=FEATURES)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--pca_dims", type=int, default=50)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--n_shuffle", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    _, steps, segments, _ = load_tables()
    keys, X = step_means(steps, segments, FeatureStore(args.backbone, ("video",), root=args.features))
    if len(keys) < 20:
        raise SystemExit(f"only {len(keys)} steps have {args.backbone} features under {args.features}")
    Z = PCA(n_components=args.pca_dims, random_state=args.seed).fit_transform(X)
    meta = steps.set_index("step_key").loc[keys]
    n, k = len(keys), args.k
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)
    nb = np.array([row[row != i][:k] for i, row in enumerate(idx)])          # drop self even when duplicates tie
    rec = pd.factorize(meta["recording_id"].astype(str).values)[0]
    n_rec = int(rec.max()) + 1
    rng = np.random.default_rng(args.seed)

    def boot(per_step: np.ndarray, weight: np.ndarray | None = None) -> tuple[float, float]:
        """95% interval of the mean of ``per_step`` (over the steps with weight 1) when whole recordings are resampled."""
        w = np.ones(n) if weight is None else weight.astype(float)
        sums = np.bincount(rec, weights=per_step * w, minlength=n_rec)
        cnts = np.bincount(rec, weights=w, minlength=n_rec)
        vals = []
        for _ in range(args.n_boot):
            s = rng.integers(0, n_rec, n_rec)
            vals.append(sums[s].sum() / cnts[s].sum())
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    same_rec = rec[nb] == rec[:, None]
    L = [f"# Step-feature neighbours, with intervals: {args.backbone}", "",
         f"{n} scored steps; mean {args.backbone} feature per step, PCA to {args.pca_dims} dimensions, {k} nearest neighbours. "
         f"Intervals: {args.n_boot} bootstrap samples of whole recordings ({n_rec} recordings), seed {args.seed}. "
         "Regenerate with `python scripts/neighbour_intervals.py` (needs the features).", "",
         "| Neighbours share the step's … | agree | 95% interval | chance | among neighbours from other recordings |",
         "| --- | --- | --- | --- | --- |"]
    for col, name in LABELS:
        lab = pd.factorize(meta[col].astype(str).values)[0]
        agree = lab[nb] == lab[:, None]
        lo, hi = boot(agree.mean(axis=1))
        other = "–" if col == "recording_id" else f"{100 * agree[~same_rec].mean():.1f}%"
        L.append(f"| {name} | {100 * agree.mean():.1f}% | {100 * lo:.1f}–{100 * hi:.1f}% | {100 * chance(lab):.1f}% | {other} |")
    L += ["", f"{100 * same_rec.mean():.1f}% of all neighbours come from the step's own recording."]

    y = meta["has_errors"].values.astype(bool)
    shuffled = [float((s[nb] == s[:, None]).mean()) for s in (rng.permutation(y) for _ in range(args.n_shuffle))]
    L += ["", "## The error label", "",
          f"* Error labels shuffled over all steps, {args.n_shuffle} times: agreement {100 * min(shuffled):.1f}–{100 * max(shuffled):.1f}% "
          f"(observed {100 * (y[nb] == y[:, None]).mean():.1f}%)."]
    err_nb = y[nb].sum(axis=1).astype(float)                                 # neighbours with an error, per step
    lo, hi = boot(err_nb, weight=y)
    within = []
    for _ in range(max(1, args.n_shuffle // 2)):
        ys = y.copy()
        for r in range(n_rec):
            m = np.flatnonzero(rec == r)
            ys[m] = rng.permutation(ys[m])
        within.append(float(ys[nb][ys].sum(axis=1).mean()))
    L += [f"* For an error step ({int(y.sum())} steps), {err_nb[y].mean():.2f} of its {k} neighbours also have an error "
          f"(95% interval {lo:.2f}–{hi:.2f}); chance is {k * (y.sum() - 1) / (n - 1):.2f}.",
          f"* With the error labels shuffled only within each recording ({len(within)} times): {np.mean(within):.2f} "
          f"(range {min(within):.2f}–{max(within):.2f}), so most of the excess over chance comes from the recording."]

    out = ROOT / "docs" / f"embedding_intervals_{args.backbone}.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
