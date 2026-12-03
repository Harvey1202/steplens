"""Do the failures hold across training runs? (docs/stability.md)

For the tuned Omnivore MLP on the official step split (three training runs: seeds 42, 1 and 2) this
recomputes, from the prediction sets alone, the numbers behind the paper's RQ1 and RQ2:

* the miss rate of every error category, cook and kitchen in each run, and how far the groups spread;
* person 2's error steps: where they come from, which are missed in every run, and the AUC inside them;
* how many of the slice table's slices each run flags (z >= 2) and which are flagged in all three,
  as the tool's *seeds* and *models* columns count them;
* the same count for the other configurations trained three times;
* a sensitivity check that gives the three runs the same overall miss rate;
* every step-split model's category miss rates against its own overall rate;
* how many slices each model of scripts/slice_survival.py tests on validation.

Each model is evaluated at its balanced threshold (max TPR - FPR on its own validation steps), as in the tool.

    python scripts/stability_report.py   # writes docs/stability.md
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from steplens.calibrate import best_threshold  # noqa: E402
from steplens.data import KEY_TO_CAT  # noqa: E402
from steplens.metrics import FLAG_Z, seed_config, slice_table, wilson  # noqa: E402

PRED = ROOT / "data" / "predictions"
OUT = ROOT / "docs" / "stability.md"
STEPS = pd.read_parquet(ROOT / "data" / "processed" / "steps.parquet").set_index("step_key", drop=False)
RECORDINGS = pd.read_parquet(ROOT / "data" / "processed" / "recordings.parquet")
META = {d.name: json.load(open(d / "meta.json")) for d in sorted(PRED.iterdir())
        if (d / "meta.json").exists() and (d / "steps.parquet").exists()}

CONFIG = "omnivore_mlp_video_step_lr1e-4"          # the configuration the paper's RQ1 and RQ2 are about
THREE_RUN_CONFIGS = [CONFIG, "omnivore_transformer_video_step_lr1e-5", "omnivore_mlp_video_step_random_lr1e-4",
                     "slowfast_mlp_video_step_lr1e-4"]
SURVIVAL_MODELS = ["omnivore_mlp_video_step_random_lr1e-4", "omnivore_mlp_video_step_random_lr1e-4-s1",
                   "omnivore_mlp_video_step_random_lr1e-4-s2", CONFIG, "omnivore_transformer_video_step_lr1e-5",
                   "omnivore_transformer_video_recordings", "paper_omnivore_transformer_video_step",
                   "paper_omnivore_mlp_video_recordings"]           # the eight models of scripts/slice_survival.py
SCORED = ["preparation", "measurement", "order", "timing", "technique", "temperature"]  # Missing Step is not scored
MIN_N = 10                                          # groups with fewer test error steps are reported but not ranked
P2, K2, K2Q4 = "person_id=2", "environment_id=2", "environment_id=2 & position_bucket=Q4"


def load(model_id: str, phase: str = "test", threshold: float | None = None):
    """(that phase's steps with the model's score, flagged-as-error mask, threshold).

    Without ``threshold`` the model gets its balanced threshold, chosen on its own validation steps.
    """
    p = pd.read_parquet(PRED / model_id / "steps.parquet").set_index("step_key")
    d = STEPS.loc[p.index].copy()
    d["score"], d["phase"] = p["score"].values, p["phase"].values
    if threshold is None:
        val = d[d["phase"] == "val"]
        threshold = best_threshold(val["has_errors"].values.astype(bool), val["score"].values, "balanced")
    d = d[d["phase"] == phase]
    return d, d["score"] > threshold, threshold


def runs_and_others(model_id: str) -> tuple[list[str], list[str]]:
    """(runs of this configuration, one run of every other configuration on its split), as the tool picks them."""
    split = META[model_id]["split"]
    same = sorted(m for m in META if META[m]["split"] == split and "_cal-" not in m)
    cfg = seed_config(model_id)
    others: dict[str, str] = {}
    for m in same:
        c = seed_config(m)
        if c != cfg and (c not in others or m == c):
            others[c] = m
    return [m for m in same if seed_config(m) == cfg], sorted(others.values())


def flags(model_id: str, phase: str = "test", threshold: float | None = None) -> tuple[pd.DataFrame, set[str]]:
    """(slice table, names of the slices flagged with z >= 2) at the tool's default slice settings."""
    d, pred, _ = load(model_id, phase, threshold)
    tab = slice_table(d, pred)
    return tab, set(tab.loc[tab["z_miss"] >= FLAG_Z, "slice"])


def z_score(rate: float, base: float, n: int) -> float:
    return (rate - base) / np.sqrt(base * (1 - base) / n)


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def group_rates(d: pd.DataFrame, pred: pd.Series, col: str) -> pd.DataFrame:
    """Miss rate of every value of ``col`` among the error steps: columns n, missed, rate."""
    e = d[d["has_errors"].astype(bool)]
    g = (~pred.loc[e.index]).groupby(e[col]).agg(["size", "sum"]).rename(columns={"size": "n", "sum": "missed"})
    g["rate"] = g["missed"] / g["n"]
    return g


def main():
    L: list[str] = []
    runs, others = runs_and_others(CONFIG)
    loaded = [load(r) for r in runs]
    seeds = [META[r]["args"].get("seed", 42) for r in runs]
    overall = [float((~pred[d["has_errors"].astype(bool)]).mean()) for d, pred, _ in loaded]
    n_err = int(loaded[0][0]["has_errors"].sum())
    L += ["# Do the failures hold across training runs?", "",
          f"Configuration `{CONFIG}`: {len(runs)} training runs (seeds {', '.join(map(str, seeds))}), official step split, "
          f"test phase ({len(loaded[0][0])} steps, {n_err} with an error). Each run at its balanced threshold. "
          f"A slice is *flagged* when its miss rate is above the run's overall miss rate with z ≥ {FLAG_Z:g}. "
          "Regenerate with `python scripts/stability_report.py`.", ""]

    # ---- 1. the three runs
    L += ["## 1. Miss rate by error category, cook and kitchen in each run", "",
          "| | " + " | ".join(f"run {i + 1} (seed {s})" for i, s in enumerate(seeds)) + " |",
          "| --- |" + " --- |" * len(runs),
          "| threshold | " + " | ".join(f"{t:.2f}" for _, _, t in loaded) + " |",
          "| overall | " + " | ".join(f"{pct(o)} ({round(o * n_err)}/{n_err})" for o in overall) + " |"]
    cat_rates = []
    for key in SCORED:
        cells, rates = [], []
        for d, pred, _ in loaded:
            m = d[f"err_{key}"].astype(bool)
            rates.append(float((~pred[m]).mean()))
            cells.append(f"{pct(rates[-1])} ({int((~pred[m]).sum())}/{int(m.sum())})")
        cat_rates.append((key, int(m.sum()), rates))
        L.append(f"| {KEY_TO_CAT[key]} | " + " | ".join(cells) + " |")
    big = [c for c in cat_rates if c[1] >= MIN_N]
    L += ["", f"Spread over the groups with at least {MIN_N} test error steps (points = percentage points):", "",
          "| grouping | groups | " + " | ".join(f"run {i + 1}: min–max (range), most missed" for i in range(len(runs))) + " |",
          "| --- | --- |" + " --- |" * len(runs)]
    cells = []
    for i in range(len(runs)):
        r = [(c[2][i], KEY_TO_CAT[c[0]].replace(" Error", "")) for c in big]
        lo, hi = min(r)[0], max(r)[0]
        top = " and ".join(n for v, n in r if round(100 * v) == round(100 * hi))
        cells.append(f"{pct(lo)}–{pct(hi)} ({100 * (hi - lo):.0f} points), {top}")
    L.append(f"| error category | {len(big)} of {len(SCORED)} | " + " | ".join(cells) + " |")
    for col, name in (("person_id", "cook"), ("environment_id", "kitchen")):
        cells, n_big, n_all = [], 0, 0
        for d, pred, _ in loaded:
            g = group_rates(d, pred, col)
            b = g[g["n"] >= MIN_N]
            n_big, n_all = len(b), len(g)
            cells.append(f"{pct(b['rate'].min())}–{pct(b['rate'].max())} ({100 * (b['rate'].max() - b['rate'].min()):.0f} points), "
                         f"{name} {b['rate'].idxmax()}")
        L.append(f"| {name} | {n_big} of {n_all} | " + " | ".join(cells) + " |")

    tabs = [flags(r) for r in runs]
    L += ["", "The three slices the paper follows:", "",
          "| slice | error steps | " + " | ".join(f"run {i + 1}: missed, z" for i in range(len(runs))) + " | flagged in | 95% Wilson interval, run 1 |",
          "| --- | --- |" + " --- |" * len(runs) + " --- | --- |"]
    for name in (P2, K2, K2Q4):
        rows = [tab[tab["slice"] == name].iloc[0] for tab, _ in tabs]
        lo, hi = wilson(int(rows[0]["n_missed"]), int(rows[0]["n_error"]))
        L.append(f"| {name} | {int(rows[0]['n_error'])} | "
                 + " | ".join(f"{pct(r['miss_rate'])} ({int(r['n_missed'])}), z {r['z_miss']:+.1f}" for r in rows)
                 + f" | {sum(name in f for _, f in tabs)} of {len(runs)} runs | {pct(lo)}–{pct(hi)} |")

    # ---- 2. person 2
    d0, _, _ = loaded[0]
    e0 = d0[d0["has_errors"].astype(bool)]
    p2 = e0[e0["person_id"] == 2]
    k2 = e0[e0["environment_id"] == 2]
    missed_in = [set(d.index[(d["person_id"] == 2) & d["has_errors"].astype(bool) & ~pred]) for d, pred, _ in loaded]
    all_missed = set.intersection(*missed_in)
    all_caught = set(p2.index) - set.union(*missed_in)
    recs = RECORDINGS.groupby("person_id")["recording_id"].nunique()
    L += ["", "## 2. Person 2's error steps", "",
          f"* {len(p2)} test error steps, from {p2['recording_id'].nunique()} recordings, {p2['activity_id'].nunique()} recipes and "
          f"{p2['environment_id'].nunique()} kitchens (kitchens {', '.join(map(str, sorted(p2['environment_id'].unique())))}).",
          "* Category labels: " + ", ".join(f"{KEY_TO_CAT[k].replace(' Error', '')} {int(p2[f'err_{k}'].sum())}" for k in SCORED) + ".",
          f"* {int((k2['person_id'] == 2).sum())} of kitchen 2's {len(k2)} test error steps are person 2's.",
          f"* {len(all_missed)} of the {len(p2)} are missed in all {len(runs)} runs and {len(all_caught)} are caught in all {len(runs)}.",
          f"* Recordings per cook in the dataset: {', '.join(f'person {p}: {n}' for p, n in recs.items())} "
          f"(of {len(RECORDINGS)}).", "",
          "AUC of error against normal steps inside person 2's test steps, against the whole test phase:", "",
          "| | " + " | ".join(f"run {i + 1}" for i in range(len(runs))) + " |", "| --- |" + " --- |" * len(runs)]
    inside, whole, fa2, fa = [], [], [], []
    for d, pred, _ in loaded:
        m, y = d["person_id"] == 2, d["has_errors"].astype(bool)
        inside.append(roc_auc_score(y[m], d["score"][m]))
        whole.append(roc_auc_score(y, d["score"]))
        fa2.append(float(pred[m & ~y].mean()))
        fa.append(float(pred[~y].mean()))
    n_p2 = int((loaded[0][0]["person_id"] == 2).sum())
    L += [f"| AUC inside person 2 ({n_p2} steps) | " + " | ".join(f"{a:.2f}" for a in inside) + " |",
          "| AUC, all test steps | " + " | ".join(f"{a:.2f}" for a in whole) + " |",
          "| false alarms, person 2 | " + " | ".join(pct(a) for a in fa2) + " |",
          "| false alarms, all test steps | " + " | ".join(pct(a) for a in fa) + " |"]

    # ---- 3. slices across the three runs
    count = collections.Counter(s for _, f in tabs for s in f)
    dist = collections.Counter(count.values())
    other_flags = {m: flags(m)[1] for m in others}
    L += ["", "## 3. Slices flagged across the three runs", "",
          f"The slice table has {len(tabs[0][0])} slices (single attributes and pairs of recipe, cook, kitchen, duration bucket "
          f"and position bucket, optionally crossed with a category; at least {MIN_N} test error steps). "
          f"{len(count)} are flagged in at least one run: "
          + ", ".join(f"{dist[k]} in exactly {k}" for k in sorted(dist)) + ". "
          f"The *models* column counts {len(others)} other configurations on the same split.", "",
          "| slice flagged in two or more runs | error steps | runs | other models |", "| --- | --- | --- | --- |"]
    for s, k in sorted(count.items(), key=lambda kv: (-kv[1], kv[0])):
        if k >= 2:
            n = int(tabs[0][0].loc[tabs[0][0]["slice"] == s, "n_error"].iloc[0])
            L.append(f"| {s} | {n} | {k} of {len(runs)} | {sum(s in f for f in other_flags.values())} of {len(others)} |")
    L.append(f"| {K2} (for comparison) | {len(k2)} | {count[K2]} of {len(runs)} | "
             f"{sum(K2 in f for f in other_flags.values())} of {len(others)} |")

    # ---- 4. other configurations trained three times
    L += ["", "## 4. Every configuration trained three times", "",
          "| configuration | slices | flagged in ≥1 run | in exactly 1 / 2 / 3 | person 2 | kitchen 2 | kitchen 2 & Q4 | flagged in all three |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cfg in THREE_RUN_CONFIGS:
        rr, _ = runs_and_others(cfg)
        ft = [flags(r) for r in rr]
        c = collections.Counter(s for _, f in ft for s in f)
        dd = collections.Counter(c.values())
        every = sorted(s for s, v in c.items() if v == len(rr))
        L.append(f"| {cfg} | {len(ft[0][0])} | {len(c)} | {dd[1]} / {dd[2]} / {dd[3]} | "
                 + " | ".join(f"{c[s]} of {len(rr)}" for s in (P2, K2, K2Q4)) + f" | {'; '.join(every) or '–'} |")

    # ---- 5. same overall miss rate
    L += ["", "## 5. Sensitivity: the three runs at the same overall miss rate", "",
          "The runs sit at different operating points. Here every run's threshold is set so that it misses the same number "
          "of test error steps (the number one of the runs misses at its own balanced threshold). The thresholds are chosen "
          "on the test steps, so this is a check, not an operating point.", "",
          "| every run misses | kitchen 2: missed (flagged in) | person 2: missed (flagged in) | kitchen 2 & Q4 (flagged in) | flagged in all three |",
          "| --- | --- | --- | --- | --- |"]
    for target in sorted({round(o * n_err) for o in overall}):
        ft = []
        for r in runs:
            d, _, _ = load(r)
            s = np.sort(d.loc[d["has_errors"].astype(bool), "score"].values)
            ft.append(flags(r, threshold=(s[target - 1] + s[target]) / 2))   # exactly `target` error steps at or below it
        c = collections.Counter(s for _, f in ft for s in f)
        cell = lambda name: ", ".join(pct(tab.loc[tab["slice"] == name, "miss_rate"].iloc[0]) for tab, _ in ft) + f" ({c[name]} of {len(runs)})"
        L.append(f"| {target} of {n_err} ({pct(target / n_err)}) | {cell(K2)} | {cell(P2)} | {cell(K2Q4)} | "
                 f"{'; '.join(sorted(s for s, v in c.items() if v == len(runs))) or '–'} |")

    # ---- 6. categories against each model's overall miss rate
    big_keys = [c[0] for c in big]
    L += ["", "## 6. Error categories against each model's own overall miss rate", "",
          f"Official step split, test phase, the {len(big_keys)} categories with at least {MIN_N} test error steps; "
          "z as in the slice table. Models whose balanced threshold flags every step are left out.", "",
          "| model | overall | " + " | ".join(KEY_TO_CAT[k].replace(" Error", "") for k in big_keys) + " | largest \\|z\\| |",
          "| --- | --- |" + " --- |" * len(big_keys) + " --- |"]
    over2: dict[str, list[str]] = {}
    for m in sorted(META):
        if META[m]["split"] != "step" or "_cal-" in m:
            continue
        d, pred, _ = load(m)
        y = d["has_errors"].astype(bool)
        base = float((~pred[y]).mean())
        if base == 0:
            continue
        cells, zs = [], []
        for k in big_keys:
            mk = d[f"err_{k}"].astype(bool)
            rate = float((~pred[mk]).mean())
            zs.append(z_score(rate, base, int(mk.sum())))
            cells.append(f"{pct(rate)} ({zs[-1]:+.1f})")
        over2[m] = [KEY_TO_CAT[k].replace(" Error", "") for k, z in zip(big_keys, zs) if abs(z) >= FLAG_Z]
        L.append(f"| {m} | {pct(base)} | " + " | ".join(cells) + f" | {max(abs(z) for z in zs):.1f} |")
    for backbone in ("omnivore", "slowfast", "imagebind"):
        ms = [m for m in over2 if META[m]["backbone"] == backbone]
        hit = [m for m in ms if over2[m]]
        L.append("")
        L.append(f"{backbone}: {len(hit)} of {len(ms)} prediction sets have a category with |z| ≥ {FLAG_Z:g}"
                 + (": " + "; ".join(f"{m} ({', '.join(over2[m])})" for m in hit) if hit else "") + ".")

    # ---- 7. slices tested on validation
    L += ["", "## 7. Slices tested on validation by the models of the survival analysis", "",
          "Context for docs/slice_survival.md: with this many tests, a one-sided z ≥ 2 flags about 2.3% of them by chance "
          "if they were independent.", "",
          "| model | slices tested on validation | flagged | expected by chance |", "| --- | --- | --- | --- |"]
    for m in SURVIVAL_MODELS:
        tab, f = flags(m, "val")
        L.append(f"| {m} | {len(tab)} | {len(f)} | {0.02275 * len(tab):.1f} |")

    # ---- 8. the prediction sets
    kinds = collections.Counter((META[m]["split"], "authors' checkpoint" if m.startswith("paper_") else
                                 "per-group thresholds (derived)" if "_cal-" in m else "trained by us") for m in META)
    L += ["", "## 8. Prediction sets", "", "| split | kind | sets |", "| --- | --- | --- |"]
    L += [f"| {s} | {k} | {n} |" for (s, k), n in sorted(kinds.items())]
    L.append(f"| all | | {len(META)} |")

    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
