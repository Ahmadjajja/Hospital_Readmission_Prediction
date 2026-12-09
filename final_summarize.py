"""Final report: merge per-seed outputs, run patient bootstraps, write tables and the overlap figure.

Run after run_experiments.py, final_overlap_experiment.py and final_completion_analyses.py.
All intervals are percentile 95% intervals from 1,000 patient-cluster bootstrap
replicates, re-sampled independently within each seed's test set and averaged
over the five seeds, so they describe the reported five-seed means. They are
conditional on the fitted models.

Average precision and ROC-AUC under bootstrap weights are computed with a
pre-sorted, vectorised implementation (Ranked) that reproduces scikit-learn's
weighted average_precision_score and roc_auc_score; check_ranked() asserts this.
"""

import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

import run_experiments as R
from report3_analyses import age_band

OUT, F = R.OUT, R.ROOT / "figures"
SEEDS = [11, 23, 42, 67, 101]
B = 1000
RNG = np.random.default_rng(2026)


class Ranked:
    """Scores sorted once; AP, ROC-AUC and Brier for any non-negative weight vector."""

    def __init__(self, y, p):
        order = np.argsort(-p, kind="mergesort")
        self.order, self.y, self.p = order, y[order].astype(float), p[order]
        self.last = np.r_[np.where(np.diff(self.p) != 0)[0], len(self.p) - 1]  # last index of each distinct score
        self.sq = (p - y) ** 2

    def scores(self, w):
        ws = w[self.order]
        tps = np.cumsum(ws * self.y)[self.last]
        fps = np.cumsum(ws * (1 - self.y))[self.last]
        keep = (tps + fps) > 0
        tps, fps = tps[keep], fps[keep]
        prec = tps / (tps + fps)
        rec = tps / tps[-1]
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        tpr, fpr = np.r_[0.0, rec], np.r_[0.0, fps / fps[-1]]
        auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        brier = float(np.sum(w * self.sq) / np.sum(w))
        return {"ap": ap, "roc_auc": auc, "brier": brier}


def check_ranked():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    p = np.round(rng.random(3000), 2)  # with ties
    w = rng.integers(0, 3, 3000).astype(float)
    s = Ranked(y, p).scores(w)
    assert abs(s["ap"] - average_precision_score(y, p, sample_weight=w)) < 1e-10
    assert abs(s["roc_auc"] - roc_auc_score(y, p, sample_weight=w)) < 1e-10


def merge(name):
    """Concatenate per-seed files written with RUN_SEED, or read the combined file."""
    parts = [OUT / f"{name}_{s}.csv" for s in SEEDS]
    if all(p.exists() for p in parts):
        d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        d.to_csv(OUT / f"{name}.csv", index=False)
        return d
    return pd.read_csv(OUT / f"{name}.csv")


def ci(v):
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


# ---------- 1. Controlled overlap experiment: paired bootstrap on identical test records ----------
def overlap():
    merge("final_overlap_metrics")
    balance = merge("final_overlap_balance")
    data = {s: np.load(OUT / f"final_overlap_preds_{s}.npz") for s in SEEDS}
    models = ["L2", "RF", "LGBM"]
    kinds = ["ap", "roc_auc", "brier"]
    subsets = {"Target repeat patients": lambda d: np.arange(int(d["n_target"])),
               "Single-encounter control": lambda d: np.arange(int(d["n_target"]), len(d["y"])),
               "Targets with 2 encounters": lambda d: np.where(d["target_k"] == 2)[0],
               "Targets with 3+ encounters": lambda d: np.where(d["target_k"] >= 3)[0]}
    rows = []
    for sub, pick in subsets.items():
        ranked = {}
        for s in SEEDS:
            d, i = data[s], pick(data[s])
            for m in models:
                for c in ["seen", "unseen"]:
                    ranked[(s, m, c)] = Ranked(d["y"][i], d[f"{m}_{c}"][i])
        n = {s: len(pick(data[s])) for s in SEEDS}
        point = {(s, m, c): ranked[(s, m, c)].scores(np.ones(n[s])) for s in SEEDS for m in models for c in ["seen", "unseen"]}
        boot = {(m, k): np.zeros(B) for m in models for k in kinds}
        for b in range(B):
            for s in SEEDS:
                # One test encounter per target patient, so encounter re-sampling is patient re-sampling.
                w = np.bincount(RNG.integers(0, n[s], n[s]), minlength=n[s]).astype(float)
                for m in models:
                    a, u = ranked[(s, m, "seen")].scores(w), ranked[(s, m, "unseen")].scores(w)
                    for k in kinds:
                        boot[(m, k)][b] += (a[k] - u[k]) / len(SEEDS)
        for m in models:
            for k in kinds:
                seen = np.array([point[(s, m, "seen")][k] for s in SEEDS])
                unseen = np.array([point[(s, m, "unseen")][k] for s in SEEDS])
                lo, hi = ci(boot[(m, k)])
                rows.append({"subset": sub, "model": m, "metric": k, "seen": seen.mean(), "unseen": unseen.mean(),
                             "difference": (seen - unseen).mean(), "lower": lo, "upper": hi,
                             "seeds_positive": int(((seen - unseen) > 0).sum()),
                             "n_mean": float(np.mean(list(n.values()))),
                             "positives_mean": float(np.mean([data[s]["y"][pick(data[s])].sum() for s in SEEDS]))})
        print("overlap bootstrap done:", sub, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "final_table_overlap.csv", index=False)
    bal = balance.groupby("set").mean(numeric_only=True).drop(columns="seed")
    bal.to_csv(OUT / "final_table_overlap_balance.csv")
    return t, bal


def cluster_boot(defs, models, fname):
    """Patient-cluster bootstrap of five-seed mean AP and ROC-AUC for each subset.

    defs: one dict per seed, {subset name: (prediction frame, boolean mask)}; all subsets of a
    seed share the frame whose patients are re-sampled.
    """
    names = list(defs[0])
    prepared = []
    point = {(nm, m, k): [] for nm in names for m in models for k in ["ap", "roc_auc"]}
    for subs in defs:
        frame = next(iter(subs.values()))[0]
        ids, inv = np.unique(frame.patient_nbr.to_numpy(), return_inverse=True)
        ranked = {}
        for nm, (d, mask) in subs.items():
            for m in models:
                r = Ranked(d.y.to_numpy()[mask], d[m].to_numpy()[mask])
                ranked[(nm, m)] = (r, mask)
                sc = r.scores(np.ones(mask.sum()))
                for k in ["ap", "roc_auc"]:
                    point[(nm, m, k)].append(sc[k])
        prepared.append((ids, inv, ranked))
    boot = {key: np.zeros(B) for key in point}
    for b in range(B):
        for ids, inv, ranked in prepared:
            w = np.bincount(RNG.integers(0, len(ids), len(ids)), minlength=len(ids))[inv].astype(float)
            for (nm, m), (r, mask) in ranked.items():
                sc = r.scores(w[mask])
                for k in ["ap", "roc_auc"]:
                    boot[(nm, m, k)][b] += sc[k] / len(defs)
    rows = []
    for (nm, m, k), v in point.items():
        lo, hi = ci(boot[(nm, m, k)])
        rows.append({"subset": nm, "model": m, "metric": k, "mean": float(np.mean(v)), "lower": lo, "upper": hi})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / fname, index=False)
    print("cluster bootstrap done:", fname, flush=True)
    return t


# ---------- 2. Bootstrap intervals for the seen/unseen breakdown (Table IV) ----------
def table4(df):
    counts = df.groupby("patient_nbr").size()
    repeat = pd.Series(df.patient_nbr.map(counts).to_numpy() > 1, index=df.encounter_id.to_numpy())
    enc_defs, pat_defs = [], []
    for s in SEEDS:
        pe = pd.read_csv(OUT / f"predictions_encounter_{s}.csv.gz")
        pp = pd.read_csv(OUT / f"predictions_patient_{s}.csv.gz")
        for d in (pe, pp):
            d["repeat"] = repeat[d.encounter_id].to_numpy()
        seen = pe.seen_in_training.to_numpy()
        enc_defs.append({"Encounter: all test encounters": (pe, np.ones(len(pe), bool)),
                         "Encounter: seen patients": (pe, seen),
                         "Encounter: unseen patients": (pe, ~seen),
                         "Encounter: unseen, repeat": (pe, ~seen & pe.repeat.to_numpy()),
                         "Encounter: unseen, single": (pe, ~seen & ~pe.repeat.to_numpy())})
        pat_defs.append({"Patient: all test encounters": (pp, np.ones(len(pp), bool)),
                         "Patient: repeat patients": (pp, pp.repeat.to_numpy()),
                         "Patient: single-encounter patients": (pp, ~pp.repeat.to_numpy())})
    t = pd.concat([cluster_boot(enc_defs, ["LGBM", "L2"], "_tmp_a.csv"),
                   cluster_boot(pat_defs, ["LGBM", "L2"], "_tmp_b.csv")], ignore_index=True)
    for f in ["_tmp_a.csv", "_tmp_b.csv"]:
        (OUT / f).unlink()
    t.to_csv(OUT / "final_table_seen_unseen_ci.csv", index=False)
    return t


# ---------- 3. Bootstrap intervals for the subgroups (Table VI) ----------
def table6(df):
    info = df.set_index("encounter_id")[["age", "gender", "race"]]
    defs = []
    for s in SEEDS:
        pp = pd.read_csv(OUT / f"predictions_patient_{s}.csv.gz")
        g = info.loc[pp.encounter_id]
        age = g.age.map(age_band).to_numpy()
        race = g.race.where(g.race.isin(["Caucasian", "AfricanAmerican"]), "Other/unknown").to_numpy()
        gender = g.gender.to_numpy()
        subs = {f"Age {a}": (pp, age == a) for a in ["<50", "50-69", "70+"]}
        subs.update({f"Gender {x}": (pp, gender == x) for x in ["Female", "Male"]})
        subs.update({f"Race {x}": (pp, race == x) for x in ["Caucasian", "AfricanAmerican", "Other/unknown"]})
        defs.append(subs)
    return cluster_boot(defs, ["LGBM", "L2"], "final_table_subgroups_ci.csv")


# ---------- 4. Completion-plan tables ----------
def completion():
    cal = merge("final_subgroup_calibration")
    sm = merge("final_smotenc_half")
    c = cal.groupby(["model", "group"])[["n", "observed", "mean_pred_platt", "mean_pred_uncalibrated", "o_e_ratio",
                                         "slope_platt", "brier_platt"]].agg(["mean", "std"])
    c.columns = ["_".join(x) for x in c.columns]
    c = c.reset_index()
    c.to_csv(OUT / "final_table_subgroup_calibration.csv", index=False)
    s = sm.groupby(["model", "variant"])[["ap", "roc_auc", "brier", "mean_pred", "slope"]].agg(["mean", "std"])
    s.columns = ["_".join(x) for x in s.columns]
    s = s.reset_index()
    s.to_csv(OUT / "final_table_smotenc_half.csv", index=False)
    return c, s


def figure(t):
    """Paired overlap effect with 95% intervals: target repeat patients vs. single-encounter control."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    names = {"L2": "L2 logistic", "RF": "Random forest", "LGBM": "LightGBM"}
    order = ["LGBM", "RF", "L2"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, kind, label in [(axes[0], "ap", "Seen − unseen, AP"), (axes[1], "roc_auc", "Seen − unseen, ROC-AUC")]:
        for j, (sub, col, lab) in enumerate([("Target repeat patients", "#c56634", "Target repeat patients"),
                                            ("Single-encounter control", "#28688a", "Single-encounter control")]):
            d = t[(t.subset == sub) & (t.metric == kind)].set_index("model").loc[order]
            yy = np.arange(3) + (0.14 if j == 0 else -0.14)
            ax.errorbar(d.difference, yy, xerr=[d.difference - d.lower, d.upper - d.difference], fmt="o",
                        color=col, capsize=3, ms=4, label=lab)
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.set_yticks(range(3), [names[m] for m in order])
        ax.set_xlabel(label)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, symmetric=True))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.3f}" if v else "0"))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(F / "final_overlap.pdf")
    fig.savefig(F / "final_overlap.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    check_ranked()
    df, _, _ = R.load()
    t, bal = overlap()
    figure(t)
    table4(df)
    table6(df)
    completion()
    print(t[t.metric.isin(["ap", "roc_auc"])].round(4).to_string(index=False))
    print(bal.round(3).to_string())
