"""Final report: controlled overlap experiment.

Question: holding the test records, model settings, training size and training
composition fixed, does it change a model's scores if *other* encounters of the
test patients are in the training data?

Design (per seed):
1. Repeat patients (>= 2 eligible encounters) are shuffled and split in half.
   Half 1 supplies candidate *target* patients; half 2 supplies candidate
   *substitute* patients.
2. Each target patient has one encounter drawn at random as its test record; its
   other encounters are its *companions*. Each substitute patient has one
   encounter drawn at random and discarded; the rest are its *kept* encounters.
3. Targets and substitutes are matched exactly on (number of eligible
   encounters, number of readmitted companion/kept encounters). Unmatched
   repeat patients go to the shared base training data.
4. 20% of single-encounter patients are held out as a negative-control test set;
   the rest join the shared base training data.
5. Two training sets of identical size and positive count are built:
     SEEN   = base + companions of the targets
     UNSEEN = base + kept encounters of the matched substitutes
6. L2 logistic regression, random forest and LightGBM are fitted with fixed
   settings (the values selected most often in the main run) on each training
   set, and scored on the same test records: one encounter per target patient,
   plus the negative-control single-encounter patients.

Every learned step (scaling, encoding, class weights) is refitted on each
training set. Record-level predictions are written only to local .npz files,
which are git-ignored; final_summarize.py reads them for paired bootstraps.
Run after nothing else: it needs only the data.
"""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "2"
import json, time
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

import run_experiments as R

OUT = R.OUT
SEEDS = R.SEEDS
# Fixed settings: the value each model selected most often across the 10 main-run partitions.
FIXED = {"L2": 1.0, "RF": 5, "LGBM": 31}
CONTROL_FRACTION = 0.2


def build_design(df, y, seed):
    """Return index arrays for the two training sets and the two test sets."""
    rng = np.random.default_rng(seed)
    idx = df.groupby("patient_nbr").indices  # patient -> row positions
    pats = np.array(list(idx))
    sizes = np.array([len(idx[p]) for p in pats])
    repeat, single = pats[sizes > 1], pats[sizes == 1]
    repeat = rng.permutation(repeat)
    half1, half2 = repeat[: len(repeat) // 2], repeat[len(repeat) // 2:]

    def split(p):
        rows = rng.permutation(idx[p])
        return rows[0], rows[1:]  # (held-out or discarded row, remaining rows)

    targets = {}
    for p in half1:
        test_row, comp = split(p)
        targets.setdefault((len(idx[p]), int(y[comp].sum())), []).append((p, test_row, comp))
    subs = {}
    for p in half2:
        _, kept = split(p)
        subs.setdefault((len(idx[p]), int(y[kept].sum())), []).append((p, kept))

    pairs, base_pats = [], []
    for key in sorted(set(targets) | set(subs)):
        t, s = targets.get(key, []), subs.get(key, [])
        m = min(len(t), len(s))
        pairs += list(zip(t[:m], s[:m]))
        base_pats += [x[0] for x in t[m:]] + [x[0] for x in s[m:]]

    single = rng.permutation(single)
    n_ctrl = int(round(CONTROL_FRACTION * len(single)))
    control_pats, base_pats = single[:n_ctrl], np.concatenate([np.array(base_pats), single[n_ctrl:]])

    base = np.concatenate([idx[p] for p in base_pats])
    companions = np.concatenate([t[2] for t, _ in pairs])
    kept = np.concatenate([s[1] for _, s in pairs])
    test_target = np.array([t[1] for t, _ in pairs])
    test_control = np.concatenate([idx[p] for p in control_pats])
    target_k = np.array([len(idx[t[0]]) for t, _ in pairs])

    seen_train = np.concatenate([base, companions])
    unseen_train = np.concatenate([base, kept])

    # Integrity checks.
    pid = df.patient_nbr.to_numpy()
    assert len(seen_train) == len(unseen_train)
    assert y[seen_train].sum() == y[unseen_train].sum()
    assert not set(pid[test_target]) & set(pid[unseen_train]), "unseen training contains a target patient"
    assert set(pid[test_target]) <= set(pid[seen_train]), "a target patient has no companion in seen training"
    assert not set(pid[test_control]) & (set(pid[seen_train]) | set(pid[unseen_train]))
    assert not set(test_target) & set(seen_train)
    return dict(base=base, companions=companions, kept=kept, seen_train=seen_train,
                unseen_train=unseen_train, test_target=test_target, test_control=test_control,
                target_k=target_k)


def describe(df, y, rows, label, seed):
    d = df.iloc[rows]
    return {"seed": seed, "set": label, "encounters": len(rows), "patients": d.patient_nbr.nunique(),
            "positives": int(y[rows].sum()), "prevalence": float(y[rows].mean()),
            "mean_prior_inpatient": float(d.number_inpatient.mean()),
            "mean_time_in_hospital": float(d.time_in_hospital.mean()),
            "share_age_70plus": float(d.age.isin(["[70-80)", "[80-90)", "[90-100)"]).mean())}


def fit_predict(name, Xa, ya, Xb, seed):
    pp = R.preprocessor(Xa)
    A, B = pp.fit_transform(Xa), pp.transform(Xb)
    if name == "RF":
        A, B = A.toarray().astype("float32"), B.toarray().astype("float32")
    m = R.model(name, FIXED[name], seed)
    m.fit(A, ya)
    return m.predict_proba(B)[:, 1]


def run():
    t0 = time.time()
    df, X, y = R.load()
    rows, balance = [], []
    for seed in SEEDS:
        d = build_design(df, y, seed)
        for label in ["base", "companions", "kept", "seen_train", "unseen_train", "test_target", "test_control"]:
            balance.append(describe(df, y, d[label], label, seed))
        test = np.concatenate([d["test_target"], d["test_control"]])
        n_t = len(d["test_target"])
        preds = {}
        for name in FIXED:
            for cond in ["seen", "unseen"]:
                tr = d[f"{cond}_train"]
                preds[f"{name}_{cond}"] = fit_predict(name, X.iloc[tr], y[tr], X.iloc[test], seed)
            print(f"seed {seed} {name} done {time.time()-t0:.0f}s", flush=True)
        yt = y[test]
        for name in FIXED:
            for cond in ["seen", "unseen"]:
                p = preds[f"{name}_{cond}"]
                for subset, sl in [("Target repeat patients", slice(0, n_t)), ("Single-encounter control", slice(n_t, None))]:
                    rows.append({"seed": seed, "model": name, "condition": cond, "subset": subset,
                                 "n": len(yt[sl]), "positives": int(yt[sl].sum()),
                                 "ap": average_precision_score(yt[sl], p[sl]),
                                 "roc_auc": roc_auc_score(yt[sl], p[sl]),
                                 "brier": brier_score_loss(yt[sl], p[sl]),
                                 "mean_pred": float(p[sl].mean())})
        # Record-level arrays for paired bootstraps (local only, git-ignored).
        np.savez_compressed(OUT / f"final_overlap_preds_{seed}.npz", y=yt, n_target=n_t,
                            target_k=d["target_k"], **preds)
    suffix = f"_{SEEDS[0]}" if "RUN_SEED" in os.environ else ""
    pd.DataFrame(rows).to_csv(OUT / f"final_overlap_metrics{suffix}.csv", index=False)
    pd.DataFrame(balance).to_csv(OUT / f"final_overlap_balance{suffix}.csv", index=False)
    print("OVERLAP COMPLETE", round(time.time() - t0), "seconds", flush=True)


if __name__ == "__main__":
    run()
