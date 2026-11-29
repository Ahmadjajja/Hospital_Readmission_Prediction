"""Progress Report 3 analyses. Run after run_experiments.py (needs its predictions and metrics).

Everything here uses the patient-level design, the same five seeds, and the
hyperparameters already selected in the main run, so each analysis changes one factor.
Two models are used: weighted L2 logistic regression (main baseline) and LightGBM.
"""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "2"
import json, time
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from imblearn.over_sampling import SMOTENC
from scipy import sparse
from sklearn.calibration import calibration_curve

import run_experiments as R

OUT = R.OUT
SEEDS = R.SEEDS
MODELS = ["L2", "LGBM"]
HOME = [1, 6, 8]  # discharged home, home with home health, home under home IV care
EPS = 1e-6


def fit_predict(name, config, seed, Xa, ya, Xb, weighted=True):
    """Fit a fresh preprocessor and model on (Xa, ya) and predict Xb."""
    pp = R.preprocessor(Xa)
    A = pp.fit_transform(Xa)
    B = pp.transform(Xb)
    m = R.model(name, config, seed)
    if not weighted:
        m.set_params(class_weight=None)
    if name == "RF":
        A, B = A.toarray().astype("float32"), B.toarray().astype("float32")
    m.fit(A, ya)
    return m, pp, m.predict_proba(B)[:, 1]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calib_slope(y, p):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0])


def scores(y, p, w=None):
    return {
        "ap": average_precision_score(y, p, sample_weight=w),
        "roc_auc": roc_auc_score(y, p, sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "mean_pred": float(np.average(p, weights=w)),
        "observed": float(np.average(y, weights=w)),
        "slope": calib_slope(y, p) if w is None else np.nan,
    }


def subset_row(label, d, col):
    y, p = d.y.to_numpy(), d[col].to_numpy()
    prev = y.mean()
    ap = average_precision_score(y, p)
    return {
        "subset": label,
        "encounters": len(d),
        "patients": d.patient_nbr.nunique(),
        "positives": int(y.sum()),
        "prevalence": prev,
        "ap": ap,
        "ap_over_prev": ap / prev,
        "roc_auc": roc_auc_score(y, p),
    }


def age_band(a):
    lo = int(a.strip("[").split("-")[0])
    return "<50" if lo < 50 else ("50-69" if lo < 70 else "70+")


def run():
    t0 = time.time()
    df, X, y = R.load()
    groups = df.patient_nbr.to_numpy()
    counts = df.groupby("patient_nbr").size()
    repeat = df.patient_nbr.map(counts).to_numpy() > 1
    enc_index = pd.Series(np.arange(len(df)), index=df.encounter_id.to_numpy())
    cat = [c for c in X if c not in R.NUM]

    imb, cal, sens, sub, perm, overlap, equal_w = [], [], [], [], [], [], []
    calib_curves = {}
    for seed in SEEDS:
        tr, te = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, groups)
        )
        preds = pd.read_csv(OUT / f"predictions_patient_{seed}.csv.gz")
        assert (preds.encounter_id.to_numpy() == df.encounter_id.to_numpy()[te]).all()
        yte = y[te]
        cfg = pd.DataFrame(json.loads((OUT / f"metrics_patient_{seed}.json").read_text())).set_index("model").config
        print(f"seed {seed}: start {time.time()-t0:.0f}s", flush=True)

        # Equal patient weight: re-score main predictions, each test patient weighs 1.
        w = 1.0 / preds.groupby("patient_nbr").patient_nbr.transform("size").to_numpy()
        for n in ["L2", "L1", "RF", "LGBM"]:
            equal_w.append({"seed": seed, "model": n, "ap": average_precision_score(yte, preds[n], sample_weight=w),
                            "roc_auc": roc_auc_score(yte, preds[n], sample_weight=w),
                            "weighted_prevalence": float(np.average(yte, weights=w))})

        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X.iloc[tr], y[tr], groups[tr]))
        for n in MODELS:
            c = float(cfg[n]) if n == "L2" else int(cfg[n])
            p_main = preds[n].to_numpy()
            imb.append({"seed": seed, "model": n, "variant": "Class weights (main)", **scores(yte, p_main)})

            # No weighting.
            _, _, p_nw = fit_predict(n, c, seed, X.iloc[tr], y[tr], X.iloc[te], weighted=False)
            imb.append({"seed": seed, "model": n, "variant": "No weighting", **scores(yte, p_nw)})

            # SMOTENC: scale numeric on development data, oversample to 1:1, then encode and fit unweighted.
            Xd = X.iloc[tr].copy()
            sc = StandardScaler().fit(Xd[R.NUM])
            Xd[R.NUM] = sc.transform(Xd[R.NUM])
            sm = SMOTENC(categorical_features=[Xd.columns.get_loc(k) for k in cat],
                         sampling_strategy=1.0, k_neighbors=5, random_state=seed)
            Xs, ys = sm.fit_resample(Xd, y[tr])
            Xt = X.iloc[te].copy()
            Xt[R.NUM] = sc.transform(Xt[R.NUM])
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(Xs[cat])
            A = sparse.hstack([sparse.csr_matrix(Xs[R.NUM].to_numpy()), enc.transform(Xs[cat])]).tocsr()
            B = sparse.hstack([sparse.csr_matrix(Xt[R.NUM].to_numpy()), enc.transform(Xt[cat])]).tocsr()
            m = R.model(n, c, seed)
            m.set_params(class_weight=None)
            m.fit(A, ys)
            imb.append({"seed": seed, "model": n, "variant": "SMOTENC", **scores(yte, m.predict_proba(B)[:, 1])})

            # Recalibration maps fitted on out-of-fold development predictions of the weighted model.
            oof = np.zeros(len(tr))
            for a, b in cv:
                _, _, oof[b] = fit_predict(n, c, seed, X.iloc[tr[a]], y[tr[a]], X.iloc[tr[b]])
            platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof).reshape(-1, 1), y[tr])
            p_platt = platt.predict_proba(logit(p_main).reshape(-1, 1))[:, 1]
            p_iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y[tr]).predict(p_main)
            imb.append({"seed": seed, "model": n, "variant": "Weights + Platt", **scores(yte, p_platt)})
            imb.append({"seed": seed, "model": n, "variant": "Weights + isotonic", **scores(yte, p_iso)})
            if seed == 42:
                calib_curves[n] = {"y": yte, "Uncalibrated": p_main, "Platt": p_platt, "Isotonic": p_iso}

            # Sensitivity 1: home discharges only (development and test restricted on the same partition).
            hd = df.discharge_disposition_id.isin(HOME).to_numpy()
            trh, teh = tr[hd[tr]], te[hd[te]]
            _, _, ph = fit_predict(n, c, seed, X.iloc[trh], y[trh], X.iloc[teh])
            sens.append({"seed": seed, "model": n, "analysis": "Home discharges only", "test_n": len(teh),
                         "prevalence": float(y[teh].mean()), "ap": average_precision_score(y[teh], ph),
                         "roc_auc": roc_auc_score(y[teh], ph)})
            # Sensitivity 2: drop the discharge-disposition variable.
            Xn = X.drop(columns=["discharge_disposition_id"])
            _, _, pn = fit_predict(n, c, seed, Xn.iloc[tr], y[tr], Xn.iloc[te])
            sens.append({"seed": seed, "model": n, "analysis": "No discharge disposition", "test_n": len(te),
                         "prevalence": float(yte.mean()), "ap": average_precision_score(yte, pn),
                         "roc_auc": roc_auc_score(yte, pn)})
            sens.append({"seed": seed, "model": n, "analysis": "Main", "test_n": len(te),
                         "prevalence": float(yte.mean()), "ap": average_precision_score(yte, p_main),
                         "roc_auc": roc_auc_score(yte, p_main)})

            # Subgroups on the main predictions.
            d = pd.DataFrame({"y": yte, "p": p_main, "patient_nbr": groups[te],
                              "age": df.age.to_numpy()[te], "gender": df.gender.to_numpy()[te],
                              "race": df.race.to_numpy()[te]})
            d["race_grp"] = d.race.where(d.race.isin(["Caucasian", "AfricanAmerican"]), "Other/unknown")
            d["age_grp"] = d.age.map(age_band)
            for var, col in [("Age", "age_grp"), ("Gender", "gender"), ("Race", "race_grp")]:
                for g, dd in d.groupby(col):
                    if dd.y.nunique() < 2 or g == "Unknown/Invalid":
                        continue
                    sub.append({"seed": seed, "model": n, "variable": var, "group": g, "n": len(dd),
                                "prevalence": dd.y.mean(), "ap": average_precision_score(dd.y, dd.p),
                                "roc_auc": roc_auc_score(dd.y, dd.p)})

            # Permutation importance: shuffle one raw variable at a time in the test set.
            mfit, pp, p_check = fit_predict(n, c, seed, X.iloc[tr], y[tr], X.iloc[te])
            assert np.allclose(p_check, p_main, atol=1e-8), "refit differs from main run"
            base = average_precision_score(yte, p_main)
            rng = np.random.default_rng(seed)
            Xte = X.iloc[te].reset_index(drop=True)
            for v in X.columns:
                drops = []
                for _ in range(3):
                    Xp = Xte.copy()
                    Xp[v] = rng.permutation(Xp[v].to_numpy())
                    B = pp.transform(Xp)
                    drops.append(base - average_precision_score(yte, mfit.predict_proba(B)[:, 1]))
                perm.append({"seed": seed, "model": n, "variable": v, "ap_drop": float(np.mean(drops))})
            print(f"seed {seed} {n} done {time.time()-t0:.0f}s", flush=True)

        # Seen/unseen breakdown with repeat status (encounter design) and repeat/single (patient design).
        pe = pd.read_csv(OUT / f"predictions_encounter_{seed}.csv.gz")
        pe["repeat"] = repeat[enc_index[pe.encounter_id].to_numpy()]
        preds["repeat"] = repeat[te]
        for n in MODELS:
            rows = [
                subset_row("Encounter: all test encounters", pe, n),
                subset_row("Encounter: seen patients", pe[pe.seen_in_training], n),
                subset_row("Encounter: unseen patients", pe[~pe.seen_in_training], n),
                subset_row("Encounter: unseen, repeat", pe[~pe.seen_in_training & pe.repeat], n),
                subset_row("Encounter: unseen, single", pe[~pe.seen_in_training & ~pe.repeat], n),
                subset_row("Patient: all test encounters", preds, n),
                subset_row("Patient: repeat patients", preds[preds.repeat], n),
                subset_row("Patient: single-encounter patients", preds[~preds.repeat], n),
            ]
            overlap.extend({"seed": seed, "model": n, **r} for r in rows)

    # Save per-seed results and aggregates.
    files = {"report3_imbalance_calibration": imb, "report3_sensitivity": sens, "report3_subgroups": sub,
             "report3_permutation_importance": perm, "report3_seen_unseen_repeat": overlap,
             "report3_equal_patient_weight": equal_w}
    suffix = f"_{SEEDS[0]}" if "RUN_SEED" in os.environ else ""
    for name, rows in files.items():
        pd.DataFrame(rows).to_csv(OUT / f"{name}{suffix}.csv", index=False)
    # Binned calibration curves only (no record-level predictions are written).
    curves = []
    for n, dd in calib_curves.items():
        for k in ["Uncalibrated", "Platt", "Isotonic"]:
            obs, pred = calibration_curve(dd["y"], dd[k], n_bins=8, strategy="quantile")
            curves += [{"model": n, "variant": k, "bin": i, "mean_predicted": a, "observed_rate": b}
                       for i, (a, b) in enumerate(zip(pred, obs))]
    if curves:
        pd.DataFrame(curves).to_csv(OUT / "report3_calibration_curves_seed42.csv", index=False)
    print("REPORT3 COMPLETE", round(time.time() - t0), "seconds", flush=True)


if __name__ == "__main__":
    run()
