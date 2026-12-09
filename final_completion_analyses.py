"""Final report: analyses promised in the Progress Report 3 completion plan.

Run after run_experiments.py (needs its local prediction files and metrics).
1. Subgroup calibration after Platt scaling (patient-level design).
2. SMOTENC with a 0.5 minority-to-majority ratio (patient-level design).
Patient-bootstrap intervals for Tables IV and VI are computed in final_summarize.py,
because they only re-sample the saved predictions.

Same seeds, partitions and selected hyperparameters as the main run; weighted
L2 logistic regression and LightGBM.
"""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "2"
import json, time
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from imblearn.over_sampling import SMOTENC
from scipy import sparse

import run_experiments as R
from report3_analyses import fit_predict, logit, calib_slope, age_band

OUT = R.OUT
SEEDS = R.SEEDS
MODELS = ["L2", "LGBM"]


def run():
    t0 = time.time()
    df, X, y = R.load()
    groups = df.patient_nbr.to_numpy()
    cat = [c for c in X if c not in R.NUM]
    calib, smote = [], []
    for seed in SEEDS:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, groups))
        preds = pd.read_csv(OUT / f"predictions_patient_{seed}.csv.gz")
        assert (preds.encounter_id.to_numpy() == df.encounter_id.to_numpy()[te]).all()
        yte = y[te]
        cfg = pd.DataFrame(json.loads((OUT / f"metrics_patient_{seed}.json").read_text())).set_index("model").config
        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X.iloc[tr], y[tr], groups[tr]))
        d = pd.DataFrame({"age": df.age.to_numpy()[te], "gender": df.gender.to_numpy()[te],
                          "race": df.race.to_numpy()[te]})
        d["race_grp"] = d.race.where(d.race.isin(["Caucasian", "AfricanAmerican"]), "Other/unknown")
        d["age_grp"] = d.age.map(age_band)
        for n in MODELS:
            c = float(cfg[n]) if n == "L2" else int(cfg[n])
            p_main = preds[n].to_numpy()

            # 1. Platt map fitted on out-of-fold development predictions, as in Report 3.
            oof = np.zeros(len(tr))
            for a, b in cv:
                _, _, oof[b] = fit_predict(n, c, seed, X.iloc[tr[a]], y[tr[a]], X.iloc[tr[b]])
            platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof).reshape(-1, 1), y[tr])
            p_platt = platt.predict_proba(logit(p_main).reshape(-1, 1))[:, 1]
            groups_def = [("All", np.ones(len(te), bool))]
            for var, col in [("Age", "age_grp"), ("Gender", "gender"), ("Race", "race_grp")]:
                for g in sorted(d[col].unique()):
                    if g != "Unknown/Invalid":
                        groups_def.append((f"{var}: {g}", (d[col] == g).to_numpy()))
            for g, mask in groups_def:
                yy, pp = yte[mask], p_platt[mask]
                calib.append({"seed": seed, "model": n, "group": g, "n": int(mask.sum()),
                              "observed": float(yy.mean()), "mean_pred_platt": float(pp.mean()),
                              "mean_pred_uncalibrated": float(p_main[mask].mean()),
                              "o_e_ratio": float(yy.mean() / pp.mean()),
                              "slope_platt": calib_slope(yy, pp), "brier_platt": brier_score_loss(yy, pp)})

            # 2. SMOTENC with a 0.5 ratio (minority oversampled to half the majority size).
            Xd = X.iloc[tr].copy()
            sc = StandardScaler().fit(Xd[R.NUM])
            Xd[R.NUM] = sc.transform(Xd[R.NUM])
            sm = SMOTENC(categorical_features=[Xd.columns.get_loc(k) for k in cat],
                         sampling_strategy=0.5, k_neighbors=5, random_state=seed)
            Xs, ys = sm.fit_resample(Xd, y[tr])
            Xt = X.iloc[te].copy()
            Xt[R.NUM] = sc.transform(Xt[R.NUM])
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(Xs[cat])
            A = sparse.hstack([sparse.csr_matrix(Xs[R.NUM].to_numpy()), enc.transform(Xs[cat])]).tocsr()
            B = sparse.hstack([sparse.csr_matrix(Xt[R.NUM].to_numpy()), enc.transform(Xt[cat])]).tocsr()
            m = R.model(n, c, seed)
            m.set_params(class_weight=None)
            m.fit(A, ys)
            p = m.predict_proba(B)[:, 1]
            smote.append({"seed": seed, "model": n, "variant": "SMOTENC 0.5", "ap": average_precision_score(yte, p),
                          "roc_auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                          "mean_pred": float(p.mean()), "observed": float(yte.mean()),
                          "slope": calib_slope(yte, p)})
            print(f"seed {seed} {n} done {time.time()-t0:.0f}s", flush=True)
    suffix = f"_{SEEDS[0]}" if "RUN_SEED" in os.environ else ""
    pd.DataFrame(calib).to_csv(OUT / f"final_subgroup_calibration{suffix}.csv", index=False)
    pd.DataFrame(smote).to_csv(OUT / f"final_smotenc_half{suffix}.csv", index=False)
    print("COMPLETION COMPLETE", round(time.time() - t0), "seconds", flush=True)


if __name__ == "__main__":
    run()
