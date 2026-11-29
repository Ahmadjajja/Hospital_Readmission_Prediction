"""Aggregate Report 3 results into the tables and figures quoted in the manuscript."""

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN = "#28698f", "#c8643a", "#4c8c3a"
NAMES = {
    "number_inpatient": "Prior inpatient visits",
    "discharge_disposition_id": "Discharge disposition",
    "diag_1": "Primary diagnosis group",
    "diag_2": "Secondary diagnosis group",
    "diag_3": "Additional diagnosis group",
    "payer_code": "Payer code",
    "medical_specialty": "Medical specialty",
    "time_in_hospital": "Length of stay",
    "number_diagnoses": "Number of diagnoses",
    "number_emergency": "Prior emergency visits",
    "number_outpatient": "Prior outpatient visits",
    "admission_source_id": "Admission source",
    "admission_type_id": "Admission type",
    "num_medications": "Number of medications",
    "num_lab_procedures": "Number of lab procedures",
    "num_procedures": "Number of procedures",
    "insulin": "Insulin",
    "age": "Age",
    "diabetesMed": "Diabetes medication",
}


def agg(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]
    m, s = g.mean(), g.std()
    return m.join(s, lsuffix="_mean", rsuffix="_sd").reset_index()


def merge_seed_files():
    """Combine per-seed files written by RUN_SEED=<n> runs into one file per analysis."""
    for name in ["imbalance_calibration", "sensitivity", "subgroups", "permutation_importance",
                 "seen_unseen_repeat", "equal_patient_weight"]:
        parts = sorted(OUT.glob(f"report3_{name}_*.csv"))
        if parts:
            pd.concat([pd.read_csv(p) for p in parts]).sort_values("seed").to_csv(
                OUT / f"report3_{name}.csv", index=False)
            for p in parts:
                p.unlink()


def main():
    merge_seed_files()
    imb = pd.read_csv(OUT / "report3_imbalance_calibration.csv")
    agg(imb, ["model", "variant"], ["ap", "roc_auc", "brier", "mean_pred", "observed", "slope"]).to_csv(
        OUT / "report3_table_imbalance.csv", index=False)

    ov = pd.read_csv(OUT / "report3_seen_unseen_repeat.csv")
    agg(ov, ["model", "subset"], ["encounters", "patients", "positives", "prevalence", "ap", "ap_over_prev", "roc_auc"]).to_csv(
        OUT / "report3_table_seen_unseen.csv", index=False)

    sens = pd.read_csv(OUT / "report3_sensitivity.csv")
    sens["ap_over_prev"] = sens.ap / sens.prevalence
    agg(sens, ["model", "analysis"], ["test_n", "prevalence", "ap", "ap_over_prev", "roc_auc"]).to_csv(
        OUT / "report3_table_sensitivity.csv", index=False)

    ew = pd.read_csv(OUT / "report3_equal_patient_weight.csv")
    agg(ew, ["model"], ["ap", "roc_auc", "weighted_prevalence"]).to_csv(OUT / "report3_table_equal_weight.csv", index=False)

    sub = pd.read_csv(OUT / "report3_subgroups.csv")
    sub["ap_over_prev"] = sub.ap / sub.prevalence
    agg(sub, ["model", "variable", "group"], ["n", "prevalence", "ap", "ap_over_prev", "roc_auc"]).to_csv(
        OUT / "report3_table_subgroups.csv", index=False)

    # RQ2: encounter-level minus patient-level AP for every model and seed.
    met = pd.read_csv(OUT / "metrics.csv")
    gap = met.pivot_table(index=["model", "seed"], columns="arm", values="ap").reset_index()
    gap["ap_gap"] = gap.encounter - gap.patient
    gap.to_csv(OUT / "report3_split_gap_by_seed.csv", index=False)

    perm = pd.read_csv(OUT / "report3_permutation_importance.csv")
    pt = agg(perm, ["model", "variable"], ["ap_drop"])
    pt.to_csv(OUT / "report3_table_importance.csv", index=False)

    # Fig. 3: calibration on the seed-42 patient holdout.
    cc = pd.read_csv(OUT / "report3_calibration_curves_seed42.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.4), sharey=True)
    for ax, (m, title) in zip(axes, [("L2", "Weighted L2 logistic"), ("LGBM", "LightGBM")]):
        for v, col, lab in [("Uncalibrated", ORANGE, "Uncorrected"), ("Platt", BLUE, "Platt"), ("Isotonic", GREEN, "Isotonic")]:
            d = cc[(cc.model == m) & (cc.variant == v)]
            ax.plot(d.mean_predicted, d.observed_rate, "o-", ms=2.5, lw=1, color=col, label=lab)
        ax.plot([0, 0.8], [0, 0.8], "--", color="gray", lw=0.7)
        ax.set(xlim=(0, 0.8), ylim=(0, 0.45), title=title, xlabel="Mean predicted")
        ax.title.set_fontsize(8)
        ax.tick_params(labelsize=6.5)
        ax.xaxis.label.set_fontsize(8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Observed rate", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"report3_calibration.{ext}", dpi=300)

    # Fig. 4: permutation importance, top ten variables for LightGBM.
    top = pt[pt.model == "LGBM"].sort_values("ap_drop_mean", ascending=False).head(10).variable.tolist()[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for i, (m, col, lab, off) in enumerate([("LGBM", BLUE, "LightGBM", 0.18), ("L2", ORANGE, "Weighted L2", -0.18)]):
        d = pt[pt.model == m].set_index("variable").loc[top]
        ax.barh([j + off for j in range(len(top))], d.ap_drop_mean, height=0.36, xerr=d.ap_drop_sd,
                color=col, label=lab, error_kw={"lw": 0.6, "capsize": 1.5})
    ax.set_yticks(range(len(top)), [NAMES.get(v, v) for v in top], fontsize=6.5)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlabel("Drop in test AP when permuted", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"report3_importance.{ext}", dpi=300)


if __name__ == "__main__":
    main()
