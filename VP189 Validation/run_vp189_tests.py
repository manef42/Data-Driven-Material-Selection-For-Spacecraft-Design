"""Score the VP189 campaign with the refitted ignition and FSR champions.

Run convert_vp189.py first. For each of the interpolation and extrapolation champions:
  * ignition: predict on the masked input, then compare with the held-out labels;
  * FSR: predict on every row (Ignition = "Yes") and report mean +- std across the
    random-forest trees, then score the rows that have a measured FSR. RMSE and MAE carry
    a bootstrap standard deviation over rows.

Outputs go to results/ (CSV, JSON, PNG, and a combined VP189_results.xlsx).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score,
                             roc_curve)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IGNITION_DIR = ROOT / "Ignition Classifiers"
FSR_DIR = ROOT / "FSR Regressors"
sys.path[:0] = [str(IGNITION_DIR), str(FSR_DIR)]

import fable_common  # noqa: E402
import fsr_common  # noqa: E402

DATA = HERE / "data"
CHAMPIONS = ("interpolation", "extrapolation")
PRIMARY_THRESHOLD = "mcc"
BOOTSTRAP_RESAMPLES = 2000


def condition_table() -> pd.DataFrame:
    """Experimental conditions per VP189 row, in the units of the original workbook."""
    converted = pd.read_csv(DATA / "VP189_converted.csv", skiprows=1, encoding="utf-8")
    truth = pd.read_csv(DATA / "VP189_ignition_ground_truth.csv")
    table = pd.DataFrame({
        "source_row_number": converted.index + 3,
        "material": converted["Material of sample"],
        "oxygen_percent": (converted["Oxygen Concentration"] * 100).round(3),
        "pressure_hPa": (converted["Pressure (Pa)"] / 100).round(3),
        "flow_velocity_mm_s": (converted["Flow Velocity (m/s)"] * 1000).round(3),
        "gravity_g": converted["Gravity"],
    })
    return table.merge(truth[["source_row_number", "ignition_observed", "ignition_binary"]],
                       on="source_row_number", how="left", validate="one_to_one")


# =============================================================================
# Ignition
# =============================================================================

def predict_ignition(champion: str) -> tuple[pd.DataFrame, dict[str, float], dict]:
    artifact = IGNITION_DIR / "artifacts" / f"{champion}_champion"
    data, _ = fable_common.load_data(DATA / "VP189_ignition_input.csv",
                                     require_target=False, deduplicate=False)
    if "ignition_binary" in data and data["ignition_binary"].notna().any():
        raise RuntimeError("Ignition labels leaked into the classifier input")
    model = joblib.load(artifact / "model.joblib")
    card = json.loads((artifact / "model_card.json").read_text(encoding="utf-8"))
    thresholds = json.loads((artifact / "thresholds.json").read_text(
        encoding="utf-8"))["thresholds"]
    thresholds = {**thresholds, "default_0.5": 0.5}
    missing = [f for f in model.features if f not in data.columns]
    if missing:
        raise ValueError(f"Ignition input is missing model features: {missing}")
    probability = model.predict_proba(data)
    predictions = pd.DataFrame({
        "source_row_number": data["source_row_number"].to_numpy(),
        "ignition_probability": probability,
    })
    for name, threshold in thresholds.items():
        predictions[f"prediction_{name}"] = (probability >= threshold).astype(int)
    return predictions, thresholds, card


def classification_metrics(y: np.ndarray, probability: np.ndarray,
                           threshold: float) -> dict[str, float]:
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "n": int(len(y)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall_sensitivity": recall_score(y, predicted, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "f1": f1_score(y, predicted, zero_division=0),
        "mcc": matthews_corrcoef(y, predicted),
    }


def probability_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    both_classes = len(np.unique(y)) == 2
    return {
        "roc_auc": roc_auc_score(y, probability) if both_classes else float("nan"),
        "average_precision": average_precision_score(y, probability) if both_classes
        else float("nan"),
        "brier": brier_score_loss(y, probability),
        "log_loss": log_loss(y, np.clip(probability, 1e-15, 1 - 1e-15), labels=[0, 1]),
        "mean_probability": float(np.mean(probability)),
        "observed_ignition_rate": float(np.mean(y)),
    }


def run_ignition(conditions: pd.DataFrame, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    summary_rows, group_rows, curves, report = [], [], {}, {}
    wide = conditions.copy()
    for champion in CHAMPIONS:
        predictions, thresholds, card = predict_ignition(champion)
        scored = conditions.merge(predictions, on="source_row_number", how="left",
                                  validate="one_to_one")
        scored.to_csv(out / f"ignition_predictions_{champion}.csv", index=False)
        wide[f"{champion}_probability"] = scored["ignition_probability"]
        wide[f"{champion}_prediction_{PRIMARY_THRESHOLD}"] = scored[
            f"prediction_{PRIMARY_THRESHOLD}"].map({1: "Yes", 0: "No"})

        labelled = scored[scored["ignition_binary"].notna()]
        y = labelled["ignition_binary"].astype(int).to_numpy()
        p = labelled["ignition_probability"].to_numpy()
        prob_metrics = probability_metrics(y, p)
        per_threshold = {name: classification_metrics(y, p, t) for name, t in thresholds.items()}
        report[champion] = {"model_id": card["model_id"], "model_family": card["model_family"],
                            "labelled_rows": int(len(y)),
                            "unlabelled_rows_predicted_not_scored":
                                int(scored["ignition_binary"].isna().sum()),
                            "probability_metrics": prob_metrics,
                            "threshold_metrics": per_threshold}
        for name, metrics in per_threshold.items():
            summary_rows.append({"champion": champion, "model_id": card["model_id"],
                                 "threshold_name": name, **metrics, **prob_metrics})
        curves[champion] = (roc_curve(y, p), prob_metrics["roc_auc"],
                            confusion_matrix(y, (p >= thresholds[PRIMARY_THRESHOLD]).astype(int),
                                             labels=[0, 1]), thresholds[PRIMARY_THRESHOLD])

        primary = thresholds[PRIMARY_THRESHOLD]
        for column in ("material", "gravity_g", "flow_velocity_mm_s"):
            for value, group in labelled.groupby(column):
                gy = group["ignition_binary"].astype(int).to_numpy()
                gp = group["ignition_probability"].to_numpy()
                metrics = classification_metrics(gy, gp, primary)
                group_rows.append({
                    "champion": champion, "group_by": column, "group": value,
                    "threshold_name": PRIMARY_THRESHOLD, **metrics,
                    "observed_ignition_rate": float(gy.mean()),
                    "mean_probability": float(gp.mean()),
                    "roc_auc": roc_auc_score(gy, gp) if len(np.unique(gy)) == 2
                    else float("nan"),
                })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "ignition_metrics_summary.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out / "ignition_metrics_by_group.csv", index=False)
    (out / "ignition_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    wide.to_csv(out / "ignition_predictions_both_champions.csv", index=False)
    plot_ignition(curves, out)
    return wide


def plot_ignition(curves: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for champion, ((fpr, tpr, _), auc, _, _) in curves.items():
        axes[0].plot(fpr, tpr, label=f"{champion} (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="VP189 ignition ROC")
    axes[0].legend(loc="lower right")
    for axis, (champion, (_, _, matrix, threshold)) in zip(axes[1:], curves.items()):
        axis.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, str(value), ha="center", va="center", fontsize=14)
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"],
                 yticklabels=["No", "Yes"], xlabel="Predicted", ylabel="Observed",
                 title=f"{champion} ({PRIMARY_THRESHOLD} threshold = {threshold:.3f})")
    fig.tight_layout()
    fig.savefig(out / "ignition_roc_and_confusion.png", dpi=150)
    plt.close(fig)


# =============================================================================
# Flame spread rate
# =============================================================================

def load_fsr_input() -> pd.DataFrame:
    # fsr_common.read_database picks the header row by looking for a populated FSR
    # column; VP189 FSR values are hidden, so the known two-row layout is forced here.
    def known_layout(path: str | Path) -> tuple[pd.DataFrame, str]:
        frame = pd.read_csv(path, skiprows=1, encoding="utf-8")
        return fsr_common._tidy(frame), "skiprows=1; encoding=utf-8"

    original = fsr_common.read_database
    fsr_common.read_database = known_layout
    try:
        data, _ = fsr_common.load_data(DATA / "VP189_fsr_input.csv",
                                       require_target=False, deduplicate=False)
    finally:
        fsr_common.read_database = original
    return data


def predict_fsr(champion: str, data: pd.DataFrame
                ) -> tuple[np.ndarray, np.ndarray, dict, int]:
    artifact = FSR_DIR / "artifacts" / f"{champion}_champion"
    model = joblib.load(artifact / "model.joblib")
    card = json.loads((artifact / "model_card.json").read_text(encoding="utf-8"))
    if card["model_family"] != "random_forest" or card["target_transform"] != "identity":
        raise ValueError("Tree-spread uncertainty requires an identity-target random forest")
    missing = [f for f in model.features if f not in data.columns]
    if missing:
        raise ValueError(f"FSR input is missing model features: {missing}")
    mean = model.predict(data)
    transformed = np.asarray(model.preprocessor_.transform(data[model.features]),
                             dtype=np.float32)
    trees = np.vstack([tree.predict(transformed) for forest in model.estimators_
                       for tree in forest.estimators_])
    if not np.allclose(trees.mean(axis=0), mean, rtol=1e-6, atol=1e-9):
        raise RuntimeError("Tree average does not reproduce the model prediction")
    return mean, trees.std(axis=0), card, len(trees)


def run_fsr(conditions: pd.DataFrame, ignition: pd.DataFrame, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    data = load_fsr_input()
    table = conditions.drop(columns="ignition_binary").merge(
        ignition[["source_row_number"] + [f"{c}_prediction_{PRIMARY_THRESHOLD}"
                                          for c in CHAMPIONS]],
        on="source_row_number", how="left", validate="one_to_one")
    table = table.rename(columns={f"{c}_prediction_{PRIMARY_THRESHOLD}":
                                  f"ignition_predicted_{c}" for c in CHAMPIONS})
    order = pd.Series(data["source_row_number"].to_numpy())
    models = {}
    for champion in CHAMPIONS:
        mean, std, card, tree_count = predict_fsr(champion, data)
        result = pd.DataFrame({"source_row_number": order,
                               f"fsr_{champion}_mean_mm_s": mean * 1000,
                               f"fsr_{champion}_std_mm_s": std * 1000})
        result[f"fsr_{champion}_mm_s"] = [f"{m:.3f} +- {s:.3f}" for m, s in
                                          zip(result[f"fsr_{champion}_mean_mm_s"],
                                              result[f"fsr_{champion}_std_mm_s"])]
        table = table.merge(result, on="source_row_number", how="left", validate="one_to_one")
        models[champion] = {"model_id": card["model_id"], "model_family": card["model_family"],
                            "trees": tree_count}
    table.to_csv(out / "fsr_predictions.csv", index=False)
    (out / "fsr_models.json").write_text(json.dumps({
        "models": models,
        "units": "mm/s (converted from the model's m/s output)",
        "uncertainty": "standard deviation of the per-tree predictions of the random forest",
        "ignition_feature": "set to 'Yes' on every row (FSR conditional on ignition)",
    }, indent=2), encoding="utf-8")
    plot_fsr(table, out)
    return table


def plot_fsr(table: pd.DataFrame, out: Path) -> None:
    materials = sorted(table["material"].unique())
    fig, axes = plt.subplots(1, len(materials), figsize=(6 * len(materials), 4.8), squeeze=False)
    for axis, material in zip(axes[0], materials):
        rows = table[table["material"] == material].reset_index(drop=True)
        x = np.arange(len(rows))
        for offset, champion in zip((-.15, .15), CHAMPIONS):
            axis.errorbar(x + offset, rows[f"fsr_{champion}_mean_mm_s"],
                          yerr=rows[f"fsr_{champion}_std_mm_s"], fmt="o", ms=3,
                          capsize=2, label=champion)
        axis.set(title=material, xlabel="VP189 row (in file order)",
                 ylabel="Predicted FSR (mm/s), mean +- tree std")
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "fsr_predictions_by_material.png", dpi=150)
    plt.close(fig)


def fsr_metrics(observed: np.ndarray, mean: np.ndarray, std: np.ndarray,
                resamples: np.ndarray) -> dict[str, float]:
    error = mean - observed
    boot_rmse = np.sqrt((error[resamples] ** 2).mean(axis=1))
    boot_mae = np.abs(error[resamples]).mean(axis=1)
    total = float(((observed - observed.mean()) ** 2).sum())
    return {
        "n": int(len(observed)),
        "RMSE_mm_s": float(np.sqrt(np.mean(error ** 2))),
        "RMSE_std_mm_s": float(boot_rmse.std(ddof=1)),
        "MAE_mm_s": float(np.mean(np.abs(error))),
        "MAE_std_mm_s": float(boot_mae.std(ddof=1)),
        "MBE_mm_s": float(np.mean(error)),
        "R2": 1 - float((error ** 2).sum()) / total if total > 0 else float("nan"),
        "within_1_tree_std": float(np.mean(np.abs(error) <= std)),
        "observed_mean_mm_s": float(observed.mean()),
        "predicted_mean_mm_s": float(mean.mean()),
        "mean_tree_std_mm_s": float(std.mean()),
    }


def score_fsr(table: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    truth = pd.read_csv(DATA / "VP189_fsr_ground_truth.csv")
    scored = table.merge(truth[["source_row_number", "fsr_observed_mm_s"]],
                         on="source_row_number", how="left", validate="one_to_one")
    measured = scored.dropna(subset=["fsr_observed_mm_s"]).reset_index(drop=True)
    observed = measured["fsr_observed_mm_s"].to_numpy()
    subsets = {("all", "all measured rows"): np.ones(len(measured), bool),
               ("all", "excluding negative measurement"): observed >= 0}
    for column in ("material", "gravity_g", "flow_velocity_mm_s"):
        for value in sorted(measured[column].unique()):
            subsets[(column, str(value))] = (measured[column] == value).to_numpy()

    cv = {}
    for champion in CHAMPIONS:
        card = json.loads((FSR_DIR / "artifacts" / f"{champion}_champion" /
                           "model_card.json").read_text(encoding="utf-8"))
        selected = card["evaluation_summary"]["selected_champion"]
        cv[champion] = {"protocol": selected["protocol"],
                        "RMSE_mm_s": selected["RMSE_mean"] * 1000,
                        "RMSE_std_mm_s": selected["RMSE_std"] * 1000,
                        "R2": selected["R2_mean"], "R2_std": selected["R2_std"]}

    rng = np.random.default_rng(fsr_common.RANDOM_STATE)
    rows = []
    for (group_by, group), mask in subsets.items():
        resamples = rng.integers(0, int(mask.sum()), size=(BOOTSTRAP_RESAMPLES, int(mask.sum())))
        for champion in CHAMPIONS:
            metrics = fsr_metrics(observed[mask],
                                  measured.loc[mask, f"fsr_{champion}_mean_mm_s"].to_numpy(),
                                  measured.loc[mask, f"fsr_{champion}_std_mm_s"].to_numpy(),
                                  resamples)
            rows.append({"group_by": group_by, "group": group, "champion": champion, **metrics})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "fsr_metrics_summary.csv", index=False)
    measured.to_csv(out / "fsr_predictions_vs_observed.csv", index=False)
    (out / "fsr_metrics.json").write_text(json.dumps({
        "rows_scored": int(len(measured)),
        "std_definition": f"standard deviation of the metric over {BOOTSTRAP_RESAMPLES} "
                          "bootstrap resamples of the scored rows (same resamples for both "
                          "champions)",
        "within_1_tree_std": "fraction of rows with |prediction - observed| <= tree std",
        "cross_validation_reference": cv,
        "metrics": rows,
    }, indent=2), encoding="utf-8")
    plot_fsr_parity(measured, summary, out)
    return summary, measured


def plot_fsr_parity(measured: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    overall = summary[(summary["group_by"] == "all") & (summary["group"] == "all measured rows")]
    limit = max([measured["fsr_observed_mm_s"].max()] +
                [(measured[f"fsr_{c}_mean_mm_s"] + measured[f"fsr_{c}_std_mm_s"]).max()
                 for c in CHAMPIONS]) * 1.05
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for axis, champion in zip(axes, CHAMPIONS):
        for material, rows in measured.groupby("material"):
            axis.errorbar(rows["fsr_observed_mm_s"], rows[f"fsr_{champion}_mean_mm_s"],
                          yerr=rows[f"fsr_{champion}_std_mm_s"], fmt="o", ms=4, capsize=2,
                          alpha=.8, label=material)
        axis.plot([-5, limit], [-5, limit], "k--", lw=.8)
        rmse = overall.loc[overall["champion"] == champion].iloc[0]
        axis.set(xlim=(-4, limit), ylim=(-4, limit), xlabel="Observed FSR (mm/s)",
                 title=f"{champion}: RMSE = {rmse['RMSE_mm_s']:.2f} +- "
                       f"{rmse['RMSE_std_mm_s']:.2f} mm/s")
    axes[0].set_ylabel("Predicted FSR (mm/s), mean +- tree std")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fsr_parity.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    fable_common.configure_torch()
    conditions = condition_table()
    ignition = run_ignition(conditions, args.output_dir / "ignition")
    fsr = run_fsr(conditions, ignition, args.output_dir / "fsr")
    fsr_summary, fsr_scored = score_fsr(fsr, args.output_dir / "fsr")
    summary = pd.read_csv(args.output_dir / "ignition" / "ignition_metrics_summary.csv")
    with pd.ExcelWriter(args.output_dir / "VP189_results.xlsx") as writer:
        summary.to_excel(writer, sheet_name="ignition_metrics", index=False)
        pd.read_csv(args.output_dir / "ignition" / "ignition_metrics_by_group.csv").to_excel(
            writer, sheet_name="ignition_by_group", index=False)
        ignition.to_excel(writer, sheet_name="ignition_predictions", index=False)
        fsr.to_excel(writer, sheet_name="fsr_predictions", index=False)
        fsr_summary.to_excel(writer, sheet_name="fsr_metrics", index=False)
        fsr_scored.to_excel(writer, sheet_name="fsr_vs_observed", index=False)
    headline = summary[summary["threshold_name"] == PRIMARY_THRESHOLD][
        ["champion", "model_id", "roc_auc", "accuracy", "balanced_accuracy", "mcc", "f1",
         "tp", "fp", "tn", "fn"]]
    print(headline.to_string(index=False))
    print(fsr_summary[fsr_summary["group_by"] == "all"][
        ["group", "champion", "n", "RMSE_mm_s", "RMSE_std_mm_s", "MAE_mm_s", "MBE_mm_s", "R2",
         "within_1_tree_std"]].to_string(index=False))
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
