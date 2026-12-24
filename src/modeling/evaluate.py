"""Evaluate on the official test set. Run: python -m src.modeling.evaluate"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
                             average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.dataset import ROOT, load_config, load_data
from src.features import build_features


def compute_metrics(y, p, threshold):
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def save(name, figures):
    plt.tight_layout()
    plt.savefig(figures / name, dpi=110)
    plt.close("all")


def main():
    cfg = load_config()
    meta = json.loads((ROOT / cfg["paths"]["metadata"]).read_text())
    figures = ROOT / cfg["paths"]["figures"]
    train, test = load_data(cfg)
    X = build_features(test, meta["sensors"], meta["windows"], meta["lags"])
    y = test.loc[X.index, "label"]

    fig, ax = plt.subplots(figsize=(7, 5))
    rows = {}
    for name, res in meta["results"].items():
        model = joblib.load(ROOT / f"models/{name}.pkl")
        p = model.predict_proba(X)[:, 1]
        rows[name] = compute_metrics(y, p, res["alert_threshold"])
        PrecisionRecallDisplay.from_predictions(y, p, name=name, ax=ax)
    save("precision_recall.png", figures)
    meta["test_metrics"] = rows
    best = meta["best_model"]

    ConfusionMatrixDisplay(np.array(rows[best]["confusion_matrix"]),
                           display_labels=["Healthy", "Failing soon"]).plot(cmap="Blues")
    save("confusion_matrix.png", figures)

    model = joblib.load(ROOT / cfg["paths"]["model"])
    step = model.named_steps["model"]
    imp = step.feature_importances_ if hasattr(step, "feature_importances_") else np.abs(step.coef_[0])
    top = pd.Series(imp / imp.sum(), index=X.columns).nlargest(15)
    meta["top_features"] = {k: float(v) for k, v in top.items()}
    top[::-1].plot.barh(figsize=(8, 6), title=f"Feature importance ({best})")
    save("feature_importance.png", figures)

    sample = X.sample(min(800, len(X)), random_state=42)
    if hasattr(step, "feature_importances_"):
        values = shap.TreeExplainer(step).shap_values(sample)
        values = values[1] if isinstance(values, list) else values
        values = values[..., 1] if np.ndim(values) == 3 else values
        shown = sample
    else:
        shown = pd.DataFrame(model.named_steps["scale"].transform(sample), columns=sample.columns)
        values = shap.LinearExplainer(step, shown).shap_values(shown)
    shap.summary_plot(values, shown, show=False, max_display=15)
    save("shap_summary.png", figures)

    feat = build_features(train, meta["sensors"], meta["windows"], meta["lags"])
    plt.figure(figsize=(9, 8))
    sns.heatmap(train[meta["sensors"] + ["rul"]].corr(), cmap="coolwarm", center=0)
    save("correlation.png", figures)
    corr = feat.corrwith(train.loc[feat.index, "label"]).abs().nlargest(10)

    # Early warning per held-out validation engine (full run-to-failure histories)
    val = train[train.unit.isin(meta["val_units"])]
    Xv = build_features(val, meta["sensors"], meta["windows"], meta["lags"])
    v = val.loc[Xv.index, ["unit", "rul"]].assign(p=model.predict_proba(Xv)[:, 1])
    lead = v[v.p >= meta["alert_threshold"]].groupby("unit")["rul"].max()
    meta["early_warning"] = {"engines": len(meta["val_units"]), "engines_alerted": int(len(lead)),
                             "median_first_alert_rul": float(lead.median()),
                             "engines_first_alert_before_horizon": int((lead > meta["horizon_cycles"]).sum())}
    (ROOT / cfg["paths"]["metadata"]).write_text(json.dumps(meta, indent=2))

    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_positive_rate"]
    table = lambda data: ["| Model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"] + [
        f"| {n} | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |" for n, m in data.items()]
    lines = ["# Model evaluation report", "", f"Selected model: **{best}** (highest grouped-CV PR-AUC).",
             f"Warning threshold {meta['warning_threshold']:.3f}, alert threshold {meta['alert_threshold']:.3f} "
             "(both chosen on validation engines).", "", "## Validation", "",
             *table({n: r["validation"] for n, r in meta["results"].items()}), "",
             "## Official test set", "", *table(rows), "",
             f"Confusion matrix, selected model [[TN, FP], [FN, TP]]: {rows[best]['confusion_matrix']}", "",
             "## Early warning on validation engines", "", json.dumps(meta["early_warning"]), "",
             "## Top model features", ""] + [f"- {k}: {v:.3f}" for k, v in meta["top_features"].items()] + [
             "", "## Strongest absolute correlations with the label (training)", ""] + [
             f"- {k}: {v:.3f}" for k, v in corr.items()]
    (ROOT / "reports/model_evaluation_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
