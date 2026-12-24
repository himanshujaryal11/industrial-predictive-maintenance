"""Train and compare models. Run: python -m src.modeling.train"""
import json

import joblib
import mlflow
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.dataset import ROOT, load_config, load_data
from src.features import build_features, select_sensors
from src.modeling.evaluate import compute_metrics


def split_units(train, cfg):
    return train_test_split(np.sort(train.unit.unique()), test_size=cfg["split"]["val_fraction"],
                            random_state=cfg["split"]["random_state"])


def candidates(seed, pos_weight):
    return {
        "logistic_regression": (
            Pipeline([("scale", StandardScaler()),
                      ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
            {"model__C": [0.001, 0.01, 0.1, 1.0]}),
        "random_forest": (
            Pipeline([("model", RandomForestClassifier(class_weight="balanced_subsample",
                                                       random_state=seed, n_jobs=-1))]),
            {"model__n_estimators": [100, 150], "model__max_depth": [6, 10],
             "model__min_samples_leaf": [5, 20]}),
        "xgboost": (
            Pipeline([("model", XGBClassifier(scale_pos_weight=pos_weight, random_state=seed,
                                              n_jobs=-1, eval_metric="aucpr"))]),
            {"model__n_estimators": [150, 300], "model__max_depth": [3, 5],
             "model__learning_rate": [0.03, 0.1], "model__subsample": [0.8, 1.0]}),
        "lightgbm": (
            Pipeline([("model", LGBMClassifier(scale_pos_weight=pos_weight, random_state=seed,
                                               n_jobs=-1, verbose=-1))]),
            {"model__n_estimators": [150, 300], "model__num_leaves": [7, 15, 31],
             "model__learning_rate": [0.03, 0.1]}),
    }


def choose_thresholds(y, p, min_recall):
    """Alert = best F1. Warning = highest threshold still reaching min_recall."""
    precision, recall, thr = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    alert = float(thr[f1.argmax()])
    warning = float(thr[recall >= min_recall].max())
    return min(warning, alert), alert


def main():
    cfg = load_config()
    seed = cfg["split"]["random_state"]
    train, _ = load_data(cfg)
    fit_units, val_units = split_units(train, cfg)
    fit = train[train.unit.isin(fit_units)]
    val = train[train.unit.isin(val_units)]
    sensors = select_sensors(fit)
    f = cfg["features"]
    X_fit = build_features(fit, sensors, f["windows"], f["lags"])
    X_val = build_features(val, sensors, f["windows"], f["lags"])
    y_fit, y_val, groups = fit.loc[X_fit.index, "label"], val.loc[X_val.index, "label"], fit.loc[X_fit.index, "unit"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    results, models = {}, {}
    for name, (pipe, grid) in candidates(seed, float((y_fit == 0).sum() / y_fit.sum())).items():
        with mlflow.start_run(run_name=name):
            search = RandomizedSearchCV(pipe, grid, n_iter=cfg["training"]["search_iterations"],
                                        scoring="average_precision", random_state=seed,
                                        cv=GroupKFold(cfg["training"]["cv_folds"]))
            search.fit(X_fit, y_fit, groups=groups)
            model = search.best_estimator_
            p = model.predict_proba(X_val)[:, 1]
            warning, alert = choose_thresholds(y_val, p, cfg["thresholds"]["warning_min_recall"])
            res = {"cv_pr_auc": float(search.best_score_),
                   "val_pr_auc": float(average_precision_score(y_val, p)),
                   "warning_threshold": warning, "alert_threshold": alert,
                   "validation": compute_metrics(y_val, p, alert),
                   "train": compute_metrics(y_fit, model.predict_proba(X_fit)[:, 1], alert),
                   "params": search.best_params_}
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics({"cv_pr_auc": res["cv_pr_auc"], "val_pr_auc": res["val_pr_auc"],
                                "warning_threshold": warning, "alert_threshold": alert})
            for split in ("train", "validation"):
                mlflow.log_metrics({f"{split}_{k}": v for k, v in res[split].items() if isinstance(v, float)})
            joblib.dump(model, ROOT / f"models/{name}.pkl", compress=3)
            results[name], models[name] = res, model
            print(name, round(res["cv_pr_auc"], 4), round(res["val_pr_auc"], 4))

    # Selection uses grouped CV on training engines; validation sets thresholds; test is untouched.
    best = max(results, key=lambda n: results[n]["cv_pr_auc"])
    with mlflow.start_run(run_name=f"selected_{best}"):
        mlflow.log_param("selected_model", best)
    joblib.dump(models[best], ROOT / cfg["paths"]["model"], compress=3)
    meta = {"best_model": best, "sensors": sensors, "windows": f["windows"], "lags": f["lags"],
            "horizon_cycles": cfg["target"]["horizon_cycles"],
            "warning_threshold": results[best]["warning_threshold"],
            "alert_threshold": results[best]["alert_threshold"],
            "val_units": sorted(int(u) for u in val_units),
            "feature_names": list(X_fit.columns), "results": results}
    (ROOT / cfg["paths"]["metadata"]).write_text(json.dumps(meta, indent=2))
    X_fit.assign(label=y_fit).to_csv(ROOT / cfg["data"]["processed_dir"] / "train_features.csv", index=False)
    print("selected:", best)


if __name__ == "__main__":
    main()
