"""Tune feature extensions on validation and compare them on the held-out test set."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
from lightgbm import LGBMClassifier, early_stopping
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from build_extension_features import KEYS, VARIANTS


MODELS = ("logistic_regression", "lightgbm")
BASE_METHODS = ("frequency", "recency", *MODELS)
LABEL_COLUMNS = KEYS + ["label"]


class RankingMetrics:
    def __init__(self, base, cutoffs):
        self.users = base["user_id"].to_numpy()
        self.products = base["product_id"].to_numpy()
        self.labels = base["label"].to_numpy()
        self.cutoffs = cutoffs
        counts = np.bincount(self.users)
        active_users = counts > 0
        counts = counts[active_users]
        self.positives = np.bincount(self.users, weights=self.labels)[active_users]
        self.recall_users = self.positives > 0
        offsets = np.r_[0, np.cumsum(counts)[:-1]]
        steps = np.arange(max(cutoffs))
        self.indices = np.minimum(offsets[:, None] + steps, len(base) - 1)
        self.valid = steps < counts[:, None]

    def measure(self, scores):
        scores = np.asarray(scores, dtype=np.float32)
        if len(scores) != len(self.labels) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per candidate.")
        order = np.lexsort((self.products, -scores, self.users))
        hits = np.where(self.valid, self.labels[order[self.indices]], 0).cumsum(axis=1)
        return [{
            "k": k,
            "precision": float(hits[:, k - 1].mean() / k),
            "recall": float((hits[self.recall_users, k - 1] / self.positives[self.recall_users]).mean()),
            "precision_users": len(self.positives),
            "recall_users": int(self.recall_users.sum()),
        } for k in self.cutoffs]


def extend(base, feature_dir, variant, split, feature_names):
    path = feature_dir / f"{variant}_{split}.parquet"
    extra = pd.read_parquet(path)
    if not extra[KEYS].equals(base[KEYS]) or list(extra.columns) != KEYS + list(VARIANTS[variant]):
        raise ValueError(f"Unexpected extension columns or candidate alignment: {path}")
    return pd.concat([base[feature_names].astype("float32"), extra[list(VARIANTS[variant])]], axis=1)


def fit_variant(variant, train_x, train_y, val_x, val_y, ranking, config, grids, timings):
    start = perf_counter()
    preprocess = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    train_lr = preprocess.fit_transform(train_x)
    val_lr = preprocess.transform(val_x)
    timings.append((variant, "logistic_regression", "preprocess_train_validation", perf_counter() - start))
    models, trials = {}, []
    for method in MODELS:
        best_recall = -np.inf
        best_trial = None
        for grid in grids[method]:
            params = config[method]["parameters"] | grid
            start = perf_counter()
            if method == "logistic_regression":
                params.pop("penalty", None)
                estimator = LogisticRegression(**params)
                with threadpool_limits(limits=config[method]["fit_blas_threads"], user_api="blas"):
                    estimator.fit(train_lr, train_y)
                model = Pipeline([("preprocess", preprocess), ("model", estimator)])
                rounds = int(estimator.n_iter_[0])
            else:
                estimator = LGBMClassifier(**params)
                estimator.fit(
                    train_x, train_y, eval_X=val_x, eval_y=val_y,
                    eval_metric=config[method]["early_stopping_metric"],
                    callbacks=[early_stopping(config[method]["early_stopping_rounds"], verbose=False)],
                )
                model = estimator
                rounds = estimator.best_iteration_
            fit_seconds = perf_counter() - start
            start = perf_counter()
            scores = estimator.predict_proba(val_lr if method == "logistic_regression" else val_x)[:, 1]
            predict_seconds = perf_counter() - start
            recall = next(metric["recall"] for metric in ranking.measure(scores) if metric["k"] == 10)
            trial = {
                "variant": variant, "method": method, "parameters": json.dumps(grid),
                "validation_recall_at_10": recall, "iterations": rounds,
                "fit_seconds": fit_seconds, "predict_seconds": predict_seconds, "selected": False,
            }
            trials.append(trial)
            if recall > best_recall:
                best_recall, best_trial = recall, trial
                models[method] = (model, scores.astype(np.float32))
            print(f"{variant} / {method} {grid}: validation Recall@10={recall:.8f}", flush=True)
        best_trial["selected"] = True
    return models, trials


def add_metrics(rows, ranking, scores, split, variant, method):
    rows.extend(
        {"split": split, "variant": variant, "method": method, **metrics}
        for metrics in ranking.measure(scores)
    )


def read_base_scores(base_runs, split, method, base):
    scores = pd.read_parquet(base_runs / split / f"{method}_scores.parquet")
    if not scores[LABEL_COLUMNS].equals(base[LABEL_COLUMNS]):
        raise ValueError(f"Archived {split} {method} scores disagree with base candidates or labels.")
    return scores["score"].to_numpy()


def export_scores(results, split, variant, method, base, scores):
    target = results / split
    target.mkdir(parents=True, exist_ok=True)
    frame = base[LABEL_COLUMNS].assign(score=np.asarray(scores, dtype=np.float32), method=method)
    frame.to_parquet(target / f"{variant}_{method}_scores.parquet", index=False)


def run(project_root, output_dir):
    """Run the independent extension comparisons and write metrics and selected models."""
    start = perf_counter()
    processed, base_runs = (project_root / "data" / name for name in ("processed", "model_results"))
    feature_dir, results = output_dir / "features", output_dir / "results"
    model_dir = results / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((base_runs / "run_config.json").read_text(encoding="utf-8"))
    archived_trials = pd.read_csv(base_runs / "tuning_results.csv")
    grids = {method: archived_trials.loc[archived_trials.method == method, "parameters"].map(json.loads).tolist()
             for method in MODELS}
    names, cutoffs = config["features"], config["k_values"]
    train = pd.read_parquet(processed / config["input_files"]["train"])
    val = pd.read_parquet(processed / config["input_files"]["validation"])
    rank_val = RankingMetrics(val, cutoffs)
    rows, trials, timings, selected = [], [], [], {}
    for method in BASE_METHODS:
        add_metrics(rows, rank_val, read_base_scores(base_runs, "validation", method, val), "validation", "base", method)
    for variant in VARIANTS:
        train_x = extend(train, feature_dir, variant, "train", names)
        val_x = extend(val, feature_dir, variant, "val", names)
        fitted, grid_trials = fit_variant(variant, train_x, train.label, val_x, val.label, rank_val, config, grids, timings)
        trials.extend(grid_trials)
        del train_x, val_x
        selected[variant] = {}
        for method, (model, scores) in fitted.items():
            selected[variant][method] = model
            joblib.dump(model, model_dir / f"{variant}_{method}.joblib", compress=3)
            add_metrics(rows, rank_val, scores, "validation", variant, method)
            export_scores(results, "validation", variant, method, val, scores)
    del train, val, rank_val, fitted

    pd.DataFrame(trials).to_csv(results / "tuning_results.csv", index=False)
    print("All model settings selected. Scoring the held-out test candidates.", flush=True)
    test = pd.read_parquet(processed / config["input_files"]["test"])
    rank_test = RankingMetrics(test, cutoffs)
    for method in BASE_METHODS:
        add_metrics(rows, rank_test, read_base_scores(base_runs, "test", method, test), "test", "base", method)
    for variant, models in selected.items():
        test_x = extend(test, feature_dir, variant, "test", names)
        for method, model in models.items():
            score_start = perf_counter()
            scores = model.predict_proba(test_x)[:, 1]
            timings.append((variant, method, "predict_test", perf_counter() - score_start))
            add_metrics(rows, rank_test, scores, "test", variant, method)
            export_scores(results, "test", variant, method, test, scores)

    metrics = pd.DataFrame(rows)
    keys = ["split", "method", "k"]
    base = metrics.loc[metrics.variant == "base", keys + ["precision", "recall"]]
    metrics = metrics.merge(base, on=keys, suffixes=("", "_base"), validate="many_to_one")
    for metric in ("precision", "recall"):
        metrics[f"delta_{metric}_vs_base"] = metrics[metric] - metrics.pop(f"{metric}_base")
    metrics.to_csv(results / "metrics.csv", index=False)
    timings.append(("all", "all", "end_to_end_modeling", perf_counter() - start))
    pd.DataFrame(timings, columns=["variant", "method", "stage", "seconds"]).to_csv(results / "runtime.csv", index=False)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.project_root, args.output_dir or args.project_root / "data" / "feature_extensions")
