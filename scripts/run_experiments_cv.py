"""Experiment protocol used for the journal article (two-stage CS2 system).

Same data, split, filter and classifiers as scripts/legacy_v1/run_experiments.py (--mode fast), but:
  * imputation and scaling are fitted on the training split only;
  * the number of PCA components is chosen by 5-fold stratified CV on the training split;
  * team-swap augmentation is applied to training data only (inside each CV fold as well).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from src.binary_filter import (  # noqa: E402
    apply_filter,
    create_filter_features,
    create_filter_target,
    train_binary_filter,
)
from src.data_loader import load_matches  # noqa: E402
from src.features import compute_team_distances_augmented, difference_distance  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402

PREDICTORS = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM", "CatBoost"]
PCA_GRID = [*range(1, 40, 2), 40]
N_FOLDS = 5


def swap_augment(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    return pd.concat([X, -X], ignore_index=True), np.concatenate([y, 1 - y])


def make_pipeline(clf: Any, k: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=k, random_state=config.RANDOM_STATE)),
            ("clf", clone(clf)),
        ]
    )


def select_k(clf: Any, X: pd.DataFrame, y: np.ndarray, augment: bool) -> tuple[int, dict[int, float]]:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    folds = list(skf.split(X, y))
    scores: dict[int, float] = {}
    for k in [k for k in PCA_GRID if k <= X.shape[1]]:
        accs = []
        for tr, va in folds:
            X_tr, y_tr = X.iloc[tr], y[tr]
            if augment:
                X_tr, y_tr = swap_augment(X_tr, y_tr)
            model = make_pipeline(clf, k).fit(X_tr, y_tr)
            accs.append(float((model.predict(X.iloc[va]) == y[va]).mean()))
        scores[k] = float(np.mean(accs))
    best_k = max(scores, key=lambda k: (scores[k], -k))
    return best_k, scores


def wilson(correct: int, n: int, z: float = 1.96) -> list[float]:
    p = correct / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return [round(float(100 * (center - half)), 1), round(float(100 * (center + half)), 1)]


def accepted_by_confidence(proba: np.ndarray, n_accept: int) -> np.ndarray:
    confidence = np.abs(proba - 0.5)
    mask = np.zeros(len(proba), dtype=bool)
    mask[np.argsort(-confidence, kind="stable")[:n_accept]] = True
    return mask


def run_dataset(name: str, json_path: Path, augment: bool) -> dict[str, Any]:
    df_raw = load_matches(json_path=json_path, header_path=None)
    reasons = (
        df_raw.get("match|noPredictionReason", pd.Series("", index=df_raw.index)).fillna("").astype(str).str.strip()
    )
    filter_y_raw = create_filter_target(pd.DataFrame({"noPredictionReason": reasons}))
    df = preprocess(df_raw, impute=False)

    out: dict[str, Any] = {
        "dataset": name,
        "n_total": len(df_raw),
        "n_with_winner": len(df),
        "reasons_all": reasons.replace("", "<empty>").value_counts().to_dict(),
        "reasons_with_winner": reasons.loc[df.index].replace("", "<empty>").value_counts().to_dict(),
    }

    y = df["y"].astype(int).to_numpy()
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )
    out.update(n_train=len(train_idx), n_test=len(test_idx), train_team1_share=float(y[train_idx].mean()))

    # Level 1: Binary-Filter on meta-features, imputed with training means.
    filter_y = np.asarray(filter_y_raw)[df.index.to_numpy()]
    X_meta = create_filter_features(df, impute=False)
    meta_imputer = SimpleImputer(strategy="mean").fit(X_meta.iloc[train_idx])
    X_meta = pd.DataFrame(meta_imputer.transform(X_meta), columns=X_meta.columns, index=X_meta.index)
    flt = train_binary_filter(X_meta.iloc[train_idx], filter_y[train_idx], dataset_name=name)
    accepted = apply_filter(X_meta.iloc[test_idx], flt["best_model"], flt["best_scaler"]) == 1
    cm = confusion_matrix(filter_y[test_idx], accepted.astype(int), labels=[0, 1])
    out["filter"] = {
        "inner_holdout": flt["results_df"].round(4).to_dict(orient="records"),
        "best_model": flt["best_model_name"],
        "test_confusion_matrix [[TN,FP],[FN,TP]]": cm.tolist(),
        "test_accuracy": float((cm[0, 0] + cm[1, 1]) / cm.sum()),
        "test_f1_macro": float(f1_score(filter_y[test_idx], accepted.astype(int), average="macro")),
        "coverage": float(accepted.mean()),
        "n_accepted": int(accepted.sum()),
    }

    # Level 2: Match-Predictor on difference features.
    _, _, dist, *_ = compute_team_distances_augmented(df, difference_distance)
    X = dist.drop(columns=["y"]).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.iloc[train_idx].notna().any()]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    out["n_difference_features"] = X.shape[1]

    classifiers = config.get_classifiers(random_state=config.RANDOM_STATE, fast=True)
    rows = []
    for clf_name in PREDICTORS:
        best_k, cv_scores = select_k(classifiers[clf_name], X_train, y_train, augment)
        X_fit, y_fit = swap_augment(X_train, y_train) if augment else (X_train, y_train)
        model = make_pipeline(classifiers[clf_name], best_k).fit(X_fit, y_fit)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        hit = pred == y_test
        conf_mask = accepted_by_confidence(proba, int(accepted.sum()))
        rows.append(
            {
                "model": clf_name,
                "best_k": best_k,
                "cv_accuracy": round(100 * cv_scores[best_k], 1),
                "baseline_acc": round(100 * hit.mean(), 1),
                "baseline_correct": int(hit.sum()),
                "proposed_acc": round(100 * hit[accepted].mean(), 1),
                "proposed_correct": int(hit[accepted].sum()),
                "confidence_reject_acc_same_coverage": round(100 * hit[conf_mask].mean(), 1),
                "roc_auc_full_test": round(float(roc_auc_score(y_test, proba)), 3),
                "roc_auc_accepted": round(float(roc_auc_score(y_test[accepted], proba[accepted])), 3),
                "recall_team1": round(100 * hit[y_test == 1].mean(), 1),
                "recall_team2": round(100 * hit[y_test == 0].mean(), 1),
                "baseline_ci": wilson(int(hit.sum()), len(hit)),
                "proposed_ci": wilson(int(hit[accepted].sum()), int(accepted.sum())),
                "cv_curve": {k: round(v, 4) for k, v in cv_scores.items()},
            }
        )
        print(
            f"[{name}] {clf_name}: k={best_k} base={rows[-1]['baseline_acc']} prop={rows[-1]['proposed_acc']}",
            flush=True,
        )
    out["predictor"] = rows

    # Experiment 3: filter on difference features (imputed with training means).
    diff_imputer = SimpleImputer(strategy="mean", keep_empty_features=True).fit(X_train)
    Xd_train = pd.DataFrame(diff_imputer.transform(X_train), columns=X.columns)
    Xd_test = pd.DataFrame(diff_imputer.transform(X_test), columns=X.columns)
    flt_d = train_binary_filter(Xd_train, filter_y[train_idx], dataset_name=name)
    accepted_d = apply_filter(Xd_test, flt_d["best_model"], flt_d["best_scaler"]) == 1
    exp3 = []
    for clf_name in PREDICTORS:
        r = next(r for r in rows if r["model"] == clf_name)
        X_fit, y_fit = swap_augment(X_train, y_train) if augment else (X_train, y_train)
        model = make_pipeline(classifiers[clf_name], r["best_k"]).fit(X_fit, y_fit)
        hit = model.predict(X_test) == y_test
        exp3.append({"model": clf_name, "proposed_acc": round(100 * hit[accepted_d].mean(), 1)})
    out["distance_filter"] = {"coverage": float(accepted_d.mean()), "results": exp3}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-60", type=Path, required=True)
    parser.add_argument("--json-90", type=Path, required=True)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/results_cv.json"))
    args = parser.parse_args()

    results = [
        run_dataset("60d", args.json_60, augment=not args.no_augment),
        run_dataset("90d", args.json_90, augment=not args.no_augment),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
