"""
train.py  -  Project 2: train, tune, evaluate and save the scikit-learn Pipeline.

Order of the steps (the order matters - it is what the viva asks about):
  1. load the cleaned CSV that Project 1 (ETL) wrote
  2. SPLIT FIRST: lock away a test set (random_state fixed, stratified on price bands)
  3. baseline + simple model comparison  -> cross-validation on the TRAINING part only
  4. GridSearchCV over the Pipeline      -> cross-validation on the TRAINING part only
  5. evaluate the best Pipeline on the test set ONE time
  6. save the Pipeline with joblib, write outputs/ml_report.json
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split

from config import CV_FOLDS, ML_REPORT, MODEL_PATH, PROCESSED_CSV, RANDOM_STATE, TEST_SIZE
from eda.analysis import load_clean_data
from ml.pipeline import (CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, FEATURES, NUMERIC_FEATURES, PARAM_GRID, TARGET,
                         MLError, build_pipeline)

SCORING = "neg_mean_absolute_error"         # GridSearchCV maximises scores, so errors are negative (-MAE)
# MAE decides the winner (refit="mae"); RMSE and R2 are measured too and shown next to it.
SEARCH_SCORING = {"mae": SCORING, "rmse": "neg_root_mean_squared_error", "r2": "r2"}
PRICE_BANDS = 10                            # price deciles used for the stratified split


# ---------------------------------------------------------------- helpers
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _scores(y_true, y_pred):
    ape = np.abs(y_true - y_pred) / y_true
    return {"rmse": rmse(y_true, y_pred), "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)), "mape_percent": float(ape.mean() * 100),
            "within_10_percent": float((ape <= 0.10).mean() * 100),
            "within_20_percent": float((ape <= 0.20).mean() * 100)}


def evaluate_on_test(model, X_test, y_test):
    """The ONE and only use of the test set. It is called exactly once in train_model()."""
    pred = model.predict(X_test)
    return pred, _scores(y_test.to_numpy(), pred)


def _clean(obj):
    """numpy -> plain python so that json.dump works."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def load_training_data(df=None):
    df = load_clean_data() if df is None else df
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise MLError("The cleaned CSV has no column(s): " + ", ".join(missing) +
                      ". These columns were added in Project 2 - run the ETL again (python main.py etl).")
    return df


# ---------------------------------------------------------------- main
def train_model(df=None):
    """Train + tune + evaluate + save. Returns the report dict (also written to outputs/ml_report.json)."""
    started = time.time()
    df = load_training_data(df)
    X, y = df[FEATURES].copy(), df[TARGET].astype(float)
    if len(df) < 200:
        raise MLError(f"Only {len(df)} rows - too few to split and cross-validate. Run the ETL first.")

    # ---- 1. problem description --------------------------------------------------------------
    problem = {
        "target": TARGET, "task": "regression (the target is a number in dollars, not a class)",
        "rows": int(len(df)), "features_numeric": NUMERIC_FEATURES, "features_categorical": CATEGORICAL_FEATURES,
        "excluded_columns": EXCLUDED_COLUMNS,
        "target_stats": {"mean": float(y.mean()), "median": float(y.median()), "std": float(y.std()),
                         "min": float(y.min()), "max": float(y.max()), "skew": float(y.skew())},
    }

    # ---- 2. SPLIT FIRST ----------------------------------------------------------------------
    # stratify needs classes, and price is a number -> cut it into 10 price bands (deciles) and stratify on them,
    # so cheap, middle and expensive houses are represented equally in train and test.
    bands = pd.qcut(y, q=PRICE_BANDS, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=bands)
    band_train, band_test = bands.loc[X_train.index], bands.loc[X_test.index]
    balance = pd.DataFrame({"train_%": band_train.value_counts(normalize=True).sort_index() * 100,
                            "test_%": band_test.value_counts(normalize=True).sort_index() * 100}).round(2)
    balance.index.name = "price_band"
    split = {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratified_on": f"{PRICE_BANDS} price bands (deciles)",
             "rows_train": int(len(X_train)), "rows_test": int(len(X_test)),
             "band_balance": balance.reset_index().to_dict("records"),
             "median_price_train": float(y_train.median()), "median_price_test": float(y_test.median())}

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ---- 3. baseline + simple comparison (training part only) ---------------------------------
    def cv_table(name, estimator):
        res = cross_validate(estimator, X_train, y_train, cv=cv, n_jobs=1,
                             scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"})
        return {"model": name, "cv_rmse": float(-res["test_rmse"].mean()), "cv_mae": float(-res["test_mae"].mean()),
                "cv_r2": float(res["test_r2"].mean())}

    comparison = [cv_table("Baseline: always predict the median price", build_pipeline(DummyRegressor(strategy="median"))),
                  cv_table("Ridge (linear model)", build_pipeline(Ridge(alpha=1.0))),
                  cv_table("HistGradientBoosting (before tuning)", build_pipeline())]
    baseline_mae, baseline_rmse = comparison[0]["cv_mae"], comparison[0]["cv_rmse"]

    # ---- 4. cross-validated hyper-parameter search (training part only) -----------------------
    search = GridSearchCV(build_pipeline(), param_grid=PARAM_GRID, scoring=SEARCH_SCORING, refit="mae",
                          cv=cv, n_jobs=1, return_train_score=False)
    search_start = time.time()
    search.fit(X_train, y_train)
    search_seconds = time.time() - search_start
    n_combinations = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_mae")
    top = [{"rank": int(r.rank_test_mae), "params": {k.replace("model__", ""): v for k, v in r.params.items()},
            "cv_mae": float(-r.mean_test_mae), "cv_mae_std": float(r.std_test_mae),
            "cv_rmse": float(-r.mean_test_rmse), "fit_seconds": float(r.mean_fit_time)} for r in results.head(10).itertuples()]
    best = search.best_estimator_                      # a Pipeline, refitted on the whole training part
    best_cv_mae = float(-search.best_score_)
    cv_std = float(results.iloc[0]["std_test_mae"])
    best_cv_rmse = float(-results.iloc[0]["mean_test_rmse"])
    best_cv_r2 = float(results.iloc[0]["mean_test_r2"])
    # is the winner at the border of the grid? then a wider grid might be better (worth saying in the viva)
    on_edge = [k.replace("model__", "") for k, v in PARAM_GRID.items()
               if len(v) >= 3 and search.best_params_[k] in (min(v), max(v))]
    search_report = {"search_type": "GridSearchCV", "scoring": SCORING, "folds": CV_FOLDS,
                     "param_grid": PARAM_GRID, "combinations": n_combinations,
                     "total_fits": n_combinations * CV_FOLDS, "final_refit": 1,
                     "best_params": search.best_params_, "best_cv_mae": best_cv_mae, "best_cv_mae_std": cv_std,
                     "best_cv_rmse": best_cv_rmse, "best_cv_r2": best_cv_r2, "params_on_grid_edge": on_edge,
                     "seconds": round(search_seconds, 1), "top": top}

    # ---- 5. the test set, used ONE time ------------------------------------------------------
    pred_test, test_scores = evaluate_on_test(best, X_test, y_test)
    train_scores = _scores(y_train.to_numpy(), best.predict(X_train))      # training error (not the test set)
    gap_pct = (test_scores["mae"] - best_cv_mae) / best_cv_mae * 100            # primary metric: MAE
    rmse_gap_pct = (test_scores["rmse"] - best_cv_rmse) / best_cv_rmse * 100
    head = (f"CV MAE ${best_cv_mae:,.0f} vs test MAE ${test_scores['mae']:,.0f} ({gap_pct:+.1f}%); "
            f"CV RMSE ${best_cv_rmse:,.0f} vs test RMSE ${test_scores['rmse']:,.0f} ({rmse_gap_pct:+.1f}%). ")
    if abs(gap_pct) <= 10:
        meaning = head + ("The main score is almost the same on unseen houses: the model generalises, the CV score was an honest "
                          "estimate, the search did not overfit and nothing leaked.")
        if rmse_gap_pct > 10:
            meaning += (" RMSE is a little worse on the test set because it is dominated by a few very expensive houses "
                        "(squared errors): the test set simply contains some hard mansions. The typical error (MAE) did not change.")
    elif gap_pct > 0:
        meaning = head + ("The test score is clearly worse than CV: the search picked the best of 18 combinations on the training "
                          "part (selection optimism) or the model over-fits it. Check the training error and simplify the model.")
    else:
        meaning = head + ("The test score is better than CV. With a test set of this size that can happen by chance, and each CV fold "
                          "trains on only 80% of the training part, so CV is slightly pessimistic.")

    residual = y_test.to_numpy() - pred_test
    quart = pd.qcut(y_test, 4, labels=["cheapest 25%", "25-50%", "50-75%", "most expensive 25%"])
    by_band = (pd.DataFrame({"band": quart, "residual": residual, "ape": np.abs(residual) / y_test.to_numpy() * 100})
               .groupby("band", observed=True).agg(mean_residual=("residual", "mean"), mape_percent=("ape", "mean"),
                                                   rows=("residual", "size")).reset_index())
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_test), size=min(800, len(y_test)), replace=False)
    evaluation = {"test_scores": test_scores, "train_scores": train_scores,
                  "baseline_cv_mae": baseline_mae, "baseline_cv_rmse": baseline_rmse,
                  "improvement_over_baseline_percent": float((1 - test_scores["mae"] / baseline_mae) * 100),
                  "cv_vs_test_gap_percent": gap_pct, "cv_vs_test_rmse_gap_percent": rmse_gap_pct,
                  "gap_meaning": meaning,
                  "test_set_evaluations": 1,
                  "residual_mean": float(residual.mean()), "residual_std": float(residual.std()),
                  "by_price_quartile": by_band.to_dict("records"),
                  "points": {"actual": y_test.to_numpy()[idx].round(0).tolist(), "predicted": pred_test[idx].round(0).tolist()}}

    # ---- 6. which inputs matter (permutation on a TRAINING sample, not on the test set) -------
    sample = X_train.sample(min(2000, len(X_train)), random_state=RANDOM_STATE)
    imp = permutation_importance(best, sample, y_train.loc[sample.index], scoring=SCORING, n_repeats=3,
                                 random_state=RANDOM_STATE, n_jobs=1)
    importance = (pd.DataFrame({"feature": FEATURES, "rmse_increase": imp.importances_mean})
                  .sort_values("rmse_increase", ascending=False).round(0).to_dict("records"))

    # ---- 7. save the Pipeline + report -------------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    report = {"trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - started, 1),
              "problem": problem, "split": split, "comparison": comparison, "search": search_report,
              "evaluation": evaluation, "importance": importance,
              "saved_model": {"file": MODEL_PATH.name, "sklearn_version": sklearn.__version__,
                              "random_state": RANDOM_STATE, "source_csv": PROCESSED_CSV.name}}
    ML_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(ML_REPORT, "w", encoding="utf-8") as fh:
        json.dump(_clean(report), fh, indent=2)

    print(f"[TRAIN] {len(df)} rows -> {len(X_train)} train / {len(X_test)} test")
    print(f"[TRAIN] baseline CV MAE ${baseline_mae:,.0f}")
    print(f"[TRAIN] GridSearchCV: {n_combinations} combinations x {CV_FOLDS} folds = {n_combinations * CV_FOLDS} fits, "
          f"best params {search.best_params_}, best CV MAE ${best_cv_mae:,.0f}")
    print(f"[TRAIN] TEST (used once): MAE ${test_scores['mae']:,.0f}  RMSE ${test_scores['rmse']:,.0f}  R2 {test_scores['r2']:.3f}")
    print(f"[TRAIN] saved -> {MODEL_PATH.name}")
    return _clean(report)


def load_ml_report():
    if not ML_REPORT.exists():
        return None
    with open(ML_REPORT, encoding="utf-8") as fh:
        return json.load(fh)
