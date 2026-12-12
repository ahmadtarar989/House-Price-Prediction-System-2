"""
viva.py  -  the sample viva questions of the rubric, answered with the REAL numbers of your last training run.
Shown by `python main.py viva` and on the dashboard page "Model" (tab Viva sheet).
"""
from config import MODEL_PATH
from ml.pipeline import PARAM_GRID


def viva_sheet(r):
    """r = report dict (outputs/ml_report.json). Returns a list of (question, answer)."""
    p, sp, se, ev, cmp_ = r["problem"], r["split"], r["search"], r["evaluation"], r["comparison"]
    ts, bp = ev["test_scores"], se["best_params"]
    skew = p["target_stats"]["skew"]
    grid = ", ".join(f"{k} in {v}" for k, v in PARAM_GRID.items())
    return [
        ("1. What is your target, and is this classification or regression? How balanced are the classes?",
         f"The target is `price` (dollars). It is a REGRESSION problem, so there are no classes. The 'balance' question is about "
         f"the shape of the target: prices are right-skewed (skew {skew:.2f}, mean ${p['target_stats']['mean']:,.0f} above median "
         f"${p['target_stats']['median']:,.0f}). I cut price into 10 bands and used them for `stratify`, so train and test contain "
         f"the same share of cheap, middle and expensive houses. Dataset: {p['rows']:,} rows."),
        ("2. Why must the scaler sit inside the Pipeline? What leaks if it does not?",
         "Cross-validation splits the training part into folds. If I scale (or impute / one-hot encode) BEFORE the search, the mean, "
         "std, medians and categories are computed with the validation fold included, so the validation fold 'has already been seen' "
         "and the CV score is too optimistic. Inside the Pipeline, every fold fits the scaler on its own 80% only and only "
         "transforms the validation fold. The same is true for the test set: it is only transformed, never fitted."),
        ("3. Why do you write model__C and not just C in the parameter grid?",
         f"GridSearchCV tunes the whole Pipeline, which has several steps (`preprocess` and `model`). The double underscore routes the "
         f"parameter to a step: `model__learning_rate` = parameter `learning_rate` of the step named `model`. Without the prefix "
         f"sklearn would not know which step the parameter belongs to and would raise an error. (My model is gradient boosting, so my "
         f"names are `model__learning_rate`, `model__max_leaf_nodes`, `model__min_samples_leaf` instead of `model__C`.)"),
        ("4. How many models did your search train in total (combinations x folds)?",
         f"{se['combinations']} combinations ({grid}) x {se['folds']} folds = {se['total_fits']} fits, plus 1 final refit of the "
         f"best combination on the whole training part ({sp['rows_train']:,} rows)."),
        ("5. Why did you choose this scoring metric over accuracy?",
         f"Accuracy counts exact class hits; it does not exist for a number like price (a prediction is never exactly right). "
         f"I chose MAE (`{se['scoring']}`): the typical error in dollars, easy to explain, and not dominated by a few very "
         f"expensive houses because prices are skewed. I also measure RMSE (punishes big misses) and R2 (share of variation "
         f"explained). Baseline (always predict the median) has CV MAE ${ev['baseline_cv_mae']:,.0f}; my model has "
         f"${ts['mae']:,.0f} on the test set, {ev['improvement_over_baseline_percent']:.0f}% better (R2 {ts['r2']:.2f})."),
        ("6. Your CV score and test score differ. What does the gap tell you?",
         f"{ev['gap_meaning']} (Training MAE is ${ev['train_scores']['mae']:,.0f}, a bit lower than test, as expected on data the model has seen.)"),
        ("7. When did you first touch the test set, and how many times?",
         f"Right after the split I locked it away and did not look at it. Baseline, model comparison, the search and the feature "
         f"importance all used only the training part. The test set was used ONE time ({ev['test_set_evaluations']}), at the very end, "
         f"to score the final best Pipeline. If I had tuned on it, the test score would no longer be an honest estimate."),
        ("8. Load your saved Pipeline and predict one new row now.",
         f"Run `python main.py predict` (or use the Predict page). Code: `model = joblib.load('{MODEL_PATH.name}')`; "
         f"`model.predict(pd.DataFrame([house]))`. The file holds the whole Pipeline, so imputing, scaling and one-hot encoding "
         f"happen automatically. Seeds: random_state={sp['random_state']} in the split, the KFold and the model, so a re-run gives "
         f"the same numbers on the same CSV. requirements.txt pins the libraries (scikit-learn {r['saved_model']['sklearn_version']})."),
    ]
