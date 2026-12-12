# Viva notes (simple language)

**ETL** = Extract, Transform, Load: get data, clean it, store it. **EDA** = look at the clean data with statistics and plots.

## Extract (API)
- Endpoint: `/listings/sale` on the base URL. Query parameters: `city`, `state` (area), `status` (active only), `limit` (rows per call), `offset` (skip rows = next page).
- Status codes: 200 ok, 401 wrong key, 404 wrong URL, 429 too many requests, 500 server error.
- 429 / 500: `_get_json()` in `etl/extract.py` waits and retries (up to 3 times), then stops with a clear error.
- The key is in `.env`, not in the code, because code goes to GitHub and anyone could use the key. `.env` is in `.gitignore`.
  `pydantic-settings` (`config.py`) reads `.env` into a typed `Settings` class and complains if the key is missing.

## Transform (pandas)
- Steps: fix types, remove duplicates, drop rows without key fields, fill other missing values, add features, flag outliers.
- The dashboard (Transform tab) shows the row count before and after every step.
- Median for numbers (extreme prices do not move it), most common value for text.
- Outliers are flagged, not removed: expensive homes are real listings.

## Validate (Pydantic)
- `ListingRecord(BaseModel)` in `models/schemas.py`; `Field(gt=0)` means greater than 0, `ge` = greater or equal, `le` = less or equal, `pattern` = regex.
- A bad row is not crashing the pipeline: `validate.py` catches `ValidationError`, writes the reason, and saves the row in `rejected_records.csv`.
- The Validate tab has a form to break a rule live (e.g. price = -5).

## Load (CSV)
- `df.to_csv(path, index=False)`: `index=False` leaves out pandas' row numbers (0, 1, 2...), otherwise an extra unnamed column appears when the file is read again.
- A re-run replaces the file (write mode) and repeated ids are removed in transform, so there are no duplicates.
- Reload with `pd.read_csv` (Load tab).

## EDA
- Question -> statistic or plot -> finding. The findings are generated from the data, nothing is typed by hand.
- Live question: Live query tab (filter + `groupby`), or in code: `df[df["price"] > 500000].groupby("property_type")["price"].median()`.

## Why each library
requests (API) | pydantic-settings (.env) | pandas (tables) | NumPy (percentile for IQR, np.where, np.clip) | Pydantic (validation) | matplotlib (plots) | Streamlit (dashboard).


---

# Project 2 viva notes (scikit-learn Pipeline)

Run `python main.py viva` after training: it prints the answers to the 8 sample questions with YOUR numbers.

## Order of the pipeline (learn this order)
1. Load the cleaned CSV of Project 1.
2. **Split first**: `train_test_split(test_size=0.2, random_state=42, stratify=price_bands)`. The test set is locked away.
3. Baseline (`DummyRegressor`, median) and a simple comparison (Ridge) by cross-validation on the training part.
4. `GridSearchCV(Pipeline, PARAM_GRID, scoring=MAE, cv=KFold(5))`: 18 x 5 = 90 fits, then the best one is refitted on the whole training part.
5. **Test set, one time**: predict, MAE / RMSE / R2, residuals, compare with the CV score.
6. `joblib.dump(pipeline)`; later `joblib.load` and `predict` on a new row.

## Key words
- **Pipeline**: chain of steps (preprocess, model) that behaves like one model: `fit` and `predict` run all the steps.
- **ColumnTransformer**: different steps for different columns (numbers: median + scaler; zip_code: most frequent + one-hot).
- **Data leakage**: information from validation/test data used while learning (scaler mean, imputer median, encoder categories, tuning on test).
- **`model__learning_rate`**: `<step name>__<parameter>`; tells GridSearchCV which step gets the value.
- **stratify**: keep the same mix in train and test. Price is a number, so I stratify on 10 price bands (quantile bins).
- **CV vs test**: CV is the score used to choose; test is the honest final score. Close = no overfitting, no leakage.
- **MAE** typical error in dollars; **RMSE** same idea but large errors count more; **R2** share of variation explained.
- **Residual** = actual - predicted. Centred around 0 = no bias; check expensive vs cheap houses.

## Common ways to lose marks (and where this project is safe)
| Mistake | In this project |
|---|---|
| Scaler or encoder fitted before the split | all of them are inside the Pipeline (`ml/pipeline.py`); the split happens first (`ml/train.py`) |
| Test set used to choose hyper-parameters | the search only sees `X_train`; the test set is used once in `evaluate_on_test` |
| Only accuracy on imbalanced data | regression: MAE + RMSE + R2 and a baseline; residuals by price band |
| Leakage through a feature | `price_per_sqft` and `price_outlier` are excluded (`EXCLUDED_COLUMNS`) |

## Day-before checklist
- [ ] Fresh terminal: `python -m uvicorn api_server:app --port 8000` then `python main.py` works end to end.
- [ ] `.env` exists and is NOT in GitHub; `requirements.txt` and README are in the repo.
- [ ] You know your numbers: rows in/out, best CV MAE, test MAE / RMSE / R2, best parameters, number of fits (90).
- [ ] `python main.py predict` works (the saved Pipeline loads and predicts one new row).
- [ ] Every group member has commits on GitHub and can explain every file (including `ml/`).
