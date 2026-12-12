# House Price Prediction System

**Phase 01 (Project 1): ETL + Exploratory Data Analysis (EDA), dashboard in Streamlit**
**Phase 02 (Project 2): scikit-learn Pipeline, cross-validated search, held-out test set - see section "Project 2" at the end**

## 1. Objective
Download housing listings from an API, clean and validate them, store the result as a CSV
file, and explore it with statistics and plots. The clean data prepares for a price model in a later phase.

## 2. Scope
Included: Extract (API), Transform (pandas), Validate (Pydantic), Load (CSV), EDA, Streamlit dashboard.
Not included in Phase 01: machine learning (added in Phase 02, below), deployment.

## 3. Technologies (all of them are used)
| Library | Used for |
|---|---|
| requests | calling the API (headers, query parameters, status codes, retry) |
| pydantic-settings | reading the API key and settings from `.env` (`config.py`) |
| pandas | DataFrame, cleaning, `to_csv` / `read_csv`, groupby |
| numpy | IQR outliers (`np.percentile`), `np.where`, `np.clip` |
| pydantic | `ListingRecord` model with `Field` constraints |
| matplotlib | EDA plots |
| streamlit | dashboard |

## 4. Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```
Open the file **`.env`** and replace `your_api_key_here` with your real API key:
```
API_KEY=your_real_key
```
`.env` is in `.gitignore`, so the key is never uploaded to GitHub.
`.env.example` shows every setting that can be changed (city, state, number of records...).

## 5. Run
```bash
streamlit run app.py     # dashboard, click "Run pipeline"
python main.py           # same pipeline in the terminal (ETL + EDA findings)
python main.py etl       # only ETL
python main.py eda       # only EDA (needs the CSV from the ETL)
```

## 6. Project structure
```
House-Price-Prediction-System/
├── .env                      API key (private)
├── .env.example              template of all settings
├── config.py                 pydantic-settings Settings class + file paths
├── main.py                   runs ETL (and EDA) from the terminal
├── app.py                    Streamlit dashboard
├── utils.py                  NumPy IQR helper
├── etl/   extract.py  transform.py  validate.py  load.py
├── models/schemas.py         Pydantic ListingRecord
├── eda/analysis.py           EDA questions, statistics, plots
├── data/processed/           cleaned_listings.csv, rejected_records.csv   (created by the run)
└── outputs/etl_report.json   numbers shown in the dashboard             (created by the run)
```

## 7. The API request
```
GET {API_BASE_URL}{API_ENDPOINT}?city=Austin&state=TX&status=Active&limit=500&offset=0
Header:  X-Api-Key: <your key>
```
| Query parameter | Meaning |
|---|---|
| city, state | which area to search |
| status | Active listings only |
| limit | rows per request (max 500) |
| offset | how many rows to skip (used to read the next page) |

| Status | What the code does (`etl/extract.py`) |
|---|---|
| 200 | read the JSON |
| 401 / 403 | stop: key wrong or no access |
| 404 | stop: wrong URL |
| 429 | wait (`Retry-After` header or 2, 4, 8 s) and retry |
| 500 / 502 / 503 / 504 | wait and retry, up to `max_retries` (3) times |

The default settings are for the RentCast sale-listings API. Another API can be used by changing
`API_BASE_URL`, `API_ENDPOINT`, `API_KEY_HEADER` in `.env` and the column mapping in `config.py` / `transform.py`.

## 8. ETL steps
1. **Extract**: call the API, page through the results, keep the columns we need.
2. **Transform**: fix types, remove duplicates (identical rows and repeated ids), drop rows without id / price / area / date,
   fill other gaps (median / most common value), add `property_age` and `price_per_sqft`, flag price outliers.
   Every step logs what was done, why, and the row count before and after.
3. **Validate**: each row is checked by `ListingRecord`; rejected rows are saved with the reason.
4. **Load**: `to_csv(index=False)`. The file is replaced on every run, so a re-run adds no duplicates.

## 9. EDA
Each question has a statistic, a plot, and a finding written from the real numbers:
price distribution, size vs price, property type vs price, zip code vs price, bedrooms vs price, outliers.
The **Live query** tab answers a new question with a pandas filter + groupby and shows the code.

## 10. Future phases
Feature selection and model training (scikit-learn), evaluation, prediction page, deployment.

## 8. Own FastAPI server (all 56 CSV files)

`api_server.py` is our own API. It automatically loads every CSV file from `data/raw/`:
the original 6 CSV files plus the 50 added datasets (56 files total). It combines them,
then returns a random sample of 3,000 to 10,000 rows on each new pipeline run.
All source CSVs must have the same 15 columns. The API report records which files contributed
rows to the sample.

```
pip install -r requirements.txt
python generate_key.py                              # creates your own API key in .env
python -m uvicorn api_server:app --port 8000        # terminal 1 (or run_api.bat)
streamlit run app.py   (or python main.py)          # terminal 2 -> Run pipeline
```
Docs: http://127.0.0.1:8000/docs  -  the CSV used in a run is saved in `outputs/etl_report.json` (`extract.source_file`).


### Random data on every ETL run

The local API reads all CSV files from `data/raw/` when the API server starts. At the start of each new ETL extraction (first request with `offset=0`), it shuffles the combined data, keeps one row per unique house `id`, and selects a fresh random sample (3,000–10,000 rows, depending on available unique IDs). The selected sample remains fixed while pagination downloads its pages. A later ETL run selects a different sample. The transform step also removes repeated IDs as a safety check.

**Important:** the 50 added CSVs were created by sampling from the original dataset, so they increase the number of source files and repeated rows, not the number of genuinely unique houses. The available source data contains about 21,436 unique house IDs.

## Dashboard (new look)

`streamlit run app.py` ab 4 pages kholta hai: **Overview**, **Pipeline**, **Insights**, **Explorer**.

| File | Kaam |
|---|---|
| `app.py` | Pages, sidebar buttons (Run pipeline, Reload data, Download CSV / report) |
| `ui.py` | Colours, CSS, KPI cards, pipeline stepper |
| `charts.py` | Interactive Plotly charts (hover, zoom) |
| `.streamlit/config.toml` | Theme (colours, font) |
| `assets/logo.svg` | Sidebar logo |

Naya package: `pip install plotly` (ya `pip install -r requirements.txt`).

Colour theme: sidebar > Appearance > Colour theme (Teal, Ocean, Forest, Sunset, Rose, Violet).
Link se bhi: `http://localhost:8501/?theme=Ocean`


---

# Project 2: scikit-learn ML Pipeline (extends Project 1)

Project 2 uses the cleaned CSV of Project 1 as its input. It builds **one scikit-learn `Pipeline`** (preprocessing + model),
tunes it with a **cross-validated hyper-parameter search**, evaluates it **once on a held-out test set**, saves it with `joblib`,
and loads it again to predict a new house.

## What the model does
| Question | Answer |
|---|---|
| Target | `price` of a house (dollars) |
| Task | **Regression** (a number, not classes). "Class balance" = shape of the target: prices are right-skewed, so the split is stratified on 10 price bands |
| Baseline | `DummyRegressor(strategy="median")`: always predict the median price |
| Model | `HistGradientBoostingRegressor` inside the Pipeline (Ridge is also compared) |
| Search | `GridSearchCV`, 18 combinations x 5 folds = **90 fits** + 1 refit |
| Scoring | `neg_mean_absolute_error` (MAE decides); RMSE and R2 are measured too. Accuracy does not exist for a number |
| Test set | 20 %, `random_state=42`, locked away first, **used one time** at the end |

## Run
```bash
python -m uvicorn api_server:app --port 8000     # terminal 1  (or run_api.bat)
python main.py                                    # terminal 2: ETL + EDA + training   (everything)
python main.py train                              # only training (needs the CSV from the ETL)
python main.py predict                            # load the saved Pipeline, predict an example house
python main.py predict bedrooms=4 grade=9 zip_code=98103 square_footage=2400 square_footage_above=1800
python main.py viva                               # the sample viva questions answered with YOUR numbers
streamlit run app.py                              # dashboard: pages Model and Predict (sidebar: Train model)
```
IMPORTANT: the CSV from Project 1 must be created again once (`python main.py etl`), because Project 2 needs 6 more columns.
The API gives a new random sample on every ETL run, so the numbers change after each ETL run. Fix your numbers for the viva:
run the ETL once, train once, and do not run the ETL again before the viva.

## What changed in the Project 1 files (and why)
| File | Change | Why |
|---|---|---|
| `api_server.py` | also returns `floors, waterfront, view, condition, grade, squareFootageAbove` | the raw CSVs have them, Project 1 threw them away; `grade` and `zip_code` are the strongest price signals |
| `config.py` | 6 new API columns + `MODEL_PATH`, `ML_REPORT`, `TEST_SIZE`, `RANDOM_STATE`, `CV_FOLDS` | one place for all settings |
| `etl/transform.py` | new columns get the right types (whole numbers; `floors` stays decimal) | same cleaning rules as before |
| `models/schemas.py` | `ListingRecord` validates the 6 new columns; new `HouseFeatures` model for a new house | bad rows / bad inputs are rejected with a reason, never crash |
| `main.py` | commands `train`, `predict`, `viva`; default = ETL + EDA + train | end to end from one terminal |
| `app.py`, `charts.py` | pages **Model** and **Predict**, sidebar button **Train model** | dashboard for Project 2 |
| `requirements.txt` | `scikit-learn`, `joblib` | new libraries |

## New files
```
ml/pipeline.py   the Pipeline: ColumnTransformer (impute + scale numbers, impute + one-hot zip_code) + model, and PARAM_GRID
ml/train.py      split -> baseline -> GridSearchCV -> test set once -> permutation importance -> joblib.dump -> ml_report.json
ml/predict.py    joblib.load + predict one house (input checked by Pydantic HouseFeatures)
ml/viva.py       sample viva questions answered with the numbers of the last run
outputs/house_price_pipeline.joblib   the saved Pipeline          (created by training)
outputs/ml_report.json                numbers for dashboard + viva (created by training)
```

## Columns that are NOT inputs (on purpose)
`price_per_sqft` and `price_outlier` are calculated from the price (target leakage), `id`/`address` are identifiers,
`city/state/property_type/status` have one value only, `days_on_market` is random noise made by the API.
