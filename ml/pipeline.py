"""
pipeline.py  -  the scikit-learn Pipeline (preprocessing + model) and the search space.

Pipeline( preprocess , model )
    preprocess = ColumnTransformer
        num : SimpleImputer(median) -> StandardScaler        for the number columns
        cat : SimpleImputer(most_frequent) -> OneHotEncoder  for zip_code (a label, not a number)
    model      = HistGradientBoostingRegressor               (fast, strong on tables)

Everything that LEARNS something from data (median, mean/std, zip categories, the model itself) sits INSIDE
the Pipeline. So inside cross-validation each fold fits them on its own training part only -> no data leakage.
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_STATE


class MLError(Exception):
    """Raised when the model cannot be trained / loaded (missing CSV, missing columns, no saved model...)."""


TARGET = "price"

NUMERIC_FEATURES = ["bedrooms", "bathrooms", "square_footage", "square_footage_above", "lot_size", "floors",
                    "waterfront", "view", "condition", "grade", "year_built"]
CATEGORICAL_FEATURES = ["zip_code"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns of the cleaned CSV that are NOT used as inputs, and why (asked in the viva):
EXCLUDED_COLUMNS = {
    "price_per_sqft": "calculated FROM the price -> target leakage (the model would just undo the division)",
    "price_outlier": "calculated FROM the price -> target leakage",
    "id / address": "identifiers: unique for every row, they carry no pattern to learn",
    "city / state / property_type / status": "one single value in this data, so they cannot explain any price difference",
    "days_on_market": "the API generates it randomly from the id, so it is pure noise here",
    "listed_date / property_age": "tested: no gain (property_age is only listed year - year_built), so left out",
}

# GridSearchCV sets these on the Pipeline: "<step name>__<parameter name>".
# "model__learning_rate" means: parameter `learning_rate` of the step called "model".
PARAM_GRID = {
    "model__learning_rate": [0.1, 0.2],           # step size of every new tree
    "model__max_leaf_nodes": [4, 8, 16],          # size of one tree (4 leaves = a tiny tree)
    "model__min_samples_leaf": [5, 10, 20],       # a leaf must keep at least this many houses (stops over-fitting)
}


def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES)])


def default_model():
    # early_stopping=False so that max_iter (500) really is the number of trees that are trained (same on every PC)
    return HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False, max_iter=500)   # 500 trees


def build_pipeline(model=None):
    """preprocess + model in ONE object. `model` can be swapped (baseline, Ridge ...)."""
    return Pipeline([("preprocess", build_preprocessor()),
                     ("model", model if model is not None else default_model())])
