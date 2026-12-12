"""
predict.py  -  use the SAVED Pipeline on new houses.

    python main.py predict                              -> example house
    python main.py predict bedrooms=4 grade=9 zip_code=98103 ...   -> change any value

The saved file contains the whole Pipeline (imputer, scaler, encoder, model), so a new house goes in
exactly as it is written in the cleaned CSV: no manual scaling or encoding is needed.
"""
import joblib
import pandas as pd
from pydantic import ValidationError

from config import MODEL_PATH
from ml.pipeline import FEATURES, MLError
from models.schemas import HouseFeatures

EXAMPLE_HOUSE = {"bedrooms": 3, "bathrooms": 2.0, "square_footage": 1800, "square_footage_above": 1500,
                 "lot_size": 5000, "floors": 1.5, "waterfront": 0, "view": 0, "condition": 3, "grade": 7,
                 "year_built": 1975, "zip_code": "98103"}


def load_model():
    """joblib.load: read the saved Pipeline back from disk."""
    if not MODEL_PATH.exists():
        raise MLError(f"No saved model at {MODEL_PATH}. Train it first:  python main.py train")
    return joblib.load(MODEL_PATH)


def check_house(house):
    """Validate one house with Pydantic. Returns the clean dict or raises MLError with every problem."""
    try:
        return HouseFeatures.model_validate(house).model_dump()
    except ValidationError as exc:
        problems = "; ".join(f"{e['loc'][0] if e['loc'] else 'house'}: {e['msg']}" for e in exc.errors())
        raise MLError(f"Invalid house: {problems}") from None


def predict_one(house, model=None):
    """Predicted price (dollars) of ONE house given as a dict."""
    model = model or load_model()
    clean = check_house(house)
    row = pd.DataFrame([clean])[FEATURES]
    return float(model.predict(row)[0])
