"""
main.py  -  run the whole project from the terminal.

    python main.py          -> ETL + EDA + model training   (everything, end to end)
    python main.py etl      -> Project 1: API -> clean -> validate -> CSV
    python main.py eda      -> Project 1: EDA summary (needs the CSV from the ETL)
    python main.py train    -> Project 2: split, cross-validated search, test evaluation, save the Pipeline
    python main.py predict  -> Project 2: load the saved Pipeline and predict one new house
                               (change values like:  python main.py predict bedrooms=4 grade=9 zip_code=98103)
    python main.py viva     -> Project 2: the sample viva questions answered with YOUR numbers

The dashboard:  streamlit run app.py
"""
import json
import sys
import time

from config import ETL_REPORT, get_settings
from etl.extract import extract
from etl.load import load
from etl.transform import transform
from etl.validate import validate
from eda.analysis import run_eda
from ml.pipeline import MLError
from ml.predict import EXAMPLE_HOUSE, load_model, predict_one
from ml.train import load_ml_report, train_model
from ml.viva import viva_sheet


def run_etl():
    """API -> Extract -> Transform -> Validate -> Load. Returns the report dict."""
    start = time.time()
    settings = get_settings()                      # reads .env (API key)
    raw_df, extract_report = extract(settings)
    clean_df, transform_report = transform(raw_df)
    valid_df, rejected_df, validate_report = validate(clean_df)
    load_report = load(valid_df, rejected_df)

    report = {"extract": extract_report, "transform": transform_report,
              "validate": validate_report, "load": load_report,
              "seconds": round(time.time() - start, 2)}
    ETL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(ETL_REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return report


def print_eda():
    for result in run_eda():
        print(f"\n{result['question']}\n  -> {result['finding']}")


def parse_house(pairs):
    """['bedrooms=4', 'grade=9'] -> example house with those values changed."""
    house = dict(EXAMPLE_HOUSE)
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in house or not value:
            raise MLError(f"Unknown input '{pair}'. Use key=value with one of: {', '.join(house)}")
        house[key] = value if key == "zip_code" else float(value)
    return house


def run_predict(pairs):
    model = load_model()                                   # joblib.load of the saved Pipeline
    house = parse_house(pairs)
    price = predict_one(house, model)
    print("House:", house)
    print(f"Predicted price: ${price:,.0f}")


def print_viva():
    report = load_ml_report()
    if report is None:
        raise MLError("No ml_report.json yet. Train first:  python main.py train")
    for question, answer in viva_sheet(report):
        print(f"\n{question}\n  -> {answer}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        if command == "etl":
            run_etl()
        elif command == "eda":
            print_eda()
        elif command == "train":
            train_model()
        elif command == "predict":
            run_predict(sys.argv[2:])
        elif command == "viva":
            print_viva()
        else:
            run_etl()
            print_eda()
            train_model()
    except (MLError, ValueError) as exc:           # a clear message instead of a long traceback
        sys.exit(f"Stopped: {exc}")
