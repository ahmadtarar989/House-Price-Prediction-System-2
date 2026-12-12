"""
config.py
Settings of the project. The API key and other settings are read from the
.env file with pydantic-settings, so they are NOT written inside the code.
"""
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

# ---- Output files ----
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "cleaned_listings.csv"
REJECTED_CSV = BASE_DIR / "data" / "processed" / "rejected_records.csv"
ETL_REPORT = BASE_DIR / "outputs" / "etl_report.json"

# ---- Phase 2 (machine learning) files and settings ----
MODEL_PATH = BASE_DIR / "outputs" / "house_price_pipeline.joblib"   # the saved scikit-learn Pipeline
ML_REPORT = BASE_DIR / "outputs" / "ml_report.json"                 # numbers shown in the dashboard / viva sheet
TEST_SIZE = 0.2        # 20 % of the rows are locked away as the held-out test set
RANDOM_STATE = 42      # one seed for the split, the CV folds and the model -> same result every run
CV_FOLDS = 5           # number of cross-validation folds inside GridSearchCV

# ---- Columns we keep from the API response (API name) ----
API_COLUMNS = [
    "id", "formattedAddress", "city", "state", "zipCode", "propertyType",
    "bedrooms", "bathrooms", "squareFootage", "lotSize", "yearBuilt",
    "price", "listedDate", "daysOnMarket", "status",
    # Phase 2 (model features)
    "floors", "waterfront", "view", "condition", "grade", "squareFootageAbove",
]

TARGET = "price"  # the column we want to understand (and predict in a later phase)


class ConfigError(Exception):
    """Raised when .env is missing or the API key is not filled in."""


class Settings(BaseSettings):
    """Every field can be set in .env (field name in capital letters)."""

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env",
                                      env_file_encoding="utf-8", extra="ignore")

    api_key: SecretStr                                  # required, comes from .env
    api_base_url: str = "http://127.0.0.1:8000"       # our own FastAPI (api_server.py)
    api_endpoint: str = "/listings/sale"
    api_key_header: str = "X-Api-Key"                   # header that carries the key
    search_city: str = "Austin"
    search_state: str = "TX"
    search_status: str = "Active"
    page_limit: int = Field(default=500, ge=1, le=500)  # rows per request
    max_records: int = Field(default=100_000, ge=1)     # safety cap only (API decides the real count)
    request_timeout: int = 30                           # seconds
    max_retries: int = 3                                # retries for 429 / 5xx
    retry_backoff_seconds: float = 2.0                  # wait = backoff * 2^attempt


def get_settings() -> Settings:
    """Read the settings and give a clear message if the key is missing."""
    try:
        settings = Settings()
    except ValidationError:
        raise ConfigError("API_KEY not found. Create a .env file (see .env.example) "
                          "and add: API_KEY=your_key") from None
    key = settings.api_key.get_secret_value().strip()
    if not key or key == "your_api_key_here":
        raise ConfigError("API_KEY in .env is still the placeholder. Paste your real key.")
    return settings
