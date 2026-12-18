"""Project paths and Phase 1 settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_DIR = "phase_01_churn"

DATA_DIR = PROJECT_ROOT / "data" / PHASE_DIR
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PREDICTION_CSV = DATA_DIR / "prediction.csv"
MODEL_DIR = PROJECT_ROOT / "models" / PHASE_DIR
REPORT_DIR = PROJECT_ROOT / "reports" / PHASE_DIR
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
BEST_MODEL_FILENAME = "best_model.json"
TARGET_COLUMN = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
DATA_FILENAMES = (
    "Telco-Customer-Churn.csv",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "telco_customer_churn.csv",
)
