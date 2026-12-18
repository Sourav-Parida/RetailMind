"""Project paths and Phase 2 image settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_DIR = "phase_02_vision"
DATA_DIR = PROJECT_ROOT / "data" / PHASE_DIR
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CATALOG_MANIFEST = PROCESSED_DIR / "catalog_split.csv"
GENERATED_DIR = DATA_DIR / "generated" / "free_items_vae"
MODEL_DIR = PROJECT_ROOT / "models" / PHASE_DIR
REPORT_DIR = PROJECT_ROOT / "reports" / PHASE_DIR
SEED = 42
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
FASHION_IMAGE_SIZE = (28, 28)
FASHION_BATCH_SIZE = 128
VAE_IMAGE_SIZE = (64, 64)

CATALOG_CLASS_NAMES = (
    "Accessories", "Apparel", "Footwear", "Free Items", "Personal Care", "Sporting Goods",
)

FASHION_CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
    "Shirt", "Sneaker", "Bag", "Ankle boot",
)
