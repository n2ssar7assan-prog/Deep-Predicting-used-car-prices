"""Single source of truth for every path in the project.

Everything is resolved from this file's location, so the project runs from any
directory and on any machine once the dataset folder is in place.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR        = PROJECT_ROOT / "src"
MODELS_DIR     = PROJECT_ROOT / "models"
DATASETS_DIR   = PROJECT_ROOT / "datasets"
FRONTEND_DIR   = PROJECT_ROOT / "frontend"
RESULTS_DIR    = PROJECT_ROOT / "results"
LEGACY_DIR     = PROJECT_ROOT / "legacy"

BRAND_DATASET_DIR = DATASETS_DIR / "brand_exterior_v2"
PRICE_LABELS_DIR  = DATASETS_DIR / "price_labels"


def resolve_image(row, dataset_dir):
    """Resolve one dataset row to an image file on disk.

    Prefers the portable ``relative_path`` column, which is stored relative to
    the dataset folder, and only falls back to ``image_path`` (which historically
    held an absolute Windows path) when that fails.
    """
    rel = row.get("relative_path") if hasattr(row, "get") else None
    if rel:
        candidate = Path(str(rel).replace("\\", "/"))
        if not candidate.is_absolute():
            candidate = Path(dataset_dir) / candidate
        if candidate.is_file():
            return candidate
    return Path(str(row.get("image_path", "")))
