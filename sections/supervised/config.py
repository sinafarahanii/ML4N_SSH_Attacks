
from pathlib import Path

from src.config import (
    ROOT_DIR,
    INTENT_CLASSES,
    RANDOM_SEED,
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
)

# --------------------------------------------------
# Dataset paths
# --------------------------------------------------

TEMPLATE_GROUPS_PATH = (
    PROCESSED_DATA_DIR
    / "task5_templates"
    / "session_groups.csv"
)

# --------------------------------------------------
# Section 2 output directories
# --------------------------------------------------

SECTION2_DIR = ROOT_DIR / "sections" / "supervised"

OUTPUT_DATA_DIR = (
    PROCESSED_DATA_DIR / "sec2"
)

OUTPUT_SPLITS_DIR = OUTPUT_DATA_DIR / "splits"
OUTPUT_EXPERIMENTS_DIR = OUTPUT_DATA_DIR / "experiments"
OUTPUT_TUNING_DIR = OUTPUT_DATA_DIR / "tuning"
OUTPUT_FINAL_DIR = OUTPUT_DATA_DIR / "final"

OUTPUT_FIGURES_DIR = ROOT_DIR / "figures" / "sec2"
OUTPUT_MODELS_DIR = ROOT_DIR / "models" / "sec2"

# --------------------------------------------------
# Multi-label configuration
# --------------------------------------------------

INTENT_COLUMNS = [
    f"intent_{label.lower().replace(' ', '_')}"
    for label in INTENT_CLASSES
]

# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

SEED = RANDOM_SEED

# --------------------------------------------------
# Create output directories
# --------------------------------------------------

for directory in [
    OUTPUT_DATA_DIR,
    OUTPUT_SPLITS_DIR,
    OUTPUT_EXPERIMENTS_DIR,
    OUTPUT_TUNING_DIR,
    OUTPUT_FINAL_DIR,
    OUTPUT_FIGURES_DIR,
    OUTPUT_MODELS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
