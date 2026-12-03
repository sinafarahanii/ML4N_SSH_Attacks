from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "ssh_attacks.parquet"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
FIGURES_SEC1_DIR = ROOT_DIR / "figures" / "sec1"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_SEC1_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

INTENT_CLASSES = [
    "Persistence",
    "Discovery",
    "Defense Evasion",
    "Execution",
    "Impact",
    "Other",
    "Harmless",
]