"""Project paths and settings shared by all modules."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # downloaded PDFs
PROCESSED_DIR = DATA_DIR / "processed"  # extracted text and chunks

load_dotenv(PROJECT_ROOT / ".env")
