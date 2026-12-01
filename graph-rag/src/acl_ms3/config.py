"""Project paths and settings. Secrets come from the environment or the git-ignored .env."""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "eval" / "results"

load_dotenv(ROOT / ".env")  # existing environment variables win
