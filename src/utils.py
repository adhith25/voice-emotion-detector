from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import joblib


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_MODEL_FILENAME = "emotion_model.pkl"

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".mp4"}


def allowed_file(filename: str) -> bool:
    extension = Path(filename).suffix.lower()
    return extension in ALLOWED_EXTENSIONS


def get_model_path() -> Path:
    return MODELS_DIR / DEFAULT_MODEL_FILENAME


def ensure_directories() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def load_model(model_path: Optional[Union[str, Path]] = None):
    path = Path(model_path) if model_path is not None else get_model_path()

    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}")

    try:
        model = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from {path}: {exc}") from exc

    return model

