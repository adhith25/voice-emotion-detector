from pathlib import Path
from typing import Iterable, List, Tuple

import librosa
import numpy as np


def extract_features(
    file_path: Path,
    sample_rate: int = 22050,
    n_mfcc: int = 40,
) -> np.ndarray:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {file_path}")

    try:
        signal, sr = librosa.load(file_path.as_posix(), sr=sample_rate, mono=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load audio file {file_path}: {exc}") from exc

    if signal.size == 0:
        raise ValueError(f"Audio file is empty: {file_path}")

    try:
        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)
        zcr = librosa.feature.zero_crossing_rate(y=signal)
        stft = np.abs(librosa.stft(signal))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)

        mfcc_mean = mfcc.mean(axis=1)
        zcr_mean = zcr.mean(axis=1)
        chroma_mean = chroma.mean(axis=1)

        features = np.hstack([mfcc_mean, zcr_mean, chroma_mean]).astype(np.float32)
    except Exception as exc:
        raise RuntimeError(f"Failed to extract features from {file_path}: {exc}") from exc

    if not np.all(np.isfinite(features)):
        raise ValueError(f"Non-finite values found in features for {file_path}")

    return features


def extract_features_batch(
    file_paths: Iterable[Path],
    sample_rate: int = 22050,
    n_mfcc: int = 40,
) -> Tuple[np.ndarray, List[Path]]:
    vectors: List[np.ndarray] = []
    successful_paths: List[Path] = []

    for path in file_paths:
        try:
            vector = extract_features(path, sample_rate=sample_rate, n_mfcc=n_mfcc)
        except Exception:
            continue

        vectors.append(vector)
        successful_paths.append(Path(path))

    if not vectors:
        raise ValueError("No features could be extracted from any provided files")

    return np.vstack(vectors), successful_paths

