from argparse import ArgumentParser
from pathlib import Path
from typing import List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from .convert import convert_to_wav
from .features import extract_features
from .utils import (
    ALLOWED_EXTENSIONS,
    RAW_DATA_DIR,
    MODELS_DIR,
    ensure_directories,
    get_model_path,
)


def collect_audio_files(root: Path) -> List[Path]:
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {root}")

    files: List[Path] = []
    for label_dir in root.iterdir():
        if not label_dir.is_dir():
            continue
        for path in label_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in ALLOWED_EXTENSIONS:
                files.append(path)

    if not files:
        raise ValueError(f"No audio files found in {root}")

    return files


def build_dataset_from_raw(raw_dir: Path) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    ensure_directories()

    raw_dir = Path(raw_dir)
    audio_files = collect_audio_files(raw_dir)

    feature_vectors: List[np.ndarray] = []
    labels: List[str] = []

    for path in audio_files:
        label = path.parent.name

        try:
            wav_path = path
            if wav_path.suffix.lower() != ".wav":
                wav_path = convert_to_wav(path, raw_dir)

            features = extract_features(wav_path)
        except Exception:
            continue

        feature_vectors.append(features)
        labels.append(label)

    if not feature_vectors:
        raise ValueError("No features could be extracted from raw audio files")

    X = np.vstack(feature_vectors)
    y = np.array(labels, dtype=str)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    return X, y_encoded, encoder


def analyze_class_distribution(y: np.ndarray, encoder: LabelEncoder) -> None:
    labels = encoder.inverse_transform(y)
    series = pd.Series(labels, name="emotion")
    counts = series.value_counts().sort_index()

    print("\n========== DATASET BALANCE ==========")
    print(counts)

    plt.figure(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, palette="Blues_d")
    plt.title("Class distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Number of samples")
    plt.tight_layout()
    plt.show()


def cross_validate_model(
    X: np.ndarray,
    y: np.ndarray,
    n_estimators: int,
    max_depth: int | None,
    random_state: int,
) -> None:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=random_state,
    )

    print("\n========== CROSS-VALIDATION (5-fold) ==========")
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"Fold accuracies: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f} (± {scores.std():.4f})")


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    n_estimators: int = 200,
    max_depth: int | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[RandomForestClassifier, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=random_state,
    )

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate_model(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoder: LabelEncoder,
) -> None:
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=encoder.classes_)
    matrix = confusion_matrix(y_test, y_pred)

    print("\n========== TRAINING METRICS (HELD-OUT SET) ==========")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(report)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.show()


def debug_random_predictions(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoder: LabelEncoder,
    n_samples: int = 5,
    random_state: int = 42,
) -> None:
    if X_test.size == 0:
        return

    rng = np.random.default_rng(random_state)
    n_samples = min(n_samples, X_test.shape[0])
    indices = rng.choice(X_test.shape[0], size=n_samples, replace=False)

    class_names = encoder.classes_
    print("\n========== DEBUGGING PREDICTIONS ON HELD-OUT SAMPLES ==========")
    print("Model classes:", list(class_names))

    for i, idx in enumerate(indices, start=1):
        sample = X_test[idx : idx + 1]
        true_idx = y_test[idx]
        true_label = class_names[true_idx]

        proba = model.predict_proba(sample)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = class_names[pred_idx]
        correct = pred_label == true_label

        print(f"\nSample {i}:")
        print(f"  Actual label   : {true_label}")
        print(f"  Predicted label: {pred_label} ({'CORRECT' if correct else 'WRONG'})")
        print("  Probabilities:")
        for label, p in zip(class_names, proba):
            highlight = "  <-- highest" if label == pred_label else ""
            print(f"    {label:>10}: {p:.4f}{highlight}")


def save_artifacts(
    model: RandomForestClassifier,
    encoder: LabelEncoder,
    model_path: Path | None = None,
    encoder_path: Path | None = None,
) -> None:
    ensure_directories()

    model_output = Path(model_path) if model_path is not None else get_model_path()
    encoder_output = (
        Path(encoder_path)
        if encoder_path is not None
        else MODELS_DIR / "label_encoder.pkl"
    )

    model_output.parent.mkdir(parents=True, exist_ok=True)
    encoder_output.parent.mkdir(parents=True, exist_ok=True)

    try:
        joblib.dump(model, model_output)
    except Exception as exc:
        raise RuntimeError(f"Failed to save model to {model_output}: {exc}") from exc

    try:
        joblib.dump(encoder, encoder_output)
    except Exception as exc:
        raise RuntimeError(f"Failed to save label encoder to {encoder_output}: {exc}") from exc


def parse_args() -> ArgumentParser:
    parser = ArgumentParser(description="Train speech emotion recognition model")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Root directory containing raw audio data organised as raw/<label>/<file>",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=get_model_path(),
        help="Path where the trained model will be saved",
    )
    parser.add_argument(
        "--encoder-out",
        type=Path,
        default=MODELS_DIR / "label_encoder.pkl",
        help="Path where the label encoder will be saved",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees in the RandomForestClassifier",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Maximum depth of trees in the RandomForestClassifier",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to use for the test split",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducibility",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()

    X, y, encoder = build_dataset_from_raw(args.raw_dir)

    analyze_class_distribution(y, encoder)

    cross_validate_model(
        X=X,
        y=y,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )

    model, X_train, X_test, y_train, y_test = train_model(
        X=X,
        y=y,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        encoder=encoder,
    )

    debug_random_predictions(
        model=model,
        X_test=X_test,
        y_test=y_test,
        encoder=encoder,
        n_samples=5,
        random_state=args.random_state,
    )

    save_artifacts(
        model=model,
        encoder=encoder,
        model_path=args.model_out,
        encoder_path=args.encoder_out,
    )


if __name__ == "__main__":
    main()
