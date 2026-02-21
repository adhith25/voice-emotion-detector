from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from .features import extract_features
from .utils import load_model


def predict_emotion(
    audio_path: Union[str, Path],
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Union[str, float, Dict[str, float]]]:
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    features = extract_features(audio_path)
    features_2d = np.expand_dims(features, axis=0)

    model = load_model(model_path=model_path)

    try:
        probabilities = model.predict_proba(features_2d)[0]
        classes = model.classes_
    except AttributeError as exc:
        raise RuntimeError("Loaded model does not support probability predictions") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to run prediction: {exc}") from exc

    if len(classes) != len(probabilities):
        raise RuntimeError("Model output is inconsistent: classes and probabilities mismatch")

    top_index = int(np.argmax(probabilities))
    top_label = str(classes[top_index])
    top_confidence = float(probabilities[top_index])

    distribution = {
        str(label): float(prob)
        for label, prob in zip(classes, probabilities)
    }

    return {
        "emotion": top_label,
        "confidence": top_confidence,
        "probabilities": distribution,
    }

