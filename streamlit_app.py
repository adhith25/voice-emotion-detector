"""
streamlit_app.py - Professional Streamlit UI for AI Voice Emotion Detector
"""

from pathlib import Path
import tempfile
from typing import Dict, Tuple

import altair as alt
import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
from pydub import AudioSegment
from sklearn.base import ClassifierMixin


st.set_page_config(
    page_title="AI Voice Emotion Detector",
    page_icon="🎙️",
    layout="wide",
)


emotion_info: Dict[str, Dict[str, str]] = {
    "Happy": {
        "emoji": "😊",
        "description": "The speaker sounds joyful and energetic.",
        "color": "#F4B000",
    },
    "Sad": {
        "emoji": "😢",
        "description": "The tone suggests sadness or a low emotional state.",
        "color": "#4A90E2",
    },
    "Angry": {
        "emoji": "😠",
        "description": "The voice shows high intensity and possible frustration or aggression.",
        "color": "#D64545",
    },
    "Fear": {
        "emoji": "😨",
        "description": "The speaker sounds anxious or fearful.",
        "color": "#8E44AD",
    },
    "Neutral": {
        "emoji": "😐",
        "description": "The voice tone appears calm and emotionally balanced.",
        "color": "#7F8C8D",
    },
}


@st.cache_resource
def load_model(model_path: str | Path = "models/emotion_model.pkl") -> ClassifierMixin:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("Trained model file not found at 'models/emotion_model.pkl'.")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Loaded model does not support probability predictions.")
    return model


def save_uploaded_file_temp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


def convert_to_wav_if_needed(src_path: Path) -> Path:
    suffix = src_path.suffix.lower()
    if suffix == ".wav":
        return src_path

    if suffix not in {".mp3", ".mp4"}:
        raise ValueError("Unsupported audio format. Please upload MP3, MP4, or WAV.")

    tmp_dir = Path(tempfile.mkdtemp())
    out_path = tmp_dir / f"{src_path.stem}.wav"

    try:
        if suffix == ".mp3":
            audio = AudioSegment.from_mp3(src_path)
        else:
            audio = AudioSegment.from_file(src_path, format="mp4")
        audio.export(out_path, format="wav")
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg is required for audio conversion but was not found. "
            "Install ffmpeg and ensure it is on the system PATH."
        ) from exc

    if not out_path.exists():
        raise RuntimeError("Conversion to WAV failed.")
    return out_path


def extract_features(
    audio_path: Path,
    sample_rate: int = 22050,
    n_mfcc: int = 40,
) -> np.ndarray:
    try:
        y, sr = librosa.load(audio_path.as_posix(), sr=sample_rate, mono=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load audio file: {exc}") from exc

    if y.size == 0:
        raise ValueError("Audio file is empty or too short for analysis.")

    try:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        zcr = librosa.feature.zero_crossing_rate(y)
        stft = np.abs(librosa.stft(y))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    except Exception as exc:
        raise RuntimeError(f"Failed to extract audio features: {exc}") from exc

    mfcc_mean = mfcc.mean(axis=1)
    zcr_mean = zcr.mean(axis=1)
    chroma_mean = chroma.mean(axis=1)

    features = np.hstack([mfcc_mean, zcr_mean, chroma_mean]).astype(np.float32)

    if not np.all(np.isfinite(features)):
        raise ValueError("Non-finite values found in extracted features.")
    return features


def make_prediction(
    wav_path: Path,
    model: ClassifierMixin,
) -> Tuple[str, float, Dict[str, float]]:
    features = extract_features(wav_path)
    features_2d = np.expand_dims(features, axis=0)

    proba = model.predict_proba(features_2d)[0]
    labels = model.classes_

    idx = int(np.argmax(proba))
    predicted = str(labels[idx])
    confidence = float(proba[idx]) * 100.0
    probabilities = {str(lbl): float(p) for lbl, p in zip(labels, proba)}
    return predicted, confidence, probabilities


def render_header() -> None:
    st.title("AI Voice Emotion Detector")
    st.caption(
        "A professional speech emotion recognition interface that analyzes voice patterns "
        "to infer the speaker's emotional state."
    )
    st.markdown("---")


def get_emotion_theme(emotion: str) -> Dict[str, str]:
    return emotion_info.get(emotion, emotion_info["Neutral"])


def render_probability_chart(probabilities: Dict[str, float], accent_color: str) -> None:
    if not probabilities:
        st.info("Probability distribution is not available.")
        return

    df = pd.DataFrame(
        {"emotion": list(probabilities.keys()), "probability": list(probabilities.values())}
    )
    max_idx = int(df["probability"].idxmax())
    df["is_max"] = df.index == max_idx

    base_color = "#95A5A6"
    highlight_color = accent_color or "#2C3E50"

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("emotion:N", title="Emotion"),
            y=alt.Y("probability:Q", title="Probability"),
            color=alt.condition(
                alt.datum.is_max,
                alt.value(highlight_color),
                alt.value(base_color),
            ),
            tooltip=[
                alt.Tooltip("emotion:N", title="Emotion"),
                alt.Tooltip("probability:Q", title="Probability", format=".3f"),
            ],
        )
        .properties(height=280)
    )

    st.altair_chart(chart, use_container_width=True)


def render_footer() -> None:
    st.markdown("---")
    st.markdown("Built by **raptor** | Speech Emotion Recognition System")


def main() -> None:
    render_header()

    col_left, col_right = st.columns([1, 1.3])

    with col_left:
        st.subheader("1. Upload audio")

        uploaded_file = st.file_uploader(
            "Upload a voice sample (MP3, MP4, WAV)",
            type=["mp3", "mp4", "wav"],
            help="Supported formats: .mp3, .mp4, .wav only.",
        )

        if uploaded_file is not None:
            st.write(f"Selected file: `{uploaded_file.name}`")
            ext = Path(uploaded_file.name).suffix.lower()
            allowed = {".mp3", ".mp4", ".wav"}
            if ext not in allowed:
                st.warning("Unsupported file type. Please upload MP3, MP4, or WAV.")
        else:
            st.info("Upload an audio file to begin analysis.")

        st.markdown("---")

        analyze_clicked = st.button("Analyze Emotion", use_container_width=True)

    with col_right:
        st.subheader("2. Results")

        if not analyze_clicked:
            st.info(
                "Once you upload an audio file and click **Analyze Emotion**, "
                "the detected emotion, confidence score, and probability distribution "
                "will appear here."
            )
            render_footer()
            return

        if uploaded_file is None:
            st.error("Please upload an audio file before running the analysis.")
            render_footer()
            return

        tmp_path: Path | None = None
        wav_path: Path | None = None

        try:
            tmp_path = save_uploaded_file_temp(uploaded_file)

            with st.spinner("Analyzing emotional patterns..."):
                wav_path = convert_to_wav_if_needed(tmp_path)
                model = load_model("models/emotion_model.pkl")
                predicted_emotion, confidence, probabilities = make_prediction(wav_path, model)

            theme = get_emotion_theme(predicted_emotion)
            emoji = theme["emoji"]
            description = theme["description"]
            color = theme["color"]

            st.markdown(
                f"""
                <h3 style="margin-bottom:0.4rem;">
                    <span>{emoji}</span>
                    <span style="margin-left:0.35rem;">Detected Emotion:</span>
                    <span style="margin-left:0.35rem; color:{color}; font-weight:700;">
                        {predicted_emotion}
                    </span>
                </h3>
                """,
                unsafe_allow_html=True,
            )

            st.write(f"**Confidence:** {confidence:.2f}%")
            st.write(description)

            st.markdown("---")
            st.subheader("3. Probability distribution")
            render_probability_chart(probabilities, color)

        except FileNotFoundException as exc:  # type: ignore[name-defined]
            st.warning(str(exc))
        except FileNotFoundError as exc:
            st.warning(str(exc))
        except ValueError as exc:
            st.error(str(exc))
        except RuntimeError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"An unexpected error occurred during analysis: {exc}")
        finally:
            try:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            try:
                if wav_path is not None and wav_path.exists() and wav_path != tmp_path:
                    wav_path.unlink()
            except Exception:
                pass

        render_footer()


if __name__ == "__main__":
    main()

