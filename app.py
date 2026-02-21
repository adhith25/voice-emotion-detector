from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

from flask import Flask, jsonify, request
from flask_cors import CORS

from src.convert import convert_to_wav
from src.predict import predict_emotion
from src.utils import RAW_DATA_DIR, ensure_directories


def create_app() -> Flask:
    ensure_directories()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
    CORS(app, resources={r"/predict": {"origins": "*"}})

    @app.get("/health")
    def health() -> Any:
        return jsonify({"status": "ok"}), HTTPStatus.OK

    @app.post("/predict")
    def predict() -> Any:
        file_storage = request.files.get("file") or request.files.get("audio")
        if file_storage is None:
            return error_response(
                "No file part found in the request. Expected field name 'file' or 'audio'.",
                HTTPStatus.BAD_REQUEST,
            )

        if file_storage.filename == "":
            return error_response("No selected file", HTTPStatus.BAD_REQUEST)

        original_filename = Path(file_storage.filename)
        extension = original_filename.suffix.lower()

        if extension not in {".wav", ".mp3", ".mp4"}:
            return error_response(
                "Unsupported file format. Allowed types are: WAV, MP3, MP4",
                HTTPStatus.BAD_REQUEST,
            )

        try:
            ensure_directories()

            temp_id = uuid4().hex
            temp_input_path = RAW_DATA_DIR / f"{temp_id}{extension}"
            file_storage.save(temp_input_path.as_posix())

            wav_path = convert_to_wav(temp_input_path, RAW_DATA_DIR)

            result = predict_emotion(wav_path)

            response_body: Dict[str, Any] = {
                "predicted_emotion": result["emotion"],
                "confidence_score": round(float(result["confidence"]) * 100.0, 2),
                "all_probabilities": result["probabilities"],
            }

            return jsonify(response_body), HTTPStatus.OK
        except FileNotFoundError as exc:
            message = str(exc)
            if "Model file not found" in message:
                return error_response(
                    "Trained model not found. Train the model before prediction.",
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return error_response(message, HTTPStatus.BAD_REQUEST)
        except ValueError as exc:
            return error_response(str(exc), HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            message = str(exc)
            if "Failed to load audio file" in message or "Failed to extract features" in message:
                return error_response(message, HTTPStatus.BAD_REQUEST)
            return error_response(message, HTTPStatus.INTERNAL_SERVER_ERROR)
        except Exception:
            return error_response(
                "Unexpected error while processing the audio file",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        finally:
            try:
                if "temp_input_path" in locals() and temp_input_path.exists():
                    temp_input_path.unlink()
                if "wav_path" in locals() and wav_path.exists() and wav_path != temp_input_path:
                    if wav_path.is_file() and wav_path.parent == RAW_DATA_DIR:
                        wav_path.unlink()
            except Exception:
                pass

    return app


def error_response(message: str, status: HTTPStatus):
    payload = {"error": {"message": message, "status": status.value}}
    return jsonify(payload), status


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
