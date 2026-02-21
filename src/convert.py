from pathlib import Path
from typing import Union

from pydub import AudioSegment


def convert_to_wav(input_path: Union[str, Path], output_dir: Union[str, Path]) -> Path:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".wav":
        return input_path

    if suffix not in {".mp3", ".mp4"}:
        raise ValueError(f"Unsupported input format for conversion: {suffix}")

    output_path = output_dir / f"{input_path.stem}.wav"

    try:
        if suffix == ".mp3":
            audio = AudioSegment.from_mp3(input_path)
        else:
            audio = AudioSegment.from_file(input_path, format="mp4")

        audio.export(output_path, format="wav")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "ffmpeg is required by pydub but was not found on the system PATH"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to convert {input_path} to WAV: {exc}") from exc

    if not output_path.exists():
        raise RuntimeError(f"Conversion did not create output file: {output_path}")

    return output_path

