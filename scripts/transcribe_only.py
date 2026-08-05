# transcribe_only.py
"""
فقط رونویسی صوت با Whisper
برای استفاده بعد از preprocessing
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from faster_whisper import WhisperModel


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def map_time_to_original(processed_time: float, vad_segments: list[dict]) -> float | None:
    for segment in vad_segments:
        processed_start = segment["processed_start"]
        processed_end = segment["processed_end"]

        if processed_start <= processed_time <= processed_end:
            offset = processed_time - processed_start
            return round(segment["original_start"] + offset, 3)

    if vad_segments and processed_time > vad_segments[-1]["processed_end"]:
        overflow = processed_time - vad_segments[-1]["processed_end"]
        return round(vad_segments[-1]["original_end"] + overflow, 3)

    return None


def map_segment_to_original(
    processed_start: float,
    processed_end: float,
    vad_segments: list[dict],
) -> tuple[float | None, float | None]:
    original_start = map_time_to_original(processed_start, vad_segments)
    original_end = map_time_to_original(processed_end, vad_segments)

    return original_start, original_end


def select_device(user_device: str | None) -> str:
    if user_device:
        return user_device

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def select_compute_type(device: str) -> str:
    if device == "cuda":
        return "float16"

    return "int8"


def transcribe_audio(
    audio_path: str,
    vad_metadata_path: str,
    model_size: str = "large-v3",
    language: str = "fa",
    output_dir: str = "transcripts",
    device: str | None = None,
) -> dict:
    audio_path_obj = Path(audio_path)
    vad_metadata_path_obj = Path(vad_metadata_path)

    if not audio_path_obj.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path_obj}")

    if not vad_metadata_path_obj.exists():
        raise FileNotFoundError(f"VAD metadata file not found: {vad_metadata_path_obj}")

    selected_device = select_device(device)
    compute_type = select_compute_type(selected_device)

    print("=" * 60)
    print("شروع رونویسی")
    print("=" * 60)
    print(f"Audio: {audio_path_obj}")
    print(f"VAD metadata: {vad_metadata_path_obj}")
    print(f"Model: {model_size}")
    print(f"Device: {selected_device}")
    print(f"Compute type: {compute_type}")
    print("=" * 60)

    vad_metadata = load_json(vad_metadata_path_obj)
    vad_segments = vad_metadata["segments"]

    model = WhisperModel(
        model_size,
        device=selected_device,
        compute_type=compute_type,
    )

    segments_generator, info = model.transcribe(
        str(audio_path_obj),
        language=language,
        task="transcribe",
        beam_size=10,
        best_of=10,
        patience=1.2,
        temperature=[0.0, 0.2, 0.4],
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=False,
    )

    transcript_segments = []
    full_text_parts = []

    for index, segment in enumerate(segments_generator, start=1):
        text = segment.text.strip()

        if not text:
            continue

        original_start, original_end = map_segment_to_original(
            processed_start=segment.start,
            processed_end=segment.end,
            vad_segments=vad_segments,
        )

        words = []
        if segment.words:
            for word in segment.words:
                word_original_start, word_original_end = map_segment_to_original(
                    processed_start=word.start,
                    processed_end=word.end,
                    vad_segments=vad_segments,
                )

                words.append(
                    {
                        "word": word.word.strip(),
                        "processed_start": round(word.start, 3),
                        "processed_end": round(word.end, 3),
                        "original_start": word_original_start,
                        "original_end": word_original_end,
                        "probability": round(word.probability, 4)
                        if word.probability is not None
                        else None,
                    }
                )

        item = {
            "segment_id": index,
            "processed_start": round(segment.start, 3),
            "processed_end": round(segment.end, 3),
            "original_start": original_start,
            "original_end": original_end,
            "text": text,
            "avg_logprob": round(segment.avg_logprob, 4)
            if segment.avg_logprob is not None
            else None,
            "no_speech_prob": round(segment.no_speech_prob, 4)
            if segment.no_speech_prob is not None
            else None,
            "words": words,
        }

        transcript_segments.append(item)
        full_text_parts.append(text)

        print(
            f"[{item['original_start']}s - {item['original_end']}s] "
            f"{item['text']}"
        )

    output_path = Path(output_dir) / f"{audio_path_obj.stem}_transcript.json"
    txt_path = Path(output_dir) / f"{audio_path_obj.stem}_transcript.txt"

    result = {
        "source_audio": str(audio_path_obj),
        "vad_metadata": str(vad_metadata_path_obj),
        "model": model_size,
        "device": selected_device,
        "compute_type": compute_type,
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "processed_duration_sec": round(info.duration, 3),
        "created_at": datetime.now().isoformat(),
        "segments_count": len(transcript_segments),
        "segments": transcript_segments,
        "full_text": " ".join(full_text_parts),
    }

    save_json(result, output_path)

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(result["full_text"], encoding="utf-8")

    print("=" * 60)
    print("رونویسی کامل شد")
    print(f"JSON: {output_path}")
    print(f"TXT: {txt_path}")
    print("=" * 60)

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path", help="Path to ready_for_whisper.wav")
    parser.add_argument("vad_metadata_path", help="Path to VAD metadata JSON")
    parser.add_argument("--model-size", default="large-v3")
    parser.add_argument("--language", default="fa")
    parser.add_argument("--output-dir", default="transcripts")
    parser.add_argument("--device", default=None, choices=["cuda", "cpu"])

    args = parser.parse_args()

    transcribe_audio(
        audio_path=args.audio_path,
        vad_metadata_path=args.vad_metadata_path,
        model_size=args.model_size,
        language=args.language,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
