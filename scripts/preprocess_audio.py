#scripts\preprocess_audio.py
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import soundfile as sf
import torch

from audio_quality import analyze_audio_quality, save_quality_report

SAMPLE_RATE = 16000


def run_command(command: list[str]) -> None:
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def ensure_dirs() -> None:
    # ساخت پوشه‌های مورد نیاز برای خروجی‌های هر مرحله
    Path("processed_audio/converted").mkdir(parents=True, exist_ok=True)
    Path("processed_audio/denoised").mkdir(parents=True, exist_ok=True)
    Path("processed_audio/enhanced").mkdir(parents=True, exist_ok=True)
    Path("processed_audio/vad").mkdir(parents=True, exist_ok=True)
    Path("metadata").mkdir(parents=True, exist_ok=True)


def convert_to_16k_mono(input_path: Path, output_path: Path) -> None:
    # تبدیل همه فایل‌ها به فرمت استاندارد مناسب برای پردازش گفتار
    # خروجی: WAV, 16kHz, Mono, 16-bit PCM
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-sample_fmt",
        "s16",
        str(output_path),
    ]

    run_command(command)


def apply_deepfilternet(input_path: Path, output_dir: Path) -> Path:
    # بررسی نصب بودن DeepFilterNet
    if shutil.which("deepFilter") is None:
        raise RuntimeError(
            "DeepFilterNet command not found. "
            "Make sure `deepFilter` is installed and available in PATH."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # قبل از اجرای deepFilter فایل‌های موجود را نگه می‌داریم
    # تا بعداً خروجی جدید را پیدا کنیم
    before_files = set(output_dir.glob("*.wav"))

    command = [
        "deepFilter",
        str(input_path),
        "-o",
        str(output_dir),
    ]

    run_command(command)

    # پیدا کردن فایل خروجی جدید
    after_files = set(output_dir.glob("*.wav"))
    new_files = list(after_files - before_files)

    if new_files:
        return max(new_files, key=lambda file: file.stat().st_mtime)

    # اگر به هر دلیل فایل جدید با روش بالا پیدا نشد،
    # دنبال فایلی می‌گردیم که اسم فایل ورودی داخلش باشد
    candidates = list(output_dir.glob(f"*{input_path.stem}*.wav"))
    if candidates:
        return max(candidates, key=lambda file: file.stat().st_mtime)

    raise RuntimeError("DeepFilterNet finished, but no output wav file was found.")


def enhance_audio(input_path: Path, output_path: Path) -> None:
    # کمپرسور سبک + نرمال‌سازی بلندی صدا برای واضح‌تر شدن گفتار
    audio_filter = (
        "acompressor=threshold=-22dB:ratio=2.5:attack=5:release=80,"
        "loudnorm=I=-18:TP=-1.5:LRA=9"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-af",
        audio_filter,
        str(output_path),
    ]

    run_command(command)


def apply_silero_vad(input_path: Path, output_path: Path, metadata_path: Path) -> None:
    # بارگذاری مدل Silero VAD
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
    )

    get_speech_timestamps, _, read_audio, _, collect_chunks = utils

    # خواندن فایل صوتی با sample rate استاندارد
    wav = read_audio(str(input_path), sampling_rate=SAMPLE_RATE)

    # پیدا کردن بازه‌های گفتاری
    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_pad_ms=200,
    )

    if not speech_timestamps:
        raise RuntimeError("No speech detected in the audio file.")

    # چسباندن بخش‌های گفتاری و حذف سکوت‌ها
    speech_audio = collect_chunks(speech_timestamps, wav)

    # ذخیره فایل آماده برای Whisper
    sf.write(str(output_path), speech_audio.numpy(), SAMPLE_RATE)

    # ساخت metadata برای نگاشت زمان فایل پردازش‌شده به فایل اصلی
    segments = []
    processed_cursor = 0.0

    for index, item in enumerate(speech_timestamps):
        original_start = item["start"] / SAMPLE_RATE
        original_end = item["end"] / SAMPLE_RATE
        duration = original_end - original_start

        segments.append(
            {
                "segment_id": index + 1,
                "original_start": round(original_start, 3),
                "original_end": round(original_end, 3),
                "processed_start": round(processed_cursor, 3),
                "processed_end": round(processed_cursor + duration, 3),
                "duration": round(duration, 3),
            }
        )

        processed_cursor += duration

    metadata = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "sample_rate": SAMPLE_RATE,
        "speech_segments_count": len(segments),
        "segments": segments,
    }

    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def preprocess_audio(input_file: str) -> dict:
    ensure_dirs()

    input_path = Path(input_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {input_path}")

    base_name = input_path.stem

    converted_path = Path(f"processed_audio/converted/{base_name}_16k_mono.wav")
    enhanced_path = Path(f"processed_audio/enhanced/{base_name}_enhanced.wav")
    vad_path = Path(f"processed_audio/vad/{base_name}_ready_for_whisper.wav")
    vad_metadata_path = Path(f"metadata/{base_name}_vad.json")
    quality_metadata_path = Path(f"metadata/{base_name}_quality.json")

    # مرحله 1: استانداردسازی فایل صوتی
    convert_to_16k_mono(input_path, converted_path)

    # مرحله 2: تحلیل کیفیت صدا
    quality_report = analyze_audio_quality(converted_path)

    # ذخیره گزارش کیفیت
    save_quality_report(quality_report, quality_metadata_path)

    denoised_path = None
    audio_for_enhancement = converted_path
    denoise_applied = False

    # مرحله 3: تصمیم‌گیری خودکار برای حذف نویز
    # اینجا دیگر کاربر دخالت نمی‌کند؛ خود سیستم بر اساس quality_report تصمیم می‌گیرد
    if quality_report["needs_denoise"]:
        denoised_path = apply_deepfilternet(
            converted_path,
            Path("processed_audio/denoised"),
        )

        audio_for_enhancement = denoised_path
        denoise_applied = True

    # مرحله 4: بهبود صدا
    enhance_audio(audio_for_enhancement, enhanced_path)

    # مرحله 5: حذف سکوت و ساخت فایل آماده Whisper
    apply_silero_vad(enhanced_path, vad_path, vad_metadata_path)

    result = {
        "original_audio": str(input_path),
        "converted_audio": str(converted_path),

        "quality_metadata": str(quality_metadata_path),
        "quality_score": quality_report.get("quality_score"),
        "estimated_snr_db": quality_report.get("estimated_snr_db"),
        "noise_floor_db": quality_report.get("noise_floor_db"),
        "speech_level_db": quality_report.get("speech_level_db"),

        "denoise_decision": quality_report.get("recommendation"),
        "denoise_reasons": quality_report.get("reasons", []),
        "denoise_applied": denoise_applied,
        "denoised_audio": str(denoised_path) if denoised_path else None,

        "enhanced_audio": str(enhanced_path),
        "ready_for_whisper_audio": str(vad_path),
        "vad_metadata": str(vad_metadata_path),
    }

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", help="Path to input audio file")

    args = parser.parse_args()

    result = preprocess_audio(
        input_file=args.input_file,
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
