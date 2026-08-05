#scripts\audio_quality.py
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def safe_db(value: float, eps: float = 1e-12) -> float:
    return float(20 * np.log10(max(value, eps)))


def frame_audio(audio: np.ndarray, frame_size: int, hop_size: int) -> np.ndarray:
    if len(audio) < frame_size:
        return audio.reshape(1, -1)

    frames = []
    for start in range(0, len(audio) - frame_size + 1, hop_size):
        frames.append(audio[start:start + frame_size])

    return np.array(frames)


def analyze_audio_quality(audio_path: Path) -> dict:
    audio, sr = sf.read(str(audio_path))

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    if len(audio) == 0:
        raise RuntimeError("Audio file is empty.")

    duration_sec = len(audio) / sr

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio**2)))

    peak_db = safe_db(peak)
    rms_db = safe_db(rms)

    clipping_ratio = float(np.mean(np.abs(audio) >= 0.99))

    frame_size = max(1, int(sr * 0.03))
    hop_size = max(1, int(sr * 0.01))

    frames = frame_audio(audio, frame_size, hop_size)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)

    noise_floor = float(np.percentile(frame_rms, 20))
    speech_level = float(np.percentile(frame_rms, 90))

    noise_floor_db = safe_db(noise_floor)
    speech_level_db = safe_db(speech_level)

    estimated_snr_db = speech_level_db - noise_floor_db

    silence_threshold = max(noise_floor * 1.5, 0.005)
    silence_ratio = float(np.mean(frame_rms < silence_threshold))

    too_quiet = rms_db < -35
    has_clipping = clipping_ratio > 0.001
    low_snr = estimated_snr_db < 12
    very_low_snr = estimated_snr_db < 7
    too_much_silence = silence_ratio > 0.75

    needs_denoise = low_snr or very_low_snr

    reasons = []

    if low_snr:
        reasons.append("low_estimated_snr")

    if very_low_snr:
        reasons.append("very_low_estimated_snr")

    if too_quiet:
        reasons.append("audio_too_quiet")

    if has_clipping:
        reasons.append("clipping_detected")

    if too_much_silence:
        reasons.append("high_silence_ratio")

    quality_score = 100

    if low_snr:
        quality_score -= 25

    if very_low_snr:
        quality_score -= 20

    if too_quiet:
        quality_score -= 15

    if has_clipping:
        quality_score -= 20

    if too_much_silence:
        quality_score -= 10

    quality_score = max(0, min(100, quality_score))

    if very_low_snr:
        recommendation = "denoise_strongly_recommended"
    elif needs_denoise:
        recommendation = "denoise_recommended"
    else:
        recommendation = "skip_denoise"

    return {
        "audio_path": str(audio_path),
        "sample_rate": sr,
        "duration_sec": round(duration_sec, 3),
        "rms_db": round(rms_db, 3),
        "peak_db": round(peak_db, 3),
        "noise_floor_db": round(noise_floor_db, 3),
        "speech_level_db": round(speech_level_db, 3),
        "estimated_snr_db": round(estimated_snr_db, 3),
        "clipping_ratio": round(clipping_ratio, 6),
        "silence_ratio": round(silence_ratio, 6),
        "too_quiet": bool(too_quiet),
        "has_clipping": bool(has_clipping),
        "low_snr": bool(low_snr),
        "very_low_snr": bool(very_low_snr),
        "too_much_silence": bool(too_much_silence),
        "needs_denoise": bool(needs_denoise),
        "quality_score": quality_score,
        "recommendation": recommendation,
        "reasons": reasons,
    }


def save_quality_report(report: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
