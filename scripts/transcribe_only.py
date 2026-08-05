# transcribe_only.py
"""
فقط رونویسی صوت با Whisper
برای استفاده بعد از preprocessing
"""

from faster_whisper import WhisperModel
import torch
import os
from pathlib import Path
import json
from datetime import datetime


def transcribe_audio(
    audio_path: str,
    model_size: str = "large-v3",
    language: str = "fa",
    output_dir: str = "transcripts",
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    """
    رونویسی یک فایل صوتی
    
    Args:
        audio_path: مسیر فایل پردازش‌شده (خروجی VAD یا enhancement)
        model_size: اندازه مدل (tiny, base, small, medium, large-v3)
        language: زبان (fa برای فارسی)
        output_dir: پوشه ذخیره نتایج
        device: cuda یا cpu
    """
    print(f"\n{'='*60}")
    print("شروع رونویسی")
    print(f"{'='*60}\n")
    
    # بارگذاری مدل
    print(f"بارگذاری مدل {model_size} روی {device}...")
    model = WhisperModel(
        model_size,
        device=device,
        compute_type="float16" if device == "cuda" else "int8"
    )
    
    # رونویسی
    print(f"\nپردازش: {Path(audio_path).name}")
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=500,
            threshold=0.5
        ),
        word_timestamps=True  # برای timestamp دقیق‌تر
    )
    
    print(f"✓ زبان تشخیص داده‌شده: {info.language} ({info.language_probability:.2%})")
    print(f"✓ مدت کل: {info.duration:.1f}s\n")
    
    # جمع‌آوری نتایج
    results = []
    full_text = []
    
    print("متن رونویسی‌شده:")
    print("-" * 60)
    
    for segment in segments:
        text = segment.text.strip()
        full_text.append(text)
        
        results.append({
            'start': segment.start,
            'end': segment.end,
            'text': text
        })
        
        print(f"[{segment.start:.1f}s - {segment.end:.1f}s] {text}")
    
    print("-" * 60)
    
    # ذخیره نتایج
    os.makedirs(output_dir, exist_ok=True)
    audio_name = Path(audio_path).stem
    
    # JSON
    result_data = {
        'source_audio': audio_path,
        'model': model_size,
        'language': info.language,
        'language_probability': info.language_probability,
        'duration': info.duration,
        'timestamp': datetime.now().isoformat(),
        'segments': results,
        'full_text': ' '.join(full_text)
    }
    
    json_path = os.path.join(output_dir, f"{audio_name}_transcript.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    
    # TXT
    txt_path = os.path.join(output_dir, f"{audio_name}_transcript.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("رونویسی صوت\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"فایل: {Path(audio_path).name}\n")
        f.write(f"مدل: {model_size}\n")
        f.write(f"زبان: {info.language} ({info.language_probability:.2%})\n")
        f.write(f"مدت: {info.duration:.1f}s\n")
        f.write(f"تاریخ: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("=" * 70 + "\n")
        f.write("متن کامل:\n")
        f.write("=" * 70 + "\n\n")
        f.write(' '.join(full_text) + "\n\n")
        f.write("=" * 70 + "\n")
        f.write("جزئیات:\n")
        f.write("=" * 70 + "\n\n")
        
        for seg in results:
            f.write(f"[{seg['start']:.1f}s - {seg['end']:.1f}s]\n")
            f.write(f"{seg['text']}\n\n")
    
    print(f"\n{'='*60}")
    print("✓ رونویسی کامل شد")
    print(f"{'='*60}")
    print(f"\n📄 JSON: {json_path}")
    print(f"📄 TXT: {txt_path}\n")
    
    return result_data


if __name__ == "__main__":
    # مثال: رونویسی خروجی VAD
    result = transcribe_audio(
        audio_path="processed_audio/vad/output_audio.wav",
        model_size="large-v3",
        language="fa",
        output_dir="transcripts"
    )
    
    print(f"تعداد segments: {len(result['segments'])}")
    print(f"\nمتن کامل:\n{result['full_text']}")
