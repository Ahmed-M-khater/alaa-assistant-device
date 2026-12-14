#!/usr/bin/env python3
"""محرك TTS محلي مقيم: tiny-voca-neural المصري النسائي عبر ONNX.

- يحمّل النموذج مرة واحدة (كلاس EgyptianFemaleTTS) ويعيد استخدامه.
- الصوت arzcs_female فقط (الذي قبله أحمد)، والمخاطَب مذكر.
- دون PyTorch في وقت التشغيل ودون أي شبكة: ONNX Runtime + واجهة
  arz_frontend/espeak-ng المصرية + كتابة WAV بالمكتبة القياسية.
- تطبيع مستوى مدمج: رفع RMS إلى هدف ثابت مع سقف ذروة، لأن خرج النموذج
  الخام منخفض (~-28dB) كما قيس في المعاينة.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "tiny-voca-neural-egyptian"
SAMPLE_RATE = 24000
VOICE_ID_FEMALE = 1  # ترتيب config.json: male=0 ثم female=1
TARGET_RMS_DBFS = -18.0
PEAK_CEILING = 0.89
SENTENCE_SILENCE_S = 0.25

os.environ.setdefault("ARZ_ESPEAK_ROOT", str(MODEL_DIR / "espeak-arz" / "build"))
os.environ.setdefault("DIZIONE_DATA", str(MODEL_DIR / "phonemizer"))
sys.path.insert(0, str(MODEL_DIR / "code"))

# tiny_voca/__init__.py يستورد PyTorch فيمنع مسار ONNX النظيف؛ نحمل text.py
# (بايثون خالصة) مباشرة كما في generate_tiny_voca_preview.py.
_spec = importlib.util.spec_from_file_location(
    "tiny_voca_text", MODEL_DIR / "code" / "tiny_voca" / "text.py")
_text = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, _text)
if not hasattr(_text, "phonemize"):
    _spec.loader.exec_module(_text)
_phonemize = _text.phonemize


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?؟…])\s+", text.strip())
    return [p for p in parts if p]


def normalize_level(waveform: np.ndarray,
                    target_rms_dbfs: float = TARGET_RMS_DBFS,
                    peak_ceiling: float = PEAK_CEILING) -> tuple[np.ndarray, dict]:
    """ارفع المستوى إلى RMS مستهدف مع سقف ذروة؛ أعد الموجة ومعلومات القياس."""
    if waveform.size == 0:
        return waveform, {"rms_before_dbfs": None, "gain_db": 0.0,
                          "peak_after": 0.0}
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    rms_db = 20 * np.log10(rms) if rms > 0 else -120.0
    gain = 10 ** ((target_rms_dbfs - rms_db) / 20) if rms > 0 else 1.0
    out = waveform * gain
    peak = float(np.abs(out).max())
    if peak > peak_ceiling:
        out = out * (peak_ceiling / peak)
        peak = peak_ceiling
    return out.astype(np.float32), {
        "rms_before_dbfs": round(float(rms_db), 2),
        "gain_db": round(float(20 * np.log10(gain)), 2) if gain > 0 else 0.0,
        "peak_after": round(peak, 4),
    }


def write_wav(path: str | Path, waveform: np.ndarray,
              sample_rate: int = SAMPLE_RATE) -> Path:
    """اكتب WAV أحادي 16-bit بالمكتبة القياسية (بلا soundfile)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(waveform, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path


class EgyptianFemaleTTS:
    """محرك مقيم: أنشئ مرة واحدة ثم synthesize() لكل رد."""

    def __init__(self, model_dir: str | Path = MODEL_DIR, threads: int = 0):
        self.model_dir = Path(model_dir)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(
            str(self.model_dir / "tiny-voca-neural-egyptian-fp32.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"])
        self.load_seconds = time.perf_counter() - t0
        self.sample_rate = SAMPLE_RATE
        # إحماء الواجهة الأمامية (espeak/arz_frontend) مرة عند الإقلاع حتى
        # لا يدفع أول رد كلفة التهيئة الباردة (~2.9s قيست على VM).
        t0 = time.perf_counter()
        _phonemize("تمام يا أحمد.", addressee="m")
        self.warmup_seconds = time.perf_counter() - t0

    def synthesize(self, text: str) -> tuple[np.ndarray, dict]:
        """نص مصري ← موجة float32 مطبّعة المستوى + أزمنة المراحل."""
        sentences = _sentences(text)
        t0 = time.perf_counter()
        # المخاطَب أحمد (مذكر) دائمًا في هذا الجهاز.
        phonemized = [_phonemize(s, addressee="m") for s in sentences]
        phonemize_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        waves = []
        silence = np.zeros(int(SENTENCE_SILENCE_S * SAMPLE_RATE),
                           dtype=np.float32)
        for i, phones in enumerate(phonemized):
            audio, _durations = self.session.run(None, {
                "tokens": np.array([phones.ids], dtype=np.int64),
                "stress": np.array([phones.stress], dtype=np.int64),
                "voice": np.array([VOICE_ID_FEMALE], dtype=np.int64),
                "speed": np.array([1.0], dtype=np.float32),
            })
            if i:
                waves.append(silence)
            waves.append(audio[0].astype(np.float32))
        inference_s = time.perf_counter() - t0

        raw = np.concatenate(waves) if waves else np.zeros(0, dtype=np.float32)
        t0 = time.perf_counter()
        waveform, level = normalize_level(raw)
        normalize_s = time.perf_counter() - t0

        duration = len(waveform) / SAMPLE_RATE
        info = {
            "voice": "arzcs_female",
            "sentences": sentences,
            "audio_seconds": round(duration, 3),
            "phonemize_seconds": round(phonemize_s, 3),
            "inference_seconds": round(inference_s, 3),
            "normalize_seconds": round(normalize_s, 4),
            "tts_total_seconds": round(phonemize_s + inference_s + normalize_s, 3),
            "rtf": round((phonemize_s + inference_s) / duration, 4) if duration else None,
            **level,
        }
        return waveform, info

    def synthesize_to_file(self, text: str, path: str | Path) -> dict:
        waveform, info = self.synthesize(text)
        write_wav(path, waveform, self.sample_rate)
        return {**info, "file": str(path)}
