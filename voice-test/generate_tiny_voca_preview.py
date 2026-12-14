#!/usr/bin/env python3
"""معاينة tiny-voca-neural المصري عبر ONNX (دون PyTorch).

الواجهة الأمامية (arz_frontend + fork espeak-ng بصوت arz + dizione) بايثون
خالصة، والنموذج الصوتي يشغَّل من ملف ONNX المرفق في مستودع النموذج.
هذا هو المسار المرشح فعليًا لـRaspberry Pi 5: بلا PyTorch في وقت التشغيل.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "tiny-voca-neural-egyptian"
os.environ.setdefault("ARZ_ESPEAK_ROOT", str(MODEL_DIR / "espeak-arz" / "build"))
os.environ.setdefault("DIZIONE_DATA", str(MODEL_DIR / "phonemizer"))
sys.path.insert(0, str(MODEL_DIR / "code"))

import importlib.util

import numpy as np
import onnxruntime as ort
import soundfile as sf

# ملحوظة تغليف: tiny_voca/__init__.py يستورد النموذج وPyTorch، فيمنع استخدام
# الواجهة الأمامية وحدها مع ONNX. نحمل text.py مباشرة (بايثون خالصة) لتفادي
# ذلك دون تعديل كود النموذج؛ هذا إصلاح صغير يحتاجه المسار المحلي رسميًا.
_spec = importlib.util.spec_from_file_location(
    "tiny_voca_text", MODEL_DIR / "code" / "tiny_voca" / "text.py")
_text = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _text
_spec.loader.exec_module(_text)
passage_addressee = _text.passage_addressee
phonemize = _text.phonemize
sentence_addressee = _text.sentence_addressee

TEXT = ("تمام يا أحمد، شغّلت نور الصالة. حاضر، هطفي التكييف بعد نص ساعة. "
        "تمام، هفكّرك بكرة الساعة سبعة الصبح باجتماع الشغل. عاصمة اليابان هي طوكيو.")
VOICES = {"arzcs_female": 1, "arzcs_male": 0}  # ترتيب config.json: male ثم female
SAMPLE_RATE = 24000


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?؟…])\s+", text.strip())
    return [p for p in parts if p]


def main() -> None:
    t0 = time.perf_counter()
    opts = ort.SessionOptions()
    session = ort.InferenceSession(
        str(MODEL_DIR / "tiny-voca-neural-egyptian-fp32.onnx"),
        sess_options=opts, providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0

    addressee = passage_addressee(TEXT)
    t0 = time.perf_counter()
    phonemized = []
    for sentence in sentences(TEXT):
        addr = addressee if sentence_addressee(sentence) is None else None
        phonemized.append(phonemize(sentence, addressee=addr))
    phonemize_s = time.perf_counter() - t0

    rows = []
    for voice, voice_id in VOICES.items():
        t0 = time.perf_counter()
        waves = []
        for phones in phonemized:
            audio, _durations = session.run(None, {
                "tokens": np.array([phones.ids], dtype=np.int64),
                "stress": np.array([phones.stress], dtype=np.int64),
                "voice": np.array([voice_id], dtype=np.int64),
                "speed": np.array([1.0], dtype=np.float32),
            })
            waves.append(audio[0].astype(np.float32))
        infer_s = time.perf_counter() - t0
        wave = np.concatenate(waves)
        peak = float(np.abs(wave).max()) if wave.size else 0.0
        if peak > 0.99:
            wave = wave * (0.99 / peak)
        filename = f"preview-replies-egyptian-tinyvoca-{voice.removeprefix('arzcs_')}.wav"
        out = ROOT / "samples" / filename
        sf.write(out, wave, SAMPLE_RATE, subtype="PCM_16")
        duration = len(wave) / SAMPLE_RATE
        rows.append({
            "voice": voice,
            "file": f"samples/{filename}",
            "bytes": out.stat().st_size,
            "audio_seconds": round(duration, 3),
            "inference_seconds": round(infer_s, 3),
            "rtf_inference_only": round(infer_s / duration, 4),
            "peak_before_normalization": round(peak, 4),
        })
        print(rows[-1])

    result = {
        "engine": "oddadmix/tiny-voca-neural-egyptian-code-switching (ONNX fp32)",
        "text": TEXT,
        "addressee_gender_detected": addressee,
        "sentences": sentences(TEXT),
        "phoneme_tokens_per_sentence": [len(p) for p in phonemized],
        "unknown_symbols": [list(p.unknown) for p in phonemized],
        "onnx_session_load_seconds": round(load_s, 3),
        "phonemize_seconds_all_sentences": round(phonemize_s, 3),
        "rows": rows,
    }
    (ROOT / "results" / "egyptian-tinyvoca-onnx.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
          ("addressee_gender_detected", "phoneme_tokens_per_sentence",
           "unknown_symbols", "onnx_session_load_seconds",
           "phonemize_seconds_all_sentences")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
