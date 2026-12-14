#!/usr/bin/env python3
"""اختبار دخاني TTS -> STT بصوت اصطناعي (Piper) ثم نسخ (faster-whisper).

تنبيه: هذا اختبار دخاني للتحقق من سلامة الحلقة وقياس الأزمنة فقط،
وليس بديلًا عن اختبار صوت بشري حقيقي (صوت أحمد) ولا عن ضوضاء الغرفة.

الاستخدام:
  .venv/bin/python run_smoke.py tts                 # توليد WAV لكل العبارات
  .venv/bin/python run_smoke.py stt --model base    # نسخ العينات المولّدة
  .venv/bin/python run_smoke.py stt --model small
  .venv/bin/python run_smoke.py stt --model small --audio-dir recordings
      # نسخ تسجيلات حقيقية بصيغة phrase-01.wav ... phrase-12.wav
"""
import argparse, json, time, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHRASES = json.loads((ROOT / "phrases.json").read_text(encoding="utf-8"))["phrases"]


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def run_tts():
    from piper import PiperVoice
    model = ROOT / "models" / "ar_JO-kareem-medium.onnx"
    t0 = time.perf_counter()
    voice = PiperVoice.load(str(model))
    load_s = time.perf_counter() - t0
    rows = []
    for p in PHRASES:
        out = ROOT / "samples" / f"phrase-{p['id']:02d}.wav"
        t0 = time.perf_counter()
        with wave.open(str(out), "wb") as wf:
            voice.synthesize_wav(p["text"], wf)
        gen_s = time.perf_counter() - t0
        dur = wav_seconds(out)
        rows.append({"id": p["id"], "file": str(out.relative_to(ROOT)),
                     "audio_seconds": round(dur, 2), "tts_seconds": round(gen_s, 3),
                     "tts_rtf": round(gen_s / dur, 3) if dur else None})
        print(f"[{p['id']:02d}] {dur:.2f}s صوت، توليد {gen_s:.2f}s — {p['text']}")
    result = {"stage": "tts", "engine": "piper-tts", "voice": "ar_JO-kareem-medium",
              "model_load_seconds": round(load_s, 2), "rows": rows,
              "total_audio_seconds": round(sum(r["audio_seconds"] for r in rows), 2),
              "total_tts_seconds": round(sum(r["tts_seconds"] for r in rows), 2)}
    (ROOT / "results" / "tts.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
          ("model_load_seconds", "total_audio_seconds", "total_tts_seconds")}, ensure_ascii=False))


def load_wav_16k(path: Path):
    """قراءة WAV بالمكتبة القياسية وإعادة عيّنة خطية إلى 16kHz أحادي.

    نتجنب فك الصوت داخل faster-whisper (PyAV) لأن إصداراته الحديثة كسرت
    التوافق (metadata_errors)، ولأن هذا المسار أخف على Raspberry Pi.
    """
    import numpy as np
    with wave.open(str(path), "rb") as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"يُدعم WAV بـ16-bit فقط، وجدت {width * 8}-bit في {path}")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if rate != 16000:
        idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / rate))
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def run_stt(model_size: str, audio_dir: str):
    from faster_whisper import WhisperModel
    t0 = time.perf_counter()
    model = WhisperModel(model_size, device="cpu", compute_type="int8",
                         cpu_threads=4, download_root=str(ROOT / "models" / "whisper"))
    load_s = time.perf_counter() - t0
    rows = []
    for p in PHRASES:
        audio = ROOT / audio_dir / f"phrase-{p['id']:02d}.wav"
        if not audio.exists():
            print(f"[{p['id']:02d}] مفقود: {audio}"); continue
        dur = wav_seconds(audio)
        t0 = time.perf_counter()
        segments, info = model.transcribe(load_wav_16k(audio), language="ar", beam_size=5,
                                          vad_filter=False)
        text = "".join(s.text for s in segments).strip()
        stt_s = time.perf_counter() - t0
        rows.append({"id": p["id"], "reference": p["text"], "hypothesis": text,
                     "audio_seconds": round(dur, 2), "stt_seconds": round(stt_s, 2),
                     "stt_rtf": round(stt_s / dur, 3) if dur else None})
        print(f"[{p['id']:02d}] {stt_s:.2f}s — {text}")
    tag = Path(audio_dir).name
    result = {"stage": "stt", "engine": "faster-whisper", "model": model_size,
              "compute_type": "int8", "cpu_threads": 4, "beam_size": 5,
              "audio_dir": audio_dir, "model_load_seconds": round(load_s, 2),
              "rows": rows, "results": rows,
              "total_audio_seconds": round(sum(r["audio_seconds"] for r in rows), 2),
              "total_stt_seconds": round(sum(r["stt_seconds"] for r in rows), 2)}
    out = ROOT / "results" / f"stt-{model_size}-{tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"حُفظ: {out} | تحميل النموذج {load_s:.1f}s | "
          f"صوت {result['total_audio_seconds']}s | نسخ {result['total_stt_seconds']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tts", "stt"])
    ap.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium"])
    ap.add_argument("--audio-dir", default="samples")
    a = ap.parse_args()
    run_tts() if a.stage == "tts" else run_stt(a.model, a.audio_dir)
