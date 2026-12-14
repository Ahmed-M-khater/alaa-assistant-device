#!/usr/bin/env python3
"""الحلقة المحلية الكاملة دون إنترنت:

نص نسخ (يمثل ناتج Whisper small) ← intent_router ← رد مصري (reply.py)
← tiny-voca نسائي ONNX (tts_local.py) ← WAV مطبّع المستوى.

الاستخدام:
  .venv/bin/python local_loop.py "شغل نور الصالة" "اطفي التكييف بعد نص ساعة"
  .venv/bin/python local_loop.py --demo-six
      # عبارات أحمد الست كما وصلت نصيًا + ملف صوتي واحد بردودها متتابعة
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from intent_router import route
from reply import reply_for_route
from tts_local import SAMPLE_RATE, EgyptianFemaleTTS, write_wav

ROOT = Path(__file__).resolve().parent
AHMED_SIX = [
    "يا ايماني شغل النور الصالة",
    "اطفئي التكييف بعد نص ساعة",
    "فكريني بكرة الساعة سبعة الصبح باجتماع الشغل",
    "ايه اخبار الطقس في الرياض النهاردة",
    "شغل موسيقى هادية في اوضة النوم",
    "ما هي عاصمة اليابان",
]
REPLY_GAP_S = 0.45


def run_loop(texts: list[str], out_wav: Path, json_out: Path | None) -> dict:
    tts = EgyptianFemaleTTS()
    rows, waves = [], []
    gap = np.zeros(int(REPLY_GAP_S * SAMPLE_RATE), dtype=np.float32)
    for text in texts:
        t0 = time.perf_counter()
        routed = route(text)
        route_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        reply = reply_for_route(routed)
        reply_s = time.perf_counter() - t0

        waveform, tts_info = tts.synthesize(reply)
        if waves:
            waves.append(gap)
        waves.append(waveform)
        rows.append({
            "input_transcript": text,
            "intent": routed["intent"],
            "slots": routed["slots"],
            "confidence": routed["confidence"],
            "reply_text": reply,
            "route_seconds": round(route_s, 4),
            "reply_seconds": round(reply_s, 4),
            **tts_info,
            "loop_total_seconds": round(
                route_s + reply_s + tts_info["tts_total_seconds"], 3),
        })
        print(json.dumps(rows[-1], ensure_ascii=False))

    combined = np.concatenate(waves) if waves else np.zeros(0, dtype=np.float32)
    write_wav(out_wav, combined, SAMPLE_RATE)
    summary = {
        "engine": "local loop: intent_router -> reply.py -> tiny-voca-neural "
                  "arzcs_female ONNX (no PyTorch, no network)",
        "model_load_seconds": round(tts.load_seconds, 3),
        "frontend_warmup_seconds": round(tts.warmup_seconds, 3),
        "combined_file": str(out_wav.relative_to(ROOT))
        if out_wav.is_relative_to(ROOT) else str(out_wav),
        "combined_audio_seconds": round(len(combined) / SAMPLE_RATE, 3),
        "total_loop_seconds": round(sum(r["loop_total_seconds"] for r in rows), 3),
        "rows": rows,
    }
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("model_load_seconds", "combined_file",
                       "combined_audio_seconds", "total_loop_seconds")},
                     ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("texts", nargs="*", help="نصوص تمثل نسخ Whisper")
    ap.add_argument("--demo-six", action="store_true",
                    help="تشغيل عبارات أحمد الست كما وصلت نصيًا")
    ap.add_argument("--out", default=None, help="مسار WAV المجمع")
    ap.add_argument("--json-out", default=None, help="مسار تقرير JSON")
    args = ap.parse_args()

    texts = AHMED_SIX if args.demo_six else args.texts
    if not texts:
        ap.error("مرّر نصًا واحدًا على الأقل أو --demo-six")
    out = Path(args.out) if args.out else ROOT / "samples" / (
        "local-loop-ahmed-six-replies-female.wav" if args.demo_six
        else "local-loop-replies-female.wav")
    json_out = Path(args.json_out) if args.json_out else (
        ROOT / "results" / "local-loop-ahmed-six.json" if args.demo_six else None)
    run_loop(texts, out, json_out)


if __name__ == "__main__":
    main()
