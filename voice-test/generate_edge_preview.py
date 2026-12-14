#!/usr/bin/env python3
"""توليد معاينة Edge TTS باللهجة المصرية (خدمة سحابية غير رسمية الواجهة).

ملحوظة بيئة: edge-tts يبني سياق TLS من certifi فقط ويتجاهل SSL_CERT_FILE،
في بيئات الخروج عبر proxy مع CA خاص يفشل التحقق. هنا نستبدل السياق بآخر
يقرأ حزمة CA التي تحددها البيئة (SSL_CERT_FILE) مع بقاء التحقق مفعّلًا؛
لا نعطّل التحقق من الشهادات أبدًا.
"""
import asyncio
import json
import os
import ssl
import time
from pathlib import Path

import edge_tts
import edge_tts.communicate as communicate_module

ROOT = Path(__file__).resolve().parent
TEXT = ("تمام يا أحمد، شغّلت نور الصالة. حاضر، هطفي التكييف بعد نص ساعة. "
        "تمام، هفكّرك بكرة الساعة سبعة الصبح باجتماع الشغل. عاصمة اليابان هي طوكيو.")
VOICES = {
    "ar-EG-SalmaNeural": "preview-replies-egyptian-edge-salma.mp3",
    "ar-EG-ShakirNeural": "preview-replies-egyptian-edge-shakir.mp3",
}


def install_env_ca_context() -> str:
    cafile = os.environ.get("SSL_CERT_FILE")
    if cafile and Path(cafile).exists():
        communicate_module.SSL_CTX = ssl.create_default_context(cafile=cafile)
        return "SSL_CERT_FILE"
    communicate_module.SSL_CTX = ssl.create_default_context()
    return "system-default"


async def main() -> None:
    ca_source = install_env_ca_context()
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    rows = []
    for voice, filename in VOICES.items():
        out = ROOT / "samples" / filename
        t0 = time.perf_counter()
        comm = edge_tts.Communicate(TEXT, voice, proxy=proxy)
        await comm.save(str(out))
        elapsed = time.perf_counter() - t0
        rows.append({
            "voice": voice,
            "file": f"samples/{filename}",
            "bytes": out.stat().st_size,
            "generation_seconds_including_network": round(elapsed, 3),
        })
        print(voice, rows[-1])
    result = {
        "engine": "Microsoft Edge online TTS via edge-tts (unofficial interface)",
        "text": TEXT,
        "ca_source": ca_source,
        "proxy_used": bool(proxy),
        "rows": rows,
    }
    (ROOT / "results" / "egyptian-edge-tts.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
