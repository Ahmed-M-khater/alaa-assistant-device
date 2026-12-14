#!/usr/bin/env python3
"""Wake-name vocative regression tests (2026-12-12).

Ahmed renamed the assistant from أماني to آلاء on 2026-12-12; whether the
hardware device's wake name also changes is undecided. The intent router
must accept either vocative without letting the name leak into routing
(أماني fuzzy-matches أغاني; آلاء must not disturb negation/correction).
Wake-word *detection* on the ESP32-S3 is a separate model and is not
tested here -- a shorter name like آلاء may false-accept more easily,
which only on-device trials with Ahmed's voice can settle.
"""
import sys

from intent_router import route

CASES = [
    ("يا آلاء شغلي نور الصالة", "light_on", {"room": "الصالة"}),
    ("يا آلاء اقفلي الأغاني", "music_off", {}),
    ("آلاء علي صوت الموسيقى شوية", "volume_up", {}),
    ("يا آلاء الساعة كام دلوقتي", "time_query", {}),
    ("يا آلاء شغلي النور لا استني اقفليه", "light_off", {}),
    ("يا آلاء ما تشغليش نور الصالة", "negated", {}),
    ("يا أماني شغلي نور الصالة", "light_on", {"room": "الصالة"}),
    ("يا ايماني شغل النور الصالة", "light_on", {"room": "الصالة"}),
]


def main() -> int:
    ok = 0
    for phrase, expected, slots in CASES:
        out = route(phrase)
        good = out["intent"] == expected and all(
            out["slots"].get(k) == v for k, v in slots.items())
        ok += good
        print(f"{'OK  ' if good else 'MISS'} exp={expected:<14} "
              f"got={out['intent']:<14} slots={out['slots']}  <- {phrase}")
    print(f"\nWake names: {ok}/{len(CASES)}")
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
