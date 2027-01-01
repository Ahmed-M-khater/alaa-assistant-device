#!/usr/bin/env python3
"""Held-out generalization audit for intent_router (2026-12-11).

24 Egyptian formulations written AFTER the router, none copied from the
12-phrase smoke set: synonyms, negation/correction, compound commands,
missing intents (AC on, music off, curtains alone, dim alone, time),
relative reminders, and number words the lexicon had not seen.

Honest scope: the first run of this file is the held-out measurement.
Once failures are fixed, re-running it is a regression test, not proof of
generalization -- that still needs Ahmed's real recordings and fresh
phrases he invents himself.
"""
import json
import pathlib
import sys

from intent_router import route

# (phrase, expected_intent, expected_slots_subset)
CASES = [
    ("ولعي نور المطبخ", "light_on", {"room": "المطبخ"}),
    ("اقفلي إضاءة المكتب", "light_off", {"room": "المكتب"}),
    ("شغلي التكييف", "ac_on", {}),
    ("طفي التكييف دلوقتي", "ac_off", {}),
    ("علي صوت الموسيقى شوية", "volume_up", {}),
    ("وطي الموسيقى", "volume_down", {}),
    ("اقفلي الأغاني", "music_off", {}),
    ("شغلي قرآن في الصالة", "play_music", {"room": "الصالة"}),
    ("افتحي الستاير", "curtains_open", {}),
    ("اقفلي الستاير", "curtains_close", {}),
    ("فكريني بعد ساعة أشرب الدوا", "reminder", {"delay_minutes": 60}),
    ("ذكريني الساعة تمانية بالليل أكلم ماما", "reminder",
     {"when_hour": 8, "when_period": "بالليل"}),
    ("اعملي تايمر ربع ساعة", "set_timer", {"duration_minutes": 15}),
    ("مؤقت عشرين دقيقة للفرن", "set_timer", {"duration_minutes": 20}),
    ("الجو عامل ايه في جدة بكرة", "weather", {"city": "جدة"}),
    ("فاضل قد ايه على أذان العشا", "prayer_time", {"prayer": "العشاء"}),
    ("لخصيلي أخبار الرياضة", "news_summary", {}),
    ("لا استني ما تشغليش نور الصالة", "negated", {}),
    ("شغلي النور لا استني اقفليه", "light_off", {}),
    ("اسكتي خالص", "stop", {}),
    ("خفضي إضاءة أوضة النوم للنص", "dim_light",
     {"room": "أوضة النوم", "brightness_pct": 50}),
    ("شغلي نور الصالة واطفي التكييف", "compound_light_and_ac", {}),
    ("الساعة كام دلوقتي", "time_query", {}),
    ("النهاردة ايه في الأخبار", "news_summary", {}),
    # انحدار مراجعة 2027-01-02: فعلان متعاكسان وعدد مركّب.
    ("اطفي النور وشغل التكييف", "compound_light_and_ac",
     {"light_action": "off", "ac_action": "on"}),
    ("خفف النور خمسة وسبعين", "dim_light", {"brightness_pct": 75}),
]


def main() -> int:
    rows, intent_ok, full_ok = [], 0, 0
    for phrase, expected, slots in CASES:
        out = route(phrase)
        i_ok = out["intent"] == expected
        s_ok = all(out["slots"].get(k) == v for k, v in slots.items())
        intent_ok += i_ok
        full_ok += i_ok and s_ok
        rows.append({"phrase": phrase, "expected_intent": expected,
                     "expected_slots": slots, **out,
                     "intent_correct": i_ok, "slots_correct": s_ok})
        mark = "OK  " if i_ok and s_ok else ("SLOT" if i_ok else "MISS")
        print(f"{mark} exp={expected:<24} got={out['intent']:<24} "
              f"slots={out['slots']}  <- {phrase}")
    total = len(CASES)
    print(f"\nIntent: {intent_ok}/{total} = {intent_ok/total:.0%}   "
          f"Intent+slots: {full_ok}/{total} = {full_ok/total:.0%}")
    here = pathlib.Path(__file__).parent
    out_path = here / "results/intent-router-heldout.json"
    out_path.write_text(json.dumps(
        {"intent_correct": intent_ok, "full_correct": full_ok,
         "total": total, "rows": rows}, ensure_ascii=False, indent=2), "utf-8")
    return 0 if full_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
