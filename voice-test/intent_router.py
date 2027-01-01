#!/usr/bin/env python3
"""Arabic Intent Router prototype (stdlib only, Pi-friendly).

Purpose: absorb typical Whisper-small Arabic errors (word endings, hamzas,
ة/ه, ى/ي) observed in the 2026-12-11 TTS->STT smoke test, and extract
structured intents + slots locally before falling back to an LLM.

Design:
- normalize(): strip diacritics/punctuation, unify hamzas/ة/ى, eastern digits.
- fuzzy token match (difflib ratio) against a small domain lexicon
  (devices, rooms, actions) so e.g. صالتي->الصالة, التكيف->التكييف,
  موسق->موسيقى, بكورة->بكرة, مؤقة->مؤقت still resolve.
- rule order matters: correction/negation and stop/barge-in first (safety:
  never execute the opposite of what was asked), then compound commands,
  then single intents, then general_question fallback for the LLM layer.

History: v1 was tuned on the 12-phrase smoke set (12/12 there). A held-out
audit on 2026-12-11 (test_intent_router_heldout.py, 24 unseen Egyptian
formulations) scored 10/24 intents before fixes -- missing ac_on,
music_off, curtains alone, dim alone, volume, time, relative reminders,
several number words/cities/prayers, and, worst, a correction utterance
("شغلي النور لا استني اقفليه") executed the FIRST action. The rules below
fix those classes generally; re-running the held-out file afterwards is a
regression test, not proof of generalization. That still needs Ahmed's
real recordings and fresh phrases. No network, no dependencies.
"""
from __future__ import annotations

import json
import re
import sys
from difflib import SequenceMatcher

_DIACRITICS = re.compile(r"[\u064b-\u0652\u0640]")
_PUNCT = re.compile(r"[^\w\s%]", re.UNICODE)
_EASTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text).translate(_EASTERN)
    for src, dst in [("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ؤ", "و"),
                     ("ئ", "ي"), ("ى", "ي"), ("ة", "ه")]:
        text = text.replace(src, dst)
    return _PUNCT.sub(" ", text).strip()


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def fuzzy_in(tokens: list[str], lexicon: dict[str, list[str]],
             threshold: float = 0.8) -> dict[str, str]:
    """Return {canonical: matched_token} for lexicon entries found fuzzily.

    Also tries stripping a leading ال / و / ب prefix, common in transcripts
    (e.g. باجتماع, والستائر).
    """
    found: dict[str, str] = {}
    variants = []
    for tok in tokens:
        variants.append(tok)
        for pre in ("وال", "ال", "و", "ب", "ل"):
            if tok.startswith(pre) and len(tok) > len(pre) + 2:
                variants.append(tok[len(pre):])
    for canonical, forms in lexicon.items():
        for form in forms:
            form_n = normalize(form)
            for tok in variants:
                # First-letter guard kills ساعة~صالة / وقت~مؤقت false hits.
                if tok == form_n or (tok[:1] == form_n[:1]
                                     and _sim(tok, form_n) >= threshold):
                    found[canonical] = tok
                    break
            if canonical in found:
                break
    return found


ROOMS = {"الصالة": ["الصالة", "صالتي", "صاله"], "أوضة النوم": ["نوم"],
         "المكتب": ["المكتب"], "المطبخ": ["المطبخ"],
         "الحمام": ["الحمام"], "أوضة الأولاد": ["اولاد", "أولاد"]}
DEVICES = {"النور": ["نور", "إضاءة", "اضاءة"], "التكييف": ["التكييف", "تكييف"],
           "الستائر": ["الستائر", "ستائر"],
           "الموسيقى": ["موسيقى", "أغاني", "اغاني", "أغنية", "قرآن", "قران"]}
ACTIONS = {"on": ["شغل", "شغلي", "افتح", "ولع"],
           "off": ["اطفي", "أطف", "اقفل", "طفي"],
           "dim": ["خفض", "خفف", "قلل"],
           "stop": ["وقف", "وقفي", "اسكت", "ستوب"],
           "volume_up": ["زود", "ارفع", "علي"],
           "volume_down": ["وطي", "نزل"]}
NUMBERS = {"نص": 0.5, "واحد": 1, "اتنين": 2, "ثلاثة": 3, "تلاتة": 3,
           "أربعة": 4, "اربعة": 4, "خمسة": 5, "ستة": 6, "سبعة": 7,
           "ثمانية": 8, "تمانية": 8, "تسعة": 9, "عشرة": 10, "عشر": 10,
           "حداشر": 11, "اتناشر": 12, "خمستاشر": 15, "عشرين": 20,
           "تلاتين": 30, "اربعين": 40, "أربعين": 40, "خمسين": 50,
           "ستين": 60, "سبعين": 70, "تمانين": 80, "تسعين": 90,
           "خمسة وسبعين": 75, "مية": 100}
CITIES = ["الرياض", "جدة", "مكة", "المدينة", "الدمام", "الخبر", "الظهران",
          "القاهرة", "الإسكندرية", "اسكندرية", "دبي", "أبوظبي", "الكويت",
          "الدوحة", "المنامة", "مسقط"]
PRAYERS = {"الفجر": ["الفجر"], "الظهر": ["الظهر", "الضهر"],
           "العصر": ["العصر"], "المغرب": ["المغرب"],
           "العشاء": ["العشاء", "العشا"]}
PERIODS = ["الصبح", "الضهر", "الظهر", "العصر", "المغرب", "بالليل",
           "المسا", "المساء", "الفجر"]

# Egyptian negation wraps the verb: ما تشغليش / متشغليش / بلاش تشغلي /
# اوعي تشغلي / لا تشغلي. Executing a negated command is the worst failure
# a home device can make, so this is checked before any action rule.
_NEGATED = re.compile(
    r"(?:^|\s)(?:ما|مت|مش|بلاش|اوعي|اوعى|لا)\s*\S*ش(?:\s|$)"
    r"|(?:^|\s)(?:بلاش|اوعي|اوعى|لا)\s+\S+"
    r"|(?:^|\s)مت\S+ش(?:\s|$)"
    r"|(?:^|\s)مش\s+(?:عايز|عاوز|عايزه|عاوزه)(?:\s|$)")
# Mid-utterance self-correction: only what follows the marker counts.
_CORRECTION = re.compile(r"\b(?:لا\s+)?(?:استني|استنى|استناني|لحظه|لحظة)\b")


def _number(tokens: list[str]):
    # Multi-word numbers first ("خمسة وسبعين"=75): a token scan would
    # stop at خمسة=5. Also compose ones + و+tens generally (تلاتة وستين).
    joined = " ".join(tokens)
    for word, value in sorted(NUMBERS.items(), key=lambda kv: -len(kv[0])):
        if " " in word and normalize(word) in joined:
            return value
    norm_map = {normalize(w): v for w, v in NUMBERS.items() if " " not in w}
    for i, tok in enumerate(tokens):
        if tok.isdigit():
            return int(tok)
        if tok in norm_map:
            if i + 1 < len(tokens) and tokens[i + 1].startswith("و"):
                tens = norm_map.get(tokens[i + 1][1:])
                if tens and tens >= 20 and norm_map[tok] < 10:
                    return norm_map[tok] + tens
            return norm_map[tok]
    return None


def _duration_minutes(tokens: list[str]):
    """ربع ساعة=15, نص ساعة=30, ساعة=60, X دقيقة, X ساعة/ساعات."""
    joined = " ".join(tokens)
    if "ربع" in tokens and "ساعه" in joined:
        return 15
    if "نص" in tokens and "ساعه" in joined:
        return 30
    num = _number([t for t in tokens if t != "نص"])
    if num is None:
        return 60 if "ساعه" in joined else None
    if any(t.startswith("ساع") for t in tokens):
        return int(num * 60)
    return int(num)


def _brightness_pct(tokens: list[str]):
    joined = " ".join(tokens)
    if any(w in joined for w in ("للنص", "النص")) or "نص" in tokens:
        return 50
    if "ربع" in tokens:
        return 25
    num = _number(tokens)
    return int(num) if num and num > 1 else None


def route(text: str) -> dict:
    norm = normalize(text)

    # 0a) Self-correction: route only the corrected tail, inheriting the
    # device/room named before the marker ("شغلي النور لا استني اقفليه").
    m = _CORRECTION.search(norm)
    if m and norm[:m.start()].strip():
        tail = norm[m.end():].strip()
        if tail:
            out = route(tail)
            head = route(norm[:m.start()])
            for key in ("device", "room"):
                if key not in out["slots"] and key in head["slots"]:
                    out["slots"][key] = head["slots"][key]
            # A bare corrected verb inherits the head device's intent.
            if out["intent"] == "general_question":
                dev = out["slots"].get("device")
                acts = fuzzy_in(tail.split(), ACTIONS)
                verb = "on" if "on" in acts else "off" if "off" in acts else None
                if dev == "النور" and verb:
                    out["intent"] = f"light_{verb}"
                elif dev == "التكييف" and verb:
                    out["intent"] = f"ac_{verb}"
                elif dev == "الموسيقى" and verb == "off":
                    out["intent"] = "music_off"
            out["normalized"] = norm
            out["corrected"] = True
            return out

    # Strip the vocative wake name before routing: "أماني" fuzzy-matches
    # "أغاني" and would turn a light command into music. "آلاء" (the
    # assistant's name since 2026-12-12) is stripped too, so the router
    # accepts either wake name until Ahmed decides which one the device
    # listens for; wake-word detection itself is a separate ESP32 model.
    tokens = [t for t in norm.split()
              if t not in ("اماني", "ايماني", "الاء", "يا")] or norm.split()
    rooms = fuzzy_in(tokens, ROOMS)
    devices = fuzzy_in(tokens, DEVICES)
    actions = fuzzy_in(tokens, ACTIONS)
    slots: dict = {}
    if rooms:
        slots["room"] = next(iter(rooms))
    if devices:
        slots["device"] = next(iter(devices))

    def has(*words: str) -> bool:
        return bool(fuzzy_in(tokens, {w: [w] for w in words}))

    def result(intent: str, confidence: str = "high") -> dict:
        return {"intent": intent, "slots": slots,
                "confidence": confidence, "normalized": norm}

    # 0b) Negation: acknowledge, execute nothing. (Stop words excluded:
    # "ما توقفيش" still means keep going, i.e. also no action -- negated
    # covers it; a plain "اسكتي" has no negation marker.)
    if _NEGATED.search(norm) and devices:
        return result("negated")
    # 1) Safety: barge-in / stop always wins.
    if "stop" in actions:
        return result("stop")
    # 2) Compound: light + AC in one utterance (both must execute).
    if "النور" in devices and "التكييف" in devices \
            and ("on" in actions or "off" in actions):
        # Each device takes the verb nearest it, so opposite verbs
        # ("اطفي النور وشغل التكييف") do not bleed across devices.
        def nearest_verb(*needles):
            idx = next((i for i, t in enumerate(tokens)
                        if any(n in t for n in needles)), len(tokens))
            near = fuzzy_in(tokens[max(0, idx - 2):idx + 1], ACTIONS)
            return "off" if "off" in near else "on" if "on" in near else None
        slots["light_action"] = nearest_verb("نور", "اضاء") or \
            ("on" if "on" in actions else "off")
        slots["ac_action"] = nearest_verb("تكييف", "تكيف") or \
            slots["light_action"]
        return result("compound_light_and_ac")
    # 3) Compound: curtains + dim (two actions in one utterance).
    if "الستائر" in devices and "dim" in actions:
        pct = _brightness_pct(tokens)
        if pct is not None:
            slots["brightness_pct"] = pct
        return result("compound_curtains_and_dim")
    # 4) Timer before reminder: مؤقت/تايمر is unambiguous.
    if has("مؤقت", "مؤقتا", "مؤقة", "تايمر"):
        mins = _duration_minutes(tokens)
        if mins is not None:
            slots["duration_minutes"] = mins
        return result("set_timer")
    # 5) AC on/off, with optional delay ("بعد نص ساعة").
    if "التكييف" in devices and ("on" in actions or "off" in actions):
        if "بعد" in tokens:
            delay = _duration_minutes(tokens[tokens.index("بعد") + 1:])
            if delay is not None:
                slots["delay_minutes"] = delay
        elif "نص" in tokens and has("ساعة"):
            slots["delay_minutes"] = 30
        return result("ac_off" if "off" in actions else "ac_on")
    # 6) Curtains alone.
    if "الستائر" in devices and ("on" in actions or "off" in actions):
        return result("curtains_open" if "on" in actions else "curtains_close")
    # 8) Weather / prayer / news: information intents.
    if has("الطقس", "الجو"):
        city = next((c for c in CITIES if has(c)), None)
        if city:
            slots["city"] = "الإسكندرية" if city == "اسكندرية" else city
        if has("بكرة", "بكره"):
            slots["when_day"] = "بكرة"
        return result("weather")
    if has("أذان", "اذان") or "الصلاه" in tokens:
        prayer = next((p for p, forms in PRAYERS.items()
                       if fuzzy_in(tokens, {p: forms})), None)
        if prayer:
            slots["prayer"] = prayer
        return result("prayer_time")
    if has("الأخبار", "اخبار") and (
            any("لخص" in t for t in tokens)
            or has("ايه", "آخر", "اخر", "النهاردة", "اليوم")):
        return result("news_summary")
    # 8b) Time query (local clock, no service needed).
    if (has("الساعة") and has("كام", "كم")) or (has("الوقت") and has("كام", "ايه")):
        return result("time_query")
    # 9) Music: volume and off before play (علي = "raise" only with music;
    # as a preposition elsewhere it must not trigger volume).
    if "الموسيقى" in devices:
        if "volume_up" in actions and has("صوت", "الموسيقى", "اغاني", "أغاني"):
            return result("volume_up")
        if "volume_down" in actions:
            return result("volume_down")
        if "off" in actions:
            return result("music_off")
        if has("هادية", "هاديه"):
            slots["mood"] = "هادية"
        if has("قرآن", "قران"):
            slots["media"] = "قرآن"
        return result("play_music")
    # 10) Reminders (shopping vs scheduled vs relative).
    if has("ذكرني", "فكريني", "فاكريني", "ذكريني"):
        if has("بشراء", "شراء", "اشتري"):
            items = [w for w in ("حليب", "خبز", "قهوة") if has(w)]
            slots["items"] = items
            return result("shopping_reminder")
        if "بعد" in tokens:
            delay = _duration_minutes(tokens[tokens.index("بعد") + 1:])
            if delay is not None:
                slots["delay_minutes"] = delay
        if has("بكرة", "بكره"):
            slots["when_day"] = "بكرة"
        hour = _number([t for t in tokens if t != "نص"])
        if hour is not None and "delay_minutes" not in slots:
            slots["when_hour"] = hour
        period = next((p for p in PERIODS if has(p)), None)
        if period:
            slots["when_period"] = period
        return result("reminder")
    # 11) Dim light alone.
    if "النور" in devices and "dim" in actions:
        pct = _brightness_pct(tokens)
        if pct is not None:
            slots["brightness_pct"] = pct
        return result("dim_light")
    # 12) Light on/off.
    if "النور" in devices and ("on" in actions or "off" in actions):
        return result("light_on" if "on" in actions else "light_off")
    # 13) Fallback: hand to LLM layer, keep normalized text.
    return result("general_question", "fallback")


if __name__ == "__main__":
    for line in sys.argv[1:] or [l.strip() for l in sys.stdin if l.strip()]:
        print(json.dumps({"input": line, **route(line)}, ensure_ascii=False))
