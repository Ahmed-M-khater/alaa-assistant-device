#!/usr/bin/env python3
"""نصوص رد مصرية لناتج intent_router (محلي بالكامل، مكتبة قياسية فقط).

المتكلمة مؤنثة (صوت arzcs_female الذي قبله أحمد) والمخاطَب مذكر (أحمد).
هذه الوحدة تولّد نص الرد فقط؛ تنفيذ الأوامر فعليًا (إضاءة/تذكيرات/طقس)
طبقة لاحقة، لذلك ردود الطقس والصلاة والأخبار توضح صراحة أن الخدمة لم
تُربط بعد بدل اختلاق بيانات.
"""
from __future__ import annotations

import datetime

_NUMBER_WORDS = {
    1: "دقيقة واحدة", 2: "دقيقتين", 3: "تلات دقايق", 4: "أربع دقايق",
    5: "خمس دقايق", 10: "عشر دقايق", 15: "ربع ساعة", 20: "عشرين دقيقة",
    30: "نص ساعة", 45: "تلات أرباع الساعة", 60: "ساعة",
}
_HOUR_WORDS = {
    1: "واحدة", 2: "اتنين", 3: "تلاتة", 4: "أربعة", 5: "خمسة",
    6: "ستة", 7: "سبعة", 8: "تمانية", 9: "تسعة", 10: "عشرة",
    11: "حداشر", 12: "اتناشر",
}
_PCT_WORDS = {25: "خمسة وعشرين", 50: "خمسين", 75: "خمسة وسبعين", 100: "مية"}


def _duration(minutes) -> str:
    try:
        m = int(minutes)
    except (TypeError, ValueError):
        return f"{minutes} دقيقة"
    return _NUMBER_WORDS.get(m, f"{m} دقيقة")


def _join_ar(items: list[str]) -> str:
    items = [str(i) for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return " و".join([", ".join(items[:-1]), items[-1]]) if len(items) > 2 \
        else f"{items[0]} و{items[1]}"


def make_reply(intent: str, slots: dict | None = None) -> str:
    """حوّل intent + slots إلى نص رد مصري واحد جاهز للنطق."""
    slots = slots or {}
    room = slots.get("room")

    if intent == "light_on":
        return f"تمام يا أحمد، شغّلت نور {room}." if room else "تمام يا أحمد، شغّلت النور."
    if intent == "light_off":
        return f"حاضر، طفيت نور {room}." if room else "حاضر، طفيت النور."
    if intent == "ac_off":
        delay = slots.get("delay_minutes")
        if delay:
            return f"حاضر، هطفي التكييف بعد {_duration(delay)}."
        return "حاضر، طفيت التكييف."
    if intent == "reminder":
        if slots.get("delay_minutes"):
            return f"تمام، هفكّرك بعد {_duration(slots['delay_minutes'])}."
        parts = []
        if slots.get("when_day"):
            parts.append(str(slots["when_day"]))
        hour = slots.get("when_hour")
        if hour is not None:
            parts.append(f"الساعة {_HOUR_WORDS.get(int(hour), hour)}")
        if slots.get("when_period"):
            parts.append(str(slots["when_period"]))
        when = " ".join(parts)
        return f"تمام، هفكّرك {when}." if when else "تمام، هفكّرك."
    if intent == "shopping_reminder":
        items = _join_ar(slots.get("items") or [])
        return f"تمام، هفكّرك تشتري {items}." if items else "تمام، هفكّرك بالمشتريات."
    if intent == "weather":
        city = slots.get("city")
        where = f"الجو في {city}" if city else "الجو"
        return (f"معلش يا أحمد، لسه ما ربطتش خدمة الطقس، "
                f"فمش عارفة أقولك {where} دلوقتي.")
    if intent == "play_music":
        mood = slots.get("mood")
        music = slots.get("media") or (f"موسيقى {mood}" if mood else "الموسيقى")
        return f"حاضر، شغّلت {music} في {room}." if room else f"حاضر، شغّلت {music}."
    if intent == "set_timer":
        dur = slots.get("duration_minutes")
        return f"تمام، ظبطت مؤقت {_duration(dur)}." if dur else "تمام، ظبطت المؤقت."
    if intent == "prayer_time":
        prayer = slots.get("prayer") or "الصلاة الجاية"
        return (f"معلش، لسه ما ربطتش مواقيت الصلاة، "
                f"فمش عارفة فاضل قد إيه على أذان {prayer}.")
    if intent == "news_summary":
        return ("معلش، لسه ما ربطتش مصادر الأخبار، "
                "فمش هقدر ألخص لك آخر الأخبار دلوقتي.")
    if intent == "compound_curtains_and_dim":
        pct = slots.get("brightness_pct")
        pct_text = _PCT_WORDS.get(int(pct), str(pct)) if pct is not None else None
        room_text = room or "المكتب"
        if pct_text:
            return f"تمام، فتحت الستائر وخفّضت إضاءة {room_text} ل{pct_text} في المية."
        return f"تمام، فتحت الستائر وخفّضت إضاءة {room_text}."
    if intent == "ac_on":
        delay = slots.get("delay_minutes")
        if delay:
            return f"حاضر، هشغّل التكييف بعد {_duration(delay)}."
        return "حاضر، شغّلت التكييف."
    if intent == "music_off":
        return "حاضر، قفلت الموسيقى."
    if intent == "volume_up":
        return "تمام، عليّت الصوت."
    if intent == "volume_down":
        return "تمام، وطّيت الصوت."
    if intent == "curtains_open":
        return f"تمام، فتحت ستائر {room}." if room else "تمام، فتحت الستائر."
    if intent == "curtains_close":
        return f"حاضر، قفلت ستائر {room}." if room else "حاضر، قفلت الستائر."
    if intent == "dim_light":
        pct = slots.get("brightness_pct")
        where = f"إضاءة {room}" if room else "الإضاءة"
        if pct is not None:
            pct_text = _PCT_WORDS.get(int(pct), str(pct))
            return f"تمام، خفّضت {where} ل{pct_text} في المية."
        return f"تمام، خفّضت {where}."
    if intent == "compound_light_and_ac":
        light = "شغّلت النور" if slots.get("light_action") == "on" else "طفيت النور"
        ac = "شغّلت التكييف" if slots.get("ac_action") == "on" else "طفيت التكييف"
        return f"تمام يا أحمد، {light} و{ac}."
    if intent == "negated":
        return "تمام، مش هنفّذ حاجة."
    if intent == "time_query":
        # Local clock only -- works fully offline, as the architecture requires.
        now = datetime.datetime.now()
        hour12 = now.hour % 12 or 12
        period = "الصبح" if now.hour < 12 else "بالليل" if now.hour >= 18 else "العصر"
        minute = now.minute
        if minute == 0:
            mins = ""
        elif minute == 30:
            mins = " ونص"
        elif minute == 15:
            mins = " وربع"
        elif minute == 45:
            mins = " إلا ربع"
            hour12 = hour12 % 12 + 1
        else:
            mins = f" و{minute} دقيقة"
        return f"الساعة {_HOUR_WORDS.get(hour12, hour12)}{mins} {period}."
    if intent == "stop":
        return "حاضر، وقّفت."
    # general_question وأي intent غير معروف: fallback واضح بلا اختلاق إجابة.
    return ("معلش يا أحمد، السؤال ده بره الأوامر اللي أعرف أنفذها "
            "محليًا دلوقتي، ولسه ما وصلتش بنموذج الأسئلة العامة.")


def reply_for_route(route_result: dict) -> str:
    """اختصار: خذ ناتج intent_router.route() كاملًا."""
    return make_reply(route_result.get("intent", "general_question"),
                      route_result.get("slots") or {})


if __name__ == "__main__":
    import json
    import sys
    from intent_router import route
    for line in sys.argv[1:]:
        result = route(line)
        print(json.dumps({"input": line, **result,
                          "reply": reply_for_route(result)},
                         ensure_ascii=False))
