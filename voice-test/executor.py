#!/usr/bin/env python3
"""طبقة تنفيذ الأوامر: الرد لا يُقال إلا بعد نتيجة التنفيذ.

الفجوة التي أغلقتها هذه الوحدة (موثقة في ORCHESTRATOR_AR.md):
قوالب reply.py كانت تقول «شغّلت نور الصالة» قبل وجود أي تنفيذ.
هنا الترتيب معكوس ومفروض بالكود:

  route() -> Executor.execute() -> ExecutionResult -> نص الرد

- نجاح فعلي فقط يسمح بصيغة الماضي («شغّلت»).
- فشل الجهاز/عدم رده ينتج اعتذارًا صريحًا، لا ادعاء نجاح.
- حالة قائمة أصلًا («النور شغال») تُقال كما هي.
- أمر مؤجل («اطفي التكييف بعد نص ساعة») يُسجَّل مجدولًا ولا يُدَّعى تنفيذه.
- أمر مركّب يُنفَّذ جزأيه منفصلين؛ نجاح جزء وفشل الآخر يُقال بصدق
  (نجاح جزئي)، لا نجاح كامل.
- نوايا المعلومات غير المربوطة (طقس/صلاة/أخبار/سؤال عام) لا تمر
  على التنفيذ أصلًا؛ ردها الصريح الحالي يبقى كما هو.

الـbackend محقون: SimulatedHome هنا للاختبار والمحاكاة من غير هاردوير،
ونفس الواجهة يستخدمها لاحقًا backend حقيقي (MQTT/Home Assistant من الـPi)
من غير تغيير منطق الرد. مكتبة قياسية فقط، يعمل محليًا بالكامل.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Callable, Protocol

from reply import make_reply

# نوايا لا تنفيذ لها: ردها معلوماتي/اعتذاري صريح في reply.py.
NO_EXECUTION = {"weather", "prayer_time", "news_summary",
                "general_question", "negated", "stop", "time_query"}

# أسماء مصرية للأجهزة في رسائل الفشل/الحالة القائمة.
_DEVICE_AR = {
    "light": "النور", "ac": "التكييف", "music": "الموسيقى",
    "curtains": "الستائر", "volume": "الصوت",
}


@dataclass
class ExecutionResult:
    """نتيجة تنفيذ واحد. status: ok | already | scheduled | failed."""
    status: str
    intent: str
    slots: dict = field(default_factory=dict)
    detail: str = ""          # سبب داخلي للسجل؛ لا يُنطق كما هو
    parts: list["ExecutionResult"] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "already", "scheduled")


class HomeBackend(Protocol):
    """واجهة أي backend: محاكاة اليوم، MQTT/Home Assistant غدًا.

    كل دالة ترجع True عند تأكيد الجهاز، وترفع BackendError عند
    عدم الرد/الرفض. لا ترجع نجاحًا متفائلًا بلا تأكيد.
    """
    def set_light(self, room: str | None, on: bool) -> bool: ...
    def set_ac(self, on: bool) -> bool: ...
    def set_curtains(self, room: str | None, open_: bool) -> bool: ...
    def dim_light(self, room: str | None, pct: int | None) -> bool: ...
    def play_music(self, room: str | None, media: str | None) -> bool: ...
    def stop_music(self) -> bool: ...
    def adjust_volume(self, up: bool) -> bool: ...


class BackendError(Exception):
    """الجهاز لم يؤكد التنفيذ (لا رد، رفض، غير متصل)."""


class SimulatedHome:
    """بيت محاكى بحالة حقيقية في الذاكرة، لاختبار الصدق من غير هاردوير.

    fail_next: مجموعة أجهزة تفشل في المحاولة التالية (محاكاة جهاز
    لا يرد)، تُستهلك مرة واحدة كما يحدث مع انقطاع عابر.
    """

    def __init__(self, fail_next: set[str] | None = None):
        self.lights: dict[str, bool] = {}
        self.brightness: dict[str, int] = {}
        self.ac_on = False
        self.curtains: dict[str, bool] = {}
        self.music_playing = False
        self.volume = 50
        self.fail_next = set(fail_next or set())

    def _gate(self, device: str) -> None:
        if device in self.fail_next:
            self.fail_next.discard(device)
            raise BackendError(f"{device}: no response (simulated)")

    def set_light(self, room, on):
        self._gate("light")
        self.lights[room or "default"] = on
        return True

    def set_ac(self, on):
        self._gate("ac")
        self.ac_on = on
        return True

    def set_curtains(self, room, open_):
        self._gate("curtains")
        self.curtains[room or "default"] = open_
        return True

    def dim_light(self, room, pct):
        self._gate("light")
        key = room or "default"
        self.lights[key] = True
        if pct is not None:
            self.brightness[key] = pct
        return True

    def play_music(self, room, media):
        self._gate("music")
        self.music_playing = True
        return True

    def stop_music(self):
        self._gate("music")
        self.music_playing = False
        return True

    def adjust_volume(self, up):
        self._gate("volume")
        self.volume = max(0, min(100, self.volume + (10 if up else -10)))
        return True


class Executor:
    """ينفّذ ناتج route() على backend ويصيغ الرد من النتيجة فقط."""

    def __init__(self, backend: HomeBackend, scheduler=None,
                 now_fn: Callable[[], datetime.datetime] | None = None):
        self.backend = backend
        # scheduler اختياري (PersistentScheduler): بوجوده تُحفظ الأوامر
        # المؤجلة والتذكيرات والمؤقتات على القرص وتنجو من إعادة التشغيل،
        # وبدونه تبقى في الذاكرة كما في المحاكاة والاختبارات القديمة.
        self.scheduler = scheduler
        self._now = now_fn or (lambda: datetime.datetime.now(
            datetime.timezone.utc).astimezone())
        # سجلات محلية: تذكيرات/مؤقتات/أوامر مؤجلة قيد الانتظار.
        self.reminders: list[dict] = []
        self.timers: list[dict] = []
        self.scheduled: list[dict] = []

    # -- حساب وقت الاستحقاق وحفظ المهمة ----------------------------------
    def _due_at(self, intent: str, slots: dict) -> datetime.datetime | None:
        now = self._now()
        delay = slots.get("delay_minutes")
        if intent == "set_timer":
            delay = slots.get("duration_minutes")
        if delay:
            return now + datetime.timedelta(minutes=float(delay))
        hour = slots.get("when_hour")
        if intent == "reminder" and hour is not None:
            h = int(hour) % 12
            period = str(slots.get("when_period") or "")
            if period in ("العصر", "المغرب", "بالليل", "الليل", "مساء"):
                h += 12
            elif period in ("الضهر", "الظهر") and h == 0:
                h = 12
            day = str(slots.get("when_day") or "")
            due = now.replace(hour=h, minute=0, second=0, microsecond=0)
            if day in ("بكرة", "بكره", "غدا", "غدًا"):
                due += datetime.timedelta(days=1)
            elif due <= now:
                # ساعة فاتت اليوم بلا يوم محدد: المقصود غدًا غالبًا.
                due += datetime.timedelta(days=1)
            return due
        return None  # بلا وقت معروف: تُحفظ ولا تُطلق تلقائيًا

    def _record(self, intent: str, slots: dict,
                memory: list[dict]) -> str:
        """احفظ مهمة مؤجلة/تذكيرًا: على القرص إن وُجد scheduler."""
        if self.scheduler is not None:
            job_id = self.scheduler.schedule(
                intent, slots, self._due_at(intent, slots))
            return f"job:{job_id}"
        memory.append({"intent": intent, "slots": slots})
        return "in-memory"

    def fire_due(self, now: datetime.datetime | None = None,
                 announce=None) -> list[dict]:
        """أطلق كل مهمة مستحقة الآن وارجع بما يجب أن يُقال/يُسجَّل.

        كل عنصر: {job_id, intent, ok, announcement}. فشل جهاز عند
        الإطلاق يُقال بصدق في announcement ولا يُسجَّل done.

        ``announce(text, dedupe_key=...)`` اختياري: يُستدعى لحفظ
        الإعلان دائمًا قبل تعليم المهمة done/failed، ومفتاحه ثابت
        لكل مهمة (``job:<id>``). الترتيب مقصود: انهيار بعد حفظ
        الإعلان وقبل الإكمال يعيد المهمة firing -> pending فتُطلق
        ثانية، لكن حفظ الإعلان الثاني بنفس المفتاح يُتجاهل فلا
        يتكرر النطق، بينما الترتيب العكسي
        كان يضيّع الإعلان للأبد لو وقع الانهيار بين الإكمال والحفظ.
        لو فشل الحفظ نفسه تعود المهمة pending للمحاولة التالية.
        و``claim_due`` يطالب بكل المستحق دفعة واحدة، فخطأ مهمة
        واحدة لا يجب أن يوقف الدفعة: مهمة مسمومة (backend يرفع
        خطأ غير BackendError مثلًا) كانت تتصدر كل محاولة وتمنع
        مؤقتًا سليمًا بعدها من الانطلاق أبدًا. الآن تُعزل كل مهمة:
        الفاشلة تعود pending وحدها، وبقية الدفعة تُعالج، ثم يُرفع
        أول خطأ بعد انتهاء الدفعة حتى لا يمر الفشل بصمت. الاستثناء
        الوحيد: خطأ ``complete`` نفسه يترك مهمته ``firing`` (حالته
        غير مؤكدة؛ الاستعادة عند الإقلاع + مفتاح عدم التكرار
        يغطيانها) لكنه لا يوقف البقية أيضًا.
        """
        if self.scheduler is None:
            return []
        fired = []
        first_error: Exception | None = None
        claimed = self.scheduler.claim_due(now or self._now())
        for job in claimed:
            intent = job["intent"]
            try:
                if job.get("slots_error"):
                    raise ValueError(job["slots_error"])
                slots = dict(job["slots"])
                if intent in ("ac_on", "ac_off"):
                    slots.pop("delay_minutes", None)
                    result = self._single(intent, slots)
                    ok = result.ok
                    announcement = (make_reply(intent, slots) if ok
                                    else self._failure_text(result))
                    detail = result.detail
                elif intent == "set_timer":
                    ok, detail = True, ""
                    announcement = "يا أحمد، المؤقت خلص."
                elif intent in ("reminder", "shopping_reminder"):
                    ok, detail = True, ""
                    items = slots.get("items") or []
                    announcement = ("يا أحمد، بفكّرك تشتري "
                                    + " و".join(map(str, items)) + "."
                                    if items else
                                    "يا أحمد، ده التذكير اللي طلبته.")
                else:
                    # نية محفوظة غير معروفة/تالفة: لا نجاح تذكير وهمي؛
                    # تُعزل كمهام مسمومة وتعود pending مع رفع الخطأ.
                    raise ValueError(f"unknown persisted intent {intent!r}")
                if announce is not None and announcement:
                    announce(announcement,
                             dedupe_key=f"job:{job['id']}")
            except Exception as e:
                if first_error is None:
                    first_error = e
                try:
                    self.scheduler.release_firing(job["id"])
                except BaseException:
                    pass  # تبقى firing؛ recover_firing عند الإقلاع
                continue
            try:
                self.scheduler.complete(job["id"], ok, detail)
            except Exception as e:
                if first_error is None:
                    first_error = e
                continue  # تبقى firing عمدًا؛ انظر docstring
            fired.append({"job_id": job["id"], "intent": intent,
                          "ok": ok, "announcement": announcement})
        if first_error is not None:
            raise first_error
        return fired

    # -- التنفيذ ---------------------------------------------------------
    def execute(self, route_result: dict) -> ExecutionResult:
        intent = route_result.get("intent", "general_question")
        slots = dict(route_result.get("slots") or {})
        if intent in NO_EXECUTION:
            return ExecutionResult("ok", intent, slots, "no execution needed")
        if intent == "compound_light_and_ac":
            return self._compound(route_result, [
                (f"light_{slots.get('light_action', 'on')}", slots),
                (f"ac_{slots.get('ac_action', 'on')}", slots),
            ])
        if intent == "compound_curtains_and_dim":
            return self._compound(route_result, [
                ("curtains_open", slots), ("dim_light", slots),
            ])
        return self._single(intent, slots)

    def _compound(self, route_result, sub_actions) -> ExecutionResult:
        parts = [self._single(i, dict(s)) for i, s in sub_actions]
        if all(p.ok for p in parts):
            status = "ok"
        elif any(p.ok for p in parts):
            status = "partial"
        else:
            status = "failed"
        return ExecutionResult(status, route_result["intent"],
                               dict(route_result.get("slots") or {}),
                               parts=parts)

    def _single(self, intent: str, slots: dict) -> ExecutionResult:
        room = slots.get("room")
        delay = slots.get("delay_minutes")
        try:
            # مؤجل: يُجدول ولا يُنفذ الآن، والرد بصيغة المستقبل أصلًا.
            if intent in ("ac_on", "ac_off") and delay:
                detail = self._record(intent, slots, self.scheduled)
                return ExecutionResult("scheduled", intent, slots, detail)
            if intent == "light_on":
                if isinstance(self.backend, SimulatedHome) and \
                        self.backend.lights.get(room or "default"):
                    return ExecutionResult("already", intent, slots, "light")
                ack = self.backend.set_light(room, True)
            elif intent == "light_off":
                ack = self.backend.set_light(room, False)
            elif intent == "ac_on":
                ack = self.backend.set_ac(True)
            elif intent == "ac_off":
                ack = self.backend.set_ac(False)
            elif intent == "curtains_open":
                ack = self.backend.set_curtains(room, True)
            elif intent == "curtains_close":
                ack = self.backend.set_curtains(room, False)
            elif intent == "dim_light":
                ack = self.backend.dim_light(room, slots.get("brightness_pct"))
            elif intent == "play_music":
                ack = self.backend.play_music(room, slots.get("media"))
            elif intent == "music_off":
                ack = self.backend.stop_music()
            elif intent in ("volume_up", "volume_down"):
                ack = self.backend.adjust_volume(intent == "volume_up")
            elif intent in ("reminder", "shopping_reminder"):
                detail = self._record(intent, slots, self.reminders)
                return ExecutionResult("ok", intent, slots, detail)
            elif intent == "set_timer":
                detail = self._record(intent, slots, self.timers)
                return ExecutionResult("ok", intent, slots, detail)
            else:
                return ExecutionResult("failed", intent, slots,
                                       f"unknown executable intent {intent}")
        except BackendError as e:
            return ExecutionResult("failed", intent, slots, str(e))
        if ack is not True:
            # العقد: True فقط تأكيد. False/None من backend حقيقي رفض
            # أو عدم تأكيد، ولا يجوز تحويله إلى رد نجاح.
            return ExecutionResult(
                "failed", intent, slots,
                f"backend did not confirm {intent}: {ack!r}")
        return ExecutionResult("ok", intent, slots)

    # -- الرد: من النتيجة فقط --------------------------------------------
    def reply(self, route_result: dict,
              result: ExecutionResult | None = None) -> str:
        result = result or self.execute(route_result)
        intent, slots = result.intent, result.slots
        if intent in NO_EXECUTION or result.status in ("ok", "scheduled"):
            # نجاح مؤكد أو جدولة مسجلة: قالب reply.py صادق الآن.
            return make_reply(intent, slots)
        if result.status == "already":
            room = slots.get("room")
            where = f"نور {room}" if room else "النور"
            return f"{where} شغال أصلًا يا أحمد."
        if result.status == "partial":
            done = [make_reply(p.intent, p.slots)
                    for p in result.parts if p.ok]
            failed = [self._failure_text(p) for p in result.parts
                      if not p.ok]
            return " ".join(done + failed)
        return self._failure_text(result)

    def _failure_text(self, result: ExecutionResult) -> str:
        device = {"light_on": "light", "light_off": "light",
                  "dim_light": "light", "ac_on": "ac", "ac_off": "ac",
                  "curtains_open": "curtains", "curtains_close": "curtains",
                  "play_music": "music", "music_off": "music",
                  "volume_up": "volume", "volume_down": "volume",
                  }.get(result.intent)
        name = _DEVICE_AR.get(device, "الجهاز")
        return (f"معلش يا أحمد، حاولت بس {name} ما ردش عليّا، "
                f"فما نفذتش الأمر. جرّب تاني كمان شوية.")

    def handle(self, route_result: dict) -> tuple[ExecutionResult, str]:
        """نفّذ ثم رد: المدخل الوحيد الذي يجب أن يستخدمه الـorchestrator."""
        result = self.execute(route_result)
        return result, self.reply(route_result, result)


def make_reply_for(executor: Executor) -> Callable[[str], str]:
    """ابنِ reply_for(transcript) للـPiOrchestrator بحيث يمر كل أمر على
    التنفيذ قبل الرد. قبل هذا الربط كان الـorchestrator والمحاكاة
    يستخدمان reply_for_route مباشرة، فتقول القوالب «شغّلت» من غير أي
    تنفيذ رغم وجود طبقة التنفيذ -- صدق الرد كان في الوحدة لا في
    المسار الكامل. هذا هو المسار الوحيد المعتمد الآن."""
    from intent_router import route

    def reply_for(transcript: str) -> str:
        return executor.handle(route(transcript))[1]

    return reply_for
