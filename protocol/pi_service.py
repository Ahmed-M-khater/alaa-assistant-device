#!/usr/bin/env python3
"""نقطة تجميع خدمة الـPi (composition root): المكان الوحيد الذي تُبنى فيه
المكونات الحقيقية معًا، حتى لا تعتمد الديمومة على أن يتذكّر من يشغّل
الخدمة تمرير مسارات SQLite يدويًا.

الحدّ الذي تغلقه هذه الوحدة (موثق في ORCHESTRATOR_AR.md): الجدولة
الدائمة وطابور الإعلانات الدائم موجودان، لكن كلًا منهما اختياري
بمسار؛ لو نسيت حلقة الخدمة تمرير المسار رجع النظام بصمت للذاكرة
وضاعت التذكيرات عند إعادة التشغيل. هنا لا يوجد خيار ذاكرة أصلًا:
``build_service`` ينشئ مجلد حالة واحدًا ويمرر دائمًا
``jobs.db`` للجدولة و``announcements.db`` لطابور الإعلانات.

ما لا تفعله هذه الوحدة عمدًا:
- لا تختار وسيلة النقل (WebSocket مباشر مقابل Wyoming/Home Assistant
  قرار أحمد المفتوح)؛ تستقبل رسائل تحكم مفكوكة وإطارات صوت وترجع
  ``Turn`` كما يفعل الـorchestrator.
- لا تبني ASR/TTS بنفسها؛ ``transcribe`` و``synthesize`` محقونان
  (faster-whisper وtiny-voca على الـPi، بدائل خفيفة في الاختبارات).
- الـbackend الافتراضي ``SimulatedHome`` ومُعلَّم صراحة في
  ``backend_is_simulated`` حتى لا يُقرأ نجاح المحاكاة كتحكم حقيقي.
"""
from __future__ import annotations

import datetime
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "voice-test"))

from device_protocol import AudioFrame  # noqa: E402
from executor import Executor, SimulatedHome, make_reply_for  # noqa: E402
from pi_orchestrator import PiOrchestrator, Turn  # noqa: E402
from scheduler import PersistentScheduler  # noqa: E402


@dataclass
class PiService:
    """خدمة مجمّعة جاهزة: orchestrator + executor + جدولة دائمة."""

    orchestrator: PiOrchestrator
    executor: Executor
    state_dir: Path
    backend_is_simulated: bool
    # مهام كانت عالقة في firing من تشغيل سابق (انهيار أثناء الإطلاق)
    # وأعيدت pending عند بناء الخدمة لتنطلق في أول poll.
    recovered_jobs: int = 0

    @property
    def jobs_db_path(self) -> Path:
        return self.state_dir / "jobs.db"

    @property
    def announcements_db_path(self) -> Path:
        return self.state_dir / "announcements.db"

    def on_control(self, msg: dict, now_ms: int) -> Turn:
        return self.orchestrator.on_control(msg, now_ms)

    def on_audio(self, frame: AudioFrame) -> Turn:
        return self.orchestrator.on_audio(frame)

    def poll(self, now_ms: int,
             now: datetime.datetime | None = None) -> Turn:
        """خطوة حلقة الخدمة الدورية (تُستدعى كل ثانية مثلًا):
        مهلات الجلسة أولًا، ثم إطلاق المهام المستحقة وإعلانها.
        الدمج آمن لأن الإعلان يُنطق من idle فقط، فلا ينتج المساران
        صوتًا في الخطوة نفسها."""
        tick = self.orchestrator.tick(now_ms)
        due = self.orchestrator.poll_due(self.executor, now_ms, now=now)
        return Turn(
            control=tick.control + due.control,
            audio=tick.audio + due.audio,
            transcript=tick.transcript,
            reply_text=tick.reply_text,
            announcements=tick.announcements + due.announcements,
            error=due.error,
            timings_ms={**tick.timings_ms, **due.timings_ms})

    def close(self) -> None:
        self.orchestrator.close()
        scheduler = self.executor.scheduler
        if scheduler is not None and hasattr(scheduler, "close"):
            scheduler.close()

    def __enter__(self) -> "PiService":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def build_service(
        state_dir: str | Path,
        transcribe: Callable[[bytes, int], str],
        synthesize: Callable[[str], bytes],
        backend=None,
        now_fn: Callable[[], datetime.datetime] | None = None,
        async_processing: bool = True,
) -> PiService:
    """ابنِ الخدمة كاملة بحالة دائمة تحت ``state_dir``.

    لا يوجد مسار «في الذاكرة» هنا: الجدولة وطابور الإعلانات دائمًا
    على القرص، فإعادة تشغيل الـPi لا تضيّع مهمة ولا إعلانًا منتظرًا.
    المعالجة غير متزامنة افتراضيًا (خيط عامل واحد): رد end_of_speech
    يصل في poll() التالية بعد انتهاء ASR/الرد/TTS، ورسائل الكتم
    والمقاطعة تبقى قابلة للاستقبال أثناءها.
    """
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    scheduler = PersistentScheduler(str(state / "jobs.db"))
    # انهيار أثناء إطلاق مهمة يتركها firing؛ من دون هذه الاستعادة
    # لا يطالب بها claim_due أبدًا فتضيع بصمت رغم بقائها على القرص.
    recovered = scheduler.recover_firing()
    executor = Executor(backend if backend is not None else SimulatedHome(),
                        scheduler=scheduler, now_fn=now_fn)
    orchestrator = PiOrchestrator(
        transcribe=transcribe,
        reply_for=make_reply_for(executor),
        synthesize=synthesize,
        announcement_db_path=str(state / "announcements.db"),
        async_processing=async_processing)
    return PiService(orchestrator=orchestrator, executor=executor,
                     state_dir=state,
                     backend_is_simulated=backend is None,
                     recovered_jobs=recovered)
