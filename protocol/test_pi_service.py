#!/usr/bin/env python3
"""Tests for pi_service: python3 -m unittest test_pi_service -v"""
import datetime
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pi_service import build_service

TZ = datetime.timezone(datetime.timedelta(hours=3))
NOW = datetime.datetime(2026, 12, 16, 9, 0, tzinfo=TZ)


def fake_tts(text: str) -> bytes:
    return b"\x01\x00" * (2400 * max(len(text), 1))


def build(state_dir, transcript="اطفي التكييف بعد نص ساعة"):
    return build_service(
        state_dir,
        transcribe=lambda pcm, sr: transcript,
        synthesize=fake_tts,
        now_fn=lambda: NOW)


class PiServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "state"  # لا يوجد بعد عمدًا

    def tearDown(self):
        self.tmp.cleanup()

    def hello(self, svc, seq=0):
        return svc.on_control(
            {"type": "hello", "seq": seq, "protocol_version": 1,
             "device_id": "esp32s3-main", "muted": False}, 0)

    def test_build_creates_persistent_state_and_flags_simulation(self):
        with build(self.state) as svc:
            self.assertTrue(svc.jobs_db_path.exists())
            self.assertTrue(svc.announcements_db_path.exists())
            self.assertTrue(svc.backend_is_simulated)
            self.assertIsNotNone(svc.executor.scheduler)

    def test_scheduled_job_survives_service_restart_and_fires(self):
        # خدمة أولى: أمر مؤجل عبر المسار الكامل (راوتر -> تنفيذ -> جدولة)
        with build(self.state) as svc:
            svc.executor.backend.ac_on = True
            self.hello(svc)
            svc.on_control({"type": "wake", "seq": 1, "session_id": 100}, 100)
            from device_protocol import (KIND_UPLINK_AUDIO,
                                         UPLINK_FRAME_BYTES, AudioFrame)
            svc.on_audio(AudioFrame(KIND_UPLINK_AUDIO, 0, 100, 100,
                                    b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
            turn = svc.on_control(
                {"type": "end_of_speech", "seq": 2, "session_id": 100}, 900)
            # المعالجة غير متزامنة افتراضيًا: الرد يصل عبر poll
            self.assertIsNone(turn.reply_text)
            import time
            for _ in range(100):
                turn = svc.poll(950, now=NOW)
                if turn.reply_text:
                    break
                time.sleep(0.01)
            self.assertIn("هطفي", turn.reply_text)
            self.assertIn("asr", turn.timings_ms)
            self.assertTrue(svc.executor.backend.ac_on)  # لم يُنفذ بعد
        # إعادة تشغيل: نفس مجلد الحالة، backend جديد -- المهمة ما زالت هناك
        with build(self.state) as svc:
            svc.executor.backend.ac_on = True
            self.assertEqual(len(svc.executor.scheduler.pending()), 1)
            self.hello(svc)
            turn = svc.poll(1000, now=NOW + datetime.timedelta(minutes=31))
            self.assertFalse(svc.executor.backend.ac_on)  # نُفذ فعلًا
            self.assertTrue(turn.announcements)           # وأُعلن صوتيًا
            self.assertTrue(turn.audio)

    def test_job_stuck_firing_by_crash_recovers_and_fires(self):
        # خدمة أولى: مهمة مستحقة طُلبت (firing) ثم «انهيار» قبل إكمالها
        with build(self.state) as svc:
            svc.executor.scheduler.schedule(
                "ac_off", {}, NOW - datetime.timedelta(minutes=1))
            claimed = svc.executor.scheduler.claim_due(NOW)
            self.assertEqual(len(claimed), 1)
            self.assertEqual(svc.executor.scheduler.pending(), [])
        # إعادة بناء الخدمة تستعيدها pending وتنطلق في أول poll
        with build(self.state) as svc:
            self.assertEqual(svc.recovered_jobs, 1)
            svc.executor.backend.ac_on = True
            self.hello(svc)
            turn = svc.poll(1000, now=NOW)
            self.assertFalse(svc.executor.backend.ac_on)
            self.assertTrue(turn.announcements)

    def test_poison_job_error_rides_turn_and_timer_still_speaks(self):
        # مهمة تالفة slots قبل مؤقت سليم: خطأ fire_due كان يهرب من
        # poll فيضيع إعلان المؤقت (يُعلَّم speaking وصوته لا يصل
        # والجلسة تعلق SPEAKING). الآن الخطأ يرجع في Turn.error
        # والمؤقت يُنطق في نفس الخطوة.
        import sqlite3
        with build(self.state) as svc:
            self.hello(svc)
            sched = svc.executor.scheduler
            bad = sched.schedule(
                "reminder", {}, NOW - datetime.timedelta(minutes=2))
            sched.schedule(
                "set_timer", {}, NOW - datetime.timedelta(minutes=1))
            con = sqlite3.connect(str(svc.jobs_db_path))
            con.execute("UPDATE jobs SET slots='{bad' WHERE id=?", (bad,))
            con.commit(); con.close()
            turn = svc.poll(1000, now=NOW)
            self.assertIsInstance(turn.error, ValueError)
            self.assertIn("corrupt slots", str(turn.error))
            self.assertEqual(turn.announcements, ["يا أحمد، المؤقت خلص."])
            self.assertTrue(turn.audio)
            pending = sched.pending()
            self.assertEqual([j["id"] for j in pending], [bad])
            self.assertIn("corrupt slots", pending[0]["slots_error"])

    def test_queued_announcement_survives_restart(self):
        with build(self.state) as svc:
            # الجهاز offline قبل hello: الإعلان يُطابَق ولا يُنطق
            turn = svc.orchestrator.announce("فكّرك باجتماع الشغل", 0)
            self.assertEqual(turn.announcements, [])
            self.assertEqual(svc.orchestrator.pending_announcements, 1)
        with build(self.state) as svc:
            self.assertEqual(svc.orchestrator.pending_announcements, 1)
            turn = self.hello(svc)  # أول idle بعد الإقلاع ينطقه
            self.assertEqual(turn.announcements, ["فكّرك باجتماع الشغل"])
            self.assertTrue(turn.audio)


if __name__ == "__main__":
    unittest.main()
