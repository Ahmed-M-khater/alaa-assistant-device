#!/usr/bin/env python3
"""اختبارات الجدولة الدائمة: لا مهمة تضيع بصمت عند إعادة التشغيل."""
import datetime
import os
import tempfile
import unittest

from executor import Executor, SimulatedHome
from intent_router import route
from scheduler import PersistentScheduler

TZ = datetime.timezone(datetime.timedelta(hours=3))  # Asia/Riyadh
T0 = datetime.datetime(2026, 12, 13, 18, 0, tzinfo=TZ)


class TestPersistentScheduler(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "jobs.sqlite3")
        self.sched = PersistentScheduler(self.path)

    def tearDown(self):
        self.sched.close()

    def reopen(self):
        self.sched.close()
        self.sched = PersistentScheduler(self.path)

    def test_job_survives_restart_and_fires_once(self):
        self.sched.schedule("ac_off", {"delay_minutes": 30},
                            T0 + datetime.timedelta(minutes=30))
        self.reopen()  # إعادة تشغيل الـPi
        self.assertEqual(self.sched.claim_due(T0), [])  # لم يستحق بعد
        due = self.sched.claim_due(T0 + datetime.timedelta(minutes=31))
        self.assertEqual([j["intent"] for j in due], ["ac_off"])
        # مطالبة ثانية لا تكرر الإطلاق
        self.assertEqual(
            self.sched.claim_due(T0 + datetime.timedelta(hours=2)), [])

    def test_overdue_during_power_off_is_not_lost(self):
        self.sched.schedule("reminder", {}, T0)
        self.reopen()
        due = self.sched.claim_due(T0 + datetime.timedelta(days=1))
        self.assertEqual(len(due), 1)  # متأخرة، لا ضائعة

    def test_cancel_and_unscheduled(self):
        j1 = self.sched.schedule("reminder", {}, T0)
        self.sched.schedule("shopping_reminder", {"items": ["لبن"]}, None)
        self.assertTrue(self.sched.cancel(j1))
        self.assertFalse(self.sched.cancel(j1))
        self.assertEqual(self.sched.claim_due(
            T0 + datetime.timedelta(days=7)), [])  # بلا وقت: لا إطلاق
        pending = self.sched.pending()
        self.assertEqual([p["intent"] for p in pending],
                         ["shopping_reminder"])  # لكنها محفوظة

    def test_crash_during_firing_recovers(self):
        self.sched.schedule("ac_off", {}, T0)
        self.assertEqual(len(self.sched.claim_due(T0)), 1)
        self.reopen()  # انهيار قبل complete
        self.assertEqual(self.sched.recover_firing(), 1)
        self.assertEqual(len(self.sched.claim_due(T0)), 1)


class TestExecutorWithScheduler(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "jobs.sqlite3")
        self.home = SimulatedHome()
        self.home.ac_on = True
        self.sched = PersistentScheduler(self.path)
        self.ex = Executor(self.home, scheduler=self.sched,
                           now_fn=lambda: T0)

    def tearDown(self):
        self.sched.close()

    def test_delayed_ac_persisted_then_fires(self):
        result, reply = self.ex.handle(route("اطفي التكييف بعد نص ساعة"))
        self.assertEqual(result.status, "scheduled")
        self.assertTrue(result.detail.startswith("job:"))
        self.assertTrue(self.home.ac_on)
        self.assertEqual(self.ex.fire_due(T0), [])
        fired = self.ex.fire_due(T0 + datetime.timedelta(minutes=30))
        self.assertEqual(len(fired), 1)
        self.assertTrue(fired[0]["ok"])
        self.assertFalse(self.home.ac_on)  # نُفذ فعلًا عند الاستحقاق
        self.assertIn("طفيت التكييف", fired[0]["announcement"])

    def test_reminder_tomorrow_7am_due_time(self):
        self.ex.handle(route("فكريني بكرة الساعة سبعة الصبح"))
        [job] = self.sched.pending()
        self.assertEqual(job["due_at"].astimezone(TZ),
                         datetime.datetime(2026, 12, 14, 7, 0, tzinfo=TZ))
        fired = self.ex.fire_due(job["due_at"])
        self.assertIn("التذكير", fired[0]["announcement"])

    def test_timer_fires_with_announcement(self):
        self.ex.handle(route("ظبطي مؤقت عشر دقايق"))
        fired = self.ex.fire_due(T0 + datetime.timedelta(minutes=10))
        self.assertEqual(fired[0]["announcement"], "يا أحمد، المؤقت خلص.")

    def test_device_failure_at_fire_time_is_honest(self):
        self.ex.handle(route("اطفي التكييف بعد نص ساعة"))
        self.home.fail_next = {"ac"}
        fired = self.ex.fire_due(T0 + datetime.timedelta(minutes=30))
        self.assertFalse(fired[0]["ok"])
        self.assertTrue(self.home.ac_on)  # لم يُطفأ
        self.assertIn("ما ردش", fired[0]["announcement"])
        self.assertNotIn("طفيت", fired[0]["announcement"])
        self.assertEqual(self.sched.pending(), [])  # سُجلت failed لا pending


if __name__ == "__main__":
    unittest.main(verbosity=2)
