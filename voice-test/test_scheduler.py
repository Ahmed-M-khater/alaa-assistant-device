#!/usr/bin/env python3
"""اختبارات الجدولة الدائمة: لا مهمة تضيع بصمت عند إعادة التشغيل."""
import datetime
import sqlite3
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

    def test_announcement_saved_before_job_completes(self):
        # انهيار بعد حفظ الإعلان وقبل complete: المهمة تعود وتُطلق
        # ثانية بنفس مفتاح عدم التكرار، فلا يضيع الإعلان ولا يتكرر.
        self.sched.schedule("reminder", {}, T0)
        saved = []
        real_complete = self.sched.complete

        def crash_once(job_id, ok, detail=""):
            self.sched.complete = real_complete
            raise RuntimeError("simulated crash before complete")

        self.sched.complete = crash_once
        with self.assertRaises(RuntimeError):
            self.ex.fire_due(T0, announce=lambda text, dedupe_key=None: saved.append((text, dedupe_key)))
        self.assertEqual(len(saved), 1)          # الإعلان حُفظ أولًا
        self.assertEqual(self.sched.pending(), [])  # عالقة firing
        self.assertEqual(self.sched.recover_firing(), 1)  # إعادة إقلاع
        fired = self.ex.fire_due(T0, announce=lambda text, dedupe_key=None: saved.append((text, dedupe_key)))
        self.assertTrue(fired[0]["ok"])
        self.assertEqual(len(saved), 2)          # أُعيد الحفظ بنفس المفتاح
        self.assertEqual(saved[0][1], saved[1][1])  # فيُتجاهل عند الطابور
        self.assertTrue(saved[0][1].startswith("job:"))
        self.assertEqual(self.sched.pending(), [])

    def test_announce_failure_releases_job_for_retry(self):
        # فشل حفظ الإعلان نفسه: المهمة ترجع pending فورًا للمحاولة
        # التالية بدل أن تعلق firing حتى إعادة التشغيل.
        self.sched.schedule("reminder", {}, T0)

        def broken_queue(text, dedupe_key=None):
            raise OSError("announcements.db unavailable")

        with self.assertRaises(OSError):
            self.ex.fire_due(T0, announce=broken_queue)
        self.assertEqual(len(self.sched.pending()), 1)
        saved = []
        fired = self.ex.fire_due(T0, announce=lambda text, dedupe_key=None: saved.append((text, dedupe_key)))
        self.assertTrue(fired[0]["ok"])
        self.assertEqual(len(saved), 1)
        self.assertEqual(self.sched.pending(), [])

    def test_announce_failure_releases_whole_claimed_batch(self):
        # claim_due يطالب بكل المستحق دفعة واحدة: فشل إعلان الأولى
        # كان يحررها وحدها ويترك البقية عالقة firing حتى إعادة
        # التشغيل رغم أنها لم تُعالج أصلًا.
        self.sched.schedule("reminder", {}, T0)
        self.sched.schedule("set_timer", {"duration_minutes": 5}, T0)

        def broken_queue(text, dedupe_key=None):
            raise OSError("announcements.db unavailable")

        with self.assertRaises(OSError):
            self.ex.fire_due(T0, announce=broken_queue)
        self.assertEqual(len(self.sched.pending()), 2)  # لا عالق firing
        self.assertEqual(self.sched.recover_firing(), 0)
        saved = []
        fired = self.ex.fire_due(T0, announce=lambda text, dedupe_key=None: saved.append((text, dedupe_key)))
        self.assertEqual(len(fired), 2)
        self.assertEqual(len(saved), 2)
        self.assertEqual(self.sched.pending(), [])

    def test_poison_job_does_not_block_rest_of_batch(self):
        # مهمة مسمومة تتصدر الدفعة (slots تالفة ترفع TypeError عند
        # صياغة الإعلان): كانت تمنع المؤقت السليم بعدها في كل
        # محاولة، لأن claim_due يعيدها أولًا دائمًا. الآن تُعزل
        # وحدها pending، والمؤقت ينطلق ويُحفظ إعلانه، ثم يُرفع
        # الخطأ بعد الدفعة حتى لا يمر الفشل بصمت.
        self.sched.schedule("reminder", {"items": 123}, T0)
        self.sched.schedule("set_timer", {"duration_minutes": 5}, T0)
        saved = []
        with self.assertRaises(TypeError):
            self.ex.fire_due(T0, announce=lambda text, dedupe_key=None: saved.append(text))
        self.assertEqual(saved, ["يا أحمد، المؤقت خلص."])
        pending = self.sched.pending()
        self.assertEqual([j["intent"] for j in pending], ["reminder"])
        self.assertEqual(self.sched.recover_firing(), 0)

    def test_corrupt_slots_row_does_not_strand_batch(self):
        # فساد فعلي في عمود slots (لا مجرد قيمة غريبة داخله):
        # claim_due كان يعلّم الدفعة firing ويلتزم، ثم يرفع
        # JSONDecodeError أثناء تحويل الصفوف، فيعلق المؤقت السليم
        # مع المسموم حتى إعادة التشغيل ويتكرر الحجب للأبد.
        bad = self.sched.schedule("reminder", {}, T0)
        self.sched.schedule("set_timer", {"duration_minutes": 5}, T0)
        con = sqlite3.connect(self.path)
        con.execute("UPDATE jobs SET slots='not-json' WHERE id=?", (bad,))
        con.commit()
        con.close()
        saved = []
        with self.assertRaises(ValueError):
            self.ex.fire_due(T0, announce=lambda text, dedupe_key=None: saved.append(text))
        self.assertEqual(saved, ["يا أحمد، المؤقت خلص."])
        pending = self.sched.pending()  # لا ترفع هي الأخرى
        self.assertEqual([j["id"] for j in pending], [bad])
        self.assertIn("corrupt slots", pending[0]["slots_error"])
        self.assertEqual(self.sched.recover_firing(), 0)

    def test_unknown_persisted_intent_is_not_reminder_success(self):
        bad = self.sched.schedule("corrupt_intent_xyz", {}, T0)
        saved = []
        with self.assertRaises(ValueError):
            self.ex.fire_due(
                T0, announce=lambda text, dedupe_key=None: saved.append(text))
        self.assertEqual(saved, [])  # لا إعلان تذكير وهمي
        self.assertEqual([j["id"] for j in self.sched.pending()], [bad])


if __name__ == "__main__":
    unittest.main(verbosity=2)
