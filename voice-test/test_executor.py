#!/usr/bin/env python3
"""اختبارات صدق طبقة التنفيذ: لا «شغّلت» بلا تنفيذ مؤكد."""
import unittest

from executor import Executor, SimulatedHome
from intent_router import route


class TestExecutor(unittest.TestCase):
    def setUp(self):
        self.home = SimulatedHome()
        self.ex = Executor(self.home)

    def test_success_reply_after_real_state_change(self):
        result, reply = self.ex.handle(route("يا آلاء شغلي نور الصالة"))
        self.assertEqual(result.status, "ok")
        self.assertTrue(self.home.lights["الصالة"])
        self.assertIn("شغّلت نور الصالة", reply)

    def test_failure_never_claims_success(self):
        self.home.fail_next = {"light"}
        result, reply = self.ex.handle(route("شغلي نور الصالة"))
        self.assertEqual(result.status, "failed")
        self.assertFalse(self.home.lights.get("الصالة", False))
        self.assertNotIn("شغّلت", reply)
        self.assertIn("ما ردش", reply)

    def test_already_on_is_said_as_is(self):
        self.ex.handle(route("شغلي نور الصالة"))
        result, reply = self.ex.handle(route("شغلي نور الصالة"))
        self.assertEqual(result.status, "already")
        self.assertIn("شغال أصلًا", reply)

    def test_delayed_ac_is_scheduled_not_executed(self):
        self.home.ac_on = True
        result, reply = self.ex.handle(route("اطفي التكييف بعد نص ساعة"))
        self.assertEqual(result.status, "scheduled")
        self.assertTrue(self.home.ac_on)  # لم يُطفأ الآن
        self.assertEqual(len(self.ex.scheduled), 1)
        self.assertIn("هطفي", reply)  # مستقبل، لا ماضٍ

    def test_compound_partial_failure_is_honest(self):
        self.home.fail_next = {"ac"}
        result, reply = self.ex.handle(
            route("شغلي النور واطفي التكييف"))
        self.assertEqual(result.status, "partial")
        self.assertTrue(any(self.home.lights.values()))
        self.assertIn("شغّلت النور", reply)
        self.assertIn("ما ردش", reply)
        self.assertNotIn("طفيت التكييف", reply)

    def test_reminder_and_timer_are_recorded(self):
        r1, _ = self.ex.handle(route("فكريني بكرة الساعة سبعة الصبح"))
        r2, _ = self.ex.handle(route("ظبطي مؤقت عشر دقايق"))
        self.assertEqual((r1.status, r2.status), ("ok", "ok"))
        self.assertEqual(len(self.ex.reminders), 1)
        self.assertEqual(len(self.ex.timers), 1)

    def test_no_execution_intents_pass_through(self):
        for text in ("ايه اخبار الطقس في الرياض النهاردة",
                     "ما هي عاصمة اليابان"):
            result, reply = self.ex.handle(route(text))
            self.assertEqual(result.status, "ok")
            self.assertIn("معلش", reply)  # اعتذار صريح، لا اختلاق

    def test_backend_false_is_failure_not_success(self):
        class FalseHome(SimulatedHome):
            def set_light(self, room, on):
                return False
        ex = Executor(FalseHome())
        result, reply = ex.handle(route("شغل النور"))
        self.assertEqual(result.status, "failed")
        self.assertNotIn("شغّلت", reply)
        self.assertIn("ما ردش", reply)

    def test_negated_executes_nothing(self):
        result, _ = self.ex.handle(route("ما تشغليش النور"))
        self.assertEqual(result.intent, "negated")
        self.assertEqual(self.home.lights, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
