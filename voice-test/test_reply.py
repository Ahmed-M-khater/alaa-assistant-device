#!/usr/bin/env python3
"""اختبارات وحدة لنصوص الرد المصرية (reply.py) — كل intent + slots ناقصة.

التشغيل: .venv/bin/python test_reply.py   أو   python3 -m unittest test_reply
"""
import unittest

from reply import make_reply, reply_for_route


class TestReplies(unittest.TestCase):
    def test_light_on_with_room(self):
        self.assertEqual(make_reply("light_on", {"room": "الصالة"}),
                         "تمام يا أحمد، شغّلت نور الصالة.")

    def test_light_on_missing_room(self):
        self.assertEqual(make_reply("light_on", {}),
                         "تمام يا أحمد، شغّلت النور.")

    def test_light_off_with_room(self):
        self.assertEqual(make_reply("light_off", {"room": "المكتب"}),
                         "حاضر، طفيت نور المكتب.")

    def test_light_off_missing_slots(self):
        self.assertEqual(make_reply("light_off"), "حاضر، طفيت النور.")

    def test_ac_off_with_delay(self):
        self.assertEqual(make_reply("ac_off", {"delay_minutes": 30}),
                         "حاضر، هطفي التكييف بعد نص ساعة.")

    def test_ac_off_other_delay(self):
        self.assertIn("عشر دقايق",
                      make_reply("ac_off", {"delay_minutes": 10}))

    def test_ac_off_no_delay(self):
        self.assertEqual(make_reply("ac_off", {}), "حاضر، طفيت التكييف.")

    def test_reminder_full_slots(self):
        self.assertEqual(
            make_reply("reminder", {"when_day": "بكرة", "when_hour": 7,
                                    "when_period": "الصبح"}),
            "تمام، هفكّرك بكرة الساعة سبعة الصبح.")

    def test_reminder_missing_slots(self):
        self.assertEqual(make_reply("reminder", {}), "تمام، هفكّرك.")

    def test_shopping_reminder_items(self):
        self.assertEqual(
            make_reply("shopping_reminder",
                       {"items": ["حليب", "خبز", "قهوة"]}),
            "تمام، هفكّرك تشتري حليب, خبز وقهوة.")

    def test_shopping_reminder_empty(self):
        self.assertEqual(make_reply("shopping_reminder", {"items": []}),
                         "تمام، هفكّرك بالمشتريات.")

    def test_weather_no_fabrication(self):
        reply = make_reply("weather", {"city": "الرياض"})
        self.assertIn("لسه ما ربطتش خدمة الطقس", reply)
        self.assertIn("الرياض", reply)
        self.assertNotIn("درجة", reply)

    def test_weather_missing_city(self):
        self.assertIn("خدمة الطقس", make_reply("weather", {}))

    def test_play_music_full(self):
        self.assertEqual(
            make_reply("play_music", {"room": "أوضة النوم", "mood": "هادية"}),
            "حاضر، شغّلت موسيقى هادية في أوضة النوم.")

    def test_play_music_missing_slots(self):
        self.assertEqual(make_reply("play_music", {}),
                         "حاضر، شغّلت الموسيقى.")

    def test_set_timer(self):
        self.assertEqual(make_reply("set_timer", {"duration_minutes": 10}),
                         "تمام، ظبطت مؤقت عشر دقايق.")

    def test_set_timer_missing_duration(self):
        self.assertEqual(make_reply("set_timer", {}), "تمام، ظبطت المؤقت.")

    def test_prayer_time_no_fabrication(self):
        reply = make_reply("prayer_time", {"prayer": "المغرب"})
        self.assertIn("لسه ما ربطتش مواقيت الصلاة", reply)
        self.assertIn("المغرب", reply)

    def test_news_summary_no_fabrication(self):
        self.assertIn("لسه ما ربطتش مصادر الأخبار",
                      make_reply("news_summary", {}))

    def test_compound_curtains_and_dim(self):
        self.assertEqual(
            make_reply("compound_curtains_and_dim",
                       {"room": "المكتب", "brightness_pct": 50}),
            "تمام، فتحت الستائر وخفّضت إضاءة المكتب لخمسين في المية.")

    def test_compound_missing_pct(self):
        self.assertEqual(make_reply("compound_curtains_and_dim", {}),
                         "تمام، فتحت الستائر وخفّضت إضاءة المكتب.")

    def test_ac_on(self):
        self.assertEqual(make_reply("ac_on", {}), "حاضر، شغّلت التكييف.")
        self.assertIn("بعد نص ساعة",
                      make_reply("ac_on", {"delay_minutes": 30}))

    def test_music_and_volume(self):
        self.assertEqual(make_reply("music_off", {}), "حاضر، قفلت الموسيقى.")
        self.assertEqual(make_reply("volume_up", {}), "تمام، عليّت الصوت.")
        self.assertEqual(make_reply("volume_down", {}), "تمام، وطّيت الصوت.")

    def test_curtains_and_dim(self):
        self.assertEqual(make_reply("curtains_open", {}),
                         "تمام، فتحت الستائر.")
        self.assertEqual(make_reply("curtains_close", {"room": "الصالة"}),
                         "حاضر، قفلت ستائر الصالة.")
        self.assertIn("لخمسين في المية", make_reply(
            "dim_light", {"room": "أوضة النوم", "brightness_pct": 50}))

    def test_compound_light_and_ac(self):
        self.assertEqual(
            make_reply("compound_light_and_ac",
                       {"light_action": "on", "ac_action": "off"}),
            "تمام يا أحمد، شغّلت النور وطفيت التكييف.")

    def test_negated_executes_nothing(self):
        self.assertEqual(make_reply("negated", {}), "تمام، مش هنفّذ حاجة.")

    def test_time_query_local_clock(self):
        self.assertTrue(make_reply("time_query", {}).startswith("الساعة "))

    def test_reminder_relative_delay(self):
        self.assertEqual(make_reply("reminder", {"delay_minutes": 60}),
                         "تمام، هفكّرك بعد ساعة.")

    def test_play_quran_named(self):
        self.assertEqual(
            make_reply("play_music", {"room": "الصالة", "media": "قرآن"}),
            "حاضر، شغّلت قرآن في الصالة.")

    def test_stop(self):
        self.assertEqual(make_reply("stop", {}), "حاضر، وقّفت.")

    def test_general_question_fallback(self):
        reply = make_reply("general_question", {})
        self.assertIn("بره الأوامر", reply)
        self.assertNotIn("طوكيو", reply)

    def test_unknown_intent_fallback(self):
        self.assertIn("بره الأوامر", make_reply("nonsense_intent", {}))

    def test_reply_for_route(self):
        routed = {"intent": "light_on", "slots": {"room": "الصالة"}}
        self.assertEqual(reply_for_route(routed),
                         "تمام يا أحمد، شغّلت نور الصالة.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
