#!/usr/bin/env python3
"""Tests for pi_orchestrator: python3 -m unittest test_pi_orchestrator -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "voice-test"))

from device_protocol import (DOWNLINK_FRAME_BYTES, KIND_DOWNLINK_AUDIO,
                             KIND_UPLINK_AUDIO, UPLINK_FRAME_BYTES, AudioFrame,
                             State)
from pi_orchestrator import PiOrchestrator


def fake_tts(text: str) -> bytes:
    # 100ms of PCM16 per character at 24kHz -> exercises multi-frame chunking
    return b"\x01\x00" * (2400 * max(len(text), 1))


class OrchestratorTest(unittest.TestCase):
    def setUp(self):
        self.heard = []
        self.orch = PiOrchestrator(
            transcribe=lambda pcm, sr: self.heard.append((len(pcm), sr))
            or "شغل نور الصالة",
            reply_for=lambda t: "تمام يا أحمد، شغّلت نور الصالة.",
            synthesize=fake_tts)
        self.seq = 0

    def ctl(self, msg, now):
        msg = {**msg, "seq": self.seq}
        self.seq += 1
        return self.orch.on_control(msg, now)

    def hello_wake(self, session_id=100):
        self.ctl({"type": "hello", "protocol_version": 1,
                  "device_id": "esp32s3-main", "muted": False}, 0)
        self.ctl({"type": "wake", "session_id": session_id}, 100)

    def speak(self, session_id=100, frames=3):
        for i in range(frames):
            turn = self.orch.on_audio(AudioFrame(
                KIND_UPLINK_AUDIO, i, session_id, i * 20,
                b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
            self.assertIsNone(turn.dropped_audio_reason)

    def test_full_turn_wake_to_downlink_frames(self):
        self.hello_wake()
        self.speak(frames=3)
        turn = self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertEqual(self.heard, [(3 * UPLINK_FRAME_BYTES, 16_000)])
        self.assertEqual(turn.transcript, "شغل نور الصالة")
        self.assertIn("الصالة", turn.reply_text)
        self.assertEqual(self.orch.session.state, State.SPEAKING)
        self.assertTrue(any(m["type"] == "tts_start" for m in turn.control))
        decoded = [AudioFrame.decode(b) for b in turn.audio]
        self.assertTrue(all(f.kind == KIND_DOWNLINK_AUDIO
                            and f.session_id == 100 for f in decoded))
        self.assertTrue(all(len(f.payload) <= DOWNLINK_FRAME_BYTES
                            for f in decoded))
        self.assertEqual([f.seq for f in decoded],
                         list(range(len(decoded))))
        # device reports playback finished -> clean idle
        self.ctl({"type": "tts_done", "session_id": 100}, 3000)
        self.assertEqual(self.orch.session.state, State.IDLE)

    def test_muted_audio_never_buffered_or_transcribed(self):
        self.hello_wake()
        self.speak(frames=2)
        self.ctl({"type": "mute"}, 500)
        self.assertEqual(self.orch.buffered_uplink_bytes, 0)
        turn = self.orch.on_audio(AudioFrame(
            KIND_UPLINK_AUDIO, 2, 100, 40,
            b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
        self.assertIsNotNone(turn.dropped_audio_reason)
        self.assertEqual(self.heard, [])

    def test_barge_in_discards_buffer_and_old_session_audio(self):
        self.hello_wake()
        self.speak(frames=2)
        self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertEqual(self.orch.session.state, State.SPEAKING)
        turn = self.ctl({"type": "wake", "session_id": 101}, 1500)
        self.assertEqual(turn.control[0]["type"], "cancel_tts")
        stale = self.orch.on_audio(AudioFrame(
            KIND_UPLINK_AUDIO, 0, 100, 0,
            b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
        self.assertIsNotNone(stale.dropped_audio_reason)
        self.assertEqual(self.orch.buffered_uplink_bytes, 0)

    def test_empty_transcript_ends_idle_without_reply(self):
        self.orch._transcribe = lambda pcm, sr: "  "
        self.hello_wake()
        self.speak(frames=1)
        turn = self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertEqual(turn.audio, [])
        self.assertEqual(self.orch.session.state, State.IDLE)
        self.assertTrue(any(m.get("reason") == "empty_transcript"
                            for m in turn.control))

    def test_no_audio_ends_idle(self):
        self.hello_wake()
        turn = self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertEqual(turn.audio, [])
        self.assertEqual(self.orch.session.state, State.IDLE)
        self.assertEqual(self.heard, [])

    def test_pipeline_crash_goes_to_error_not_wedged(self):
        def boom(pcm, sr):
            raise RuntimeError("whisper died")
        self.orch._transcribe = boom
        self.hello_wake()
        self.speak(frames=1)
        turn = self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertEqual(turn.audio, [])
        self.assertEqual(self.orch.session.state, State.ERROR)
        self.assertIsInstance(self.orch.last_error, RuntimeError)
        # detail never leaks to the device
        self.assertNotIn("whisper died", str(turn.control))

    def test_real_router_and_executor_wired_in(self):
        # The reply must pass through execution: a light that does not
        # answer must not produce "شغّلت" anywhere in the full path.
        from executor import Executor, SimulatedHome, make_reply_for
        home = SimulatedHome(fail_next={"light"})
        self.orch._reply_for = make_reply_for(Executor(home))
        self.hello_wake()
        self.speak(frames=2)
        turn = self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertIn("ما ردش", turn.reply_text)
        self.assertNotIn("شغّلت", turn.reply_text)
        self.assertTrue(turn.audio)
        self.assertEqual(home.lights, {})

    def test_announcement_speaks_from_idle_and_ends_idle(self):
        self.ctl({"type": "hello", "protocol_version": 1,
                  "device_id": "esp32s3-main", "muted": False}, 0)
        turn = self.orch.announce("يا أحمد، المؤقت خلص.", 1000)
        self.assertEqual(turn.announcements, ["يا أحمد، المؤقت خلص."])
        start = [m for m in turn.control if m["type"] == "tts_start"]
        self.assertTrue(start and start[0]["announcement"])
        sid = start[0]["session_id"]
        self.assertTrue(all(AudioFrame.decode(b).session_id == sid
                            for b in turn.audio))
        self.assertEqual(self.orch.session.state, State.SPEAKING)
        self.ctl({"type": "tts_done", "session_id": sid}, 3000)
        self.assertEqual(self.orch.session.state, State.IDLE)

    def test_announcement_queues_while_muted_then_flushes_on_unmute(self):
        self.ctl({"type": "hello", "protocol_version": 1,
                  "device_id": "esp32s3-main", "muted": True}, 0)
        turn = self.orch.announce("يا أحمد، ده التذكير اللي طلبته.", 1000)
        self.assertEqual(turn.audio, [])
        self.assertEqual(self.orch.pending_announcements, 1)
        turn = self.ctl({"type": "unmute"}, 2000)
        self.assertEqual(turn.announcements,
                         ["يا أحمد، ده التذكير اللي طلبته."])
        self.assertTrue(turn.audio)
        self.assertEqual(self.orch.pending_announcements, 0)


    def _persistent_orch(self, db):
        return PiOrchestrator(
            transcribe=lambda pcm, sr: "", reply_for=lambda t: "",
            synthesize=fake_tts, announcement_db_path=db)

    def test_queued_announcement_survives_restart(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            db = f"{d}/ann.db"
            orch = self._persistent_orch(db)
            orch.on_control({"type": "hello", "protocol_version": 1,
                             "device_id": "esp32s3-main", "muted": True,
                             "seq": 0}, 0)
            orch.announce("يا أحمد، ده التذكير اللي طلبته.", 1000)
            self.assertEqual(orch.pending_announcements, 1)
            orch.close()  # Pi restart while muted
            orch2 = self._persistent_orch(db)
            self.assertEqual(orch2.pending_announcements, 1)
            turn = orch2.on_control(
                {"type": "hello", "protocol_version": 1,
                 "device_id": "esp32s3-main", "muted": False, "seq": 0},
                2000)
            self.assertEqual(turn.announcements,
                             ["يا أحمد، ده التذكير اللي طلبته."])
            sid = [m for m in turn.control
                   if m["type"] == "tts_start"][0]["session_id"]
            orch2.on_control({"type": "tts_done", "session_id": sid,
                              "seq": 1}, 4000)
            orch2.close()
            orch3 = self._persistent_orch(db)  # done means gone
            self.assertEqual(orch3.pending_announcements, 0)
            orch3.close()

    def test_crash_mid_announcement_replays_it(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            db = f"{d}/ann.db"
            orch = self._persistent_orch(db)
            orch.on_control({"type": "hello", "protocol_version": 1,
                             "device_id": "esp32s3-main", "muted": False,
                             "seq": 0}, 0)
            turn = orch.announce("يا أحمد، المؤقت خلص.", 1000)
            self.assertEqual(len(turn.announcements), 1)
            orch.close()  # crash before tts_done
            orch2 = self._persistent_orch(db)
            self.assertEqual(orch2.pending_announcements, 1)
            turn = orch2.on_control(
                {"type": "hello", "protocol_version": 1,
                 "device_id": "esp32s3-main", "muted": False, "seq": 0},
                2000)
            self.assertEqual(turn.announcements, ["يا أحمد، المؤقت خلص."])
            orch2.close()

    def test_refired_job_announcement_is_not_duplicated(self):
        # Crash after the announcement is persisted but before the job
        # is marked done: on reboot the job refires and re-queues its
        # announcement under the same dedupe key -- spoken once.
        import datetime
        import tempfile
        from executor import Executor, SimulatedHome
        from scheduler import PersistentScheduler
        tz = datetime.timezone(datetime.timedelta(hours=3))
        now = datetime.datetime(2026, 12, 18, 12, 0, tzinfo=tz)
        with tempfile.TemporaryDirectory() as d:
            sched = PersistentScheduler(f"{d}/jobs.db")
            sched.schedule("reminder", {}, now)
            ex = Executor(SimulatedHome(), scheduler=sched,
                          now_fn=lambda: now)
            orch = self._persistent_orch(f"{d}/ann.db")
            orch.on_control({"type": "hello", "protocol_version": 1,
                             "device_id": "esp32s3-main", "muted": True,
                             "seq": 0}, 0)
            real_complete = sched.complete
            def crash_once(job_id, ok, detail=""):
                sched.complete = real_complete
                raise RuntimeError("crash before complete")
            sched.complete = crash_once
            # poll_due carries the failure on Turn.error instead of
            # raising (raising would discard the turn's audio/control)
            turn = orch.poll_due(ex, 1000, now=now)
            self.assertIsInstance(turn.error, RuntimeError)
            self.assertEqual(orch.pending_announcements, 1)
            orch.close(); sched.close()  # Pi restart
            sched2 = PersistentScheduler(f"{d}/jobs.db")
            self.assertEqual(sched2.recover_firing(), 1)
            ex2 = Executor(SimulatedHome(), scheduler=sched2,
                           now_fn=lambda: now)
            orch2 = self._persistent_orch(f"{d}/ann.db")
            self.assertEqual(orch2.pending_announcements, 1)
            orch2.poll_due(ex2, 2000, now=now)  # refire, same key
            self.assertEqual(orch2.pending_announcements, 1)
            self.assertEqual(sched2.pending(), [])
            turn = orch2.on_control(
                {"type": "hello", "protocol_version": 1,
                 "device_id": "esp32s3-main", "muted": False, "seq": 0},
                3000)
            self.assertEqual(len(turn.announcements), 1)
            orch2.close(); sched2.close()

    def test_announcement_replays_after_heartbeat_timeout_reconnect(self):
        # Regression: announcement speaking, heartbeat lost (tick ->
        # offline), then hello/reconnect used to DELETE it. It must
        # replay after reconnect (at-least-once), in-memory and durable.
        import tempfile
        for db in (None,):
            orch = PiOrchestrator(
                transcribe=lambda pcm, sr: "", reply_for=lambda t: "",
                synthesize=fake_tts, announcement_db_path=db)
            orch.on_control({"type": "hello", "protocol_version": 1,
                             "device_id": "esp32s3-main", "muted": False,
                             "seq": 0}, 0)
            turn = orch.announce("يا أحمد، المؤقت خلص.", 1000)
            self.assertEqual(len(turn.announcements), 1)
            orch.tick(12_000)  # heartbeat timeout -> offline
            self.assertEqual(orch.session.state, State.OFFLINE)
            self.assertEqual(orch.pending_announcements, 1)
            turn = orch.on_control(
                {"type": "hello", "protocol_version": 1,
                 "device_id": "esp32s3-main", "muted": False, "seq": 1},
                13_000)
            self.assertEqual(turn.announcements, ["يا أحمد، المؤقت خلص."])
            self.assertTrue(turn.audio)
            orch.close()
        with tempfile.TemporaryDirectory() as d:
            orch = self._persistent_orch(f"{d}/ann.db")
            orch.on_control({"type": "hello", "protocol_version": 1,
                             "device_id": "esp32s3-main", "muted": False,
                             "seq": 0}, 0)
            orch.announce("يا أحمد، المؤقت خلص.", 1000)
            orch.tick(12_000)
            self.assertEqual(orch.pending_announcements, 1)
            turn = orch.on_control(
                {"type": "hello", "protocol_version": 1,
                 "device_id": "esp32s3-main", "muted": False, "seq": 1},
                13_000)
            self.assertEqual(len(turn.announcements), 1)
            sid = [m for m in turn.control
                   if m["type"] == "tts_start"][0]["session_id"]
            orch.on_control({"type": "tts_done", "session_id": sid,
                             "seq": 2}, 15_000)
            orch.close()
            orch2 = self._persistent_orch(f"{d}/ann.db")
            self.assertEqual(orch2.pending_announcements, 0)
            orch2.close()

    def _async_orch(self, transcribe, reply_for=None):
        return PiOrchestrator(
            transcribe=transcribe,
            reply_for=reply_for or (lambda t: "تمام، شغّلت النور."),
            synthesize=fake_tts, async_processing=True)

    def _async_hello_wake_speak(self, orch, session_id=100):
        orch.on_control({"type": "hello", "protocol_version": 1,
                         "device_id": "esp32s3-main", "muted": False,
                         "seq": 0}, 0)
        orch.on_control({"type": "wake", "session_id": session_id,
                         "seq": 1}, 100)
        orch.on_audio(AudioFrame(
            KIND_UPLINK_AUDIO, 0, session_id, 0,
            b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))

    def test_async_pipeline_completes_via_tick_with_timings(self):
        import time
        orch = self._async_orch(lambda pcm, sr: "شغل النور")
        self._async_hello_wake_speak(orch)
        turn = orch.on_control(
            {"type": "end_of_speech", "session_id": 100, "seq": 2}, 900)
        self.assertEqual(turn.audio, [])  # not done inline
        for _ in range(100):
            turn = orch.tick(950)
            if turn.audio:
                break
            time.sleep(0.01)
        self.assertTrue(turn.audio)
        self.assertEqual(turn.transcript, "شغل النور")
        self.assertEqual(orch.session.state, State.SPEAKING)
        for stage in ("asr", "reply", "tts", "total"):
            self.assertIn(stage, turn.timings_ms)
            self.assertGreaterEqual(turn.timings_ms[stage], 0)
        orch.close()

    def test_async_mute_during_asr_prevents_execution_and_speech(self):
        # Mute must be receivable while ASR runs, and landing before
        # reply_for must prevent execution entirely.
        import threading
        import time
        started, release = threading.Event(), threading.Event()
        executed = []

        def slow_asr(pcm, sr):
            started.set()
            release.wait(5)
            return "شغل النور"

        orch = self._async_orch(
            slow_asr,
            reply_for=lambda t: executed.append(t) or "شغّلت")
        self._async_hello_wake_speak(orch)
        t0 = time.perf_counter()
        orch.on_control({"type": "end_of_speech", "session_id": 100,
                         "seq": 2}, 900)
        self.assertLess(time.perf_counter() - t0, 1)  # returned at once
        self.assertTrue(started.wait(5))
        turn = orch.on_control({"type": "mute", "seq": 3}, 1000)
        self.assertEqual(orch.session.state, State.MUTED)
        release.set()
        time.sleep(0.2)
        turn = orch.tick(1100)
        self.assertEqual(executed, [])       # never executed
        self.assertEqual(turn.audio, [])     # never spoken
        self.assertEqual(orch.session.state, State.MUTED)
        orch.close()

    def test_async_barge_in_during_asr_discards_old_reply(self):
        import threading
        import time
        started, release = threading.Event(), threading.Event()

        def slow_asr(pcm, sr):
            started.set()
            release.wait(5)
            return "شغل النور"

        orch = self._async_orch(slow_asr)
        self._async_hello_wake_speak(orch)
        orch.on_control({"type": "end_of_speech", "session_id": 100,
                         "seq": 2}, 900)
        self.assertTrue(started.wait(5))
        orch.on_control({"type": "wake", "session_id": 101, "seq": 3},
                        1000)
        self.assertEqual(orch.session.state, State.LISTENING)
        release.set()
        time.sleep(0.2)
        turn = orch.tick(1100)
        self.assertEqual(turn.audio, [])
        self.assertEqual(orch.session.state, State.LISTENING)
        self.assertEqual(orch.session.session_id, 101)
        orch.close()

    def test_poll_due_executes_scheduled_ac_and_announces(self):
        # End to end: delayed AC saved in the persistent scheduler,
        # fired by poll_due, executed on the backend, spoken as an
        # announcement -- the path that did not exist before.
        import datetime
        import tempfile
        from executor import Executor, SimulatedHome, make_reply_for
        from scheduler import PersistentScheduler
        tz = datetime.timezone(datetime.timedelta(hours=3))
        now = datetime.datetime(2026, 12, 14, 18, 0, tzinfo=tz)
        with tempfile.TemporaryDirectory() as d:
            sched = PersistentScheduler(f"{d}/jobs.db")
            home = SimulatedHome()
            home.ac_on = True
            ex = Executor(home, scheduler=sched, now_fn=lambda: now)
            self.orch._reply_for = make_reply_for(ex)
            self.hello_wake()
            self.speak(frames=2)
            # transcript stub says light; drive the delayed AC directly
            ex.handle({"intent": "ac_off",
                       "slots": {"delay_minutes": 30}})
            self.assertTrue(home.ac_on)  # scheduled, not executed yet
            turn = self.orch.poll_due(
                ex, 5000, now=now + datetime.timedelta(minutes=31))
            # device is mid-session (listening): AC still executes on
            # time, announcement queues instead of talking over Ahmed
            self.assertFalse(home.ac_on)
            self.assertEqual(turn.audio, [])
            self.assertEqual(self.orch.pending_announcements, 1)
            turn = self.ctl({"type": "cancel", "session_id": 100}, 6000)
            self.assertEqual(len(turn.announcements), 1)
            self.assertIn("التكييف", turn.announcements[0])
            self.assertTrue(turn.audio)
            sched.close()


if __name__ == "__main__":
    unittest.main()
