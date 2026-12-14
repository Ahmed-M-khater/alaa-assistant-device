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

    def test_real_router_and_reply_wired_in(self):
        from intent_router import route
        from reply import reply_for_route
        self.orch._reply_for = lambda t: reply_for_route(route(t))
        self.hello_wake()
        self.speak(frames=2)
        turn = self.ctl({"type": "end_of_speech", "session_id": 100}, 900)
        self.assertIn("نور الصالة", turn.reply_text)
        self.assertTrue(turn.audio)


if __name__ == "__main__":
    unittest.main()
