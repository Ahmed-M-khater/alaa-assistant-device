#!/usr/bin/env python3
"""Tests for device_protocol.py — run: python3 test_device_protocol.py"""
import unittest

from device_protocol import (DOWNLINK_FRAME_BYTES, KIND_DOWNLINK_AUDIO,
                             KIND_UPLINK_AUDIO, UPLINK_FRAME_BYTES, AudioFrame,
                             DeviceSession, ProtocolError, State)


def connected(muted=False):
    s = DeviceSession()
    out = s.handle({"type": "hello", "seq": 0, "protocol_version": 1,
                    "device_id": "esp32s3-main", "muted": muted,
                    "capabilities": {"leds": 7, "mics": 2}}, now_ms=0)
    assert out[0]["type"] == "hello_ack", out
    return s


def wake(s, seq=1, session=100, now=100):
    return s.handle({"type": "wake", "seq": seq, "session_id": session},
                    now_ms=now)


def uplink(seq=0, session=100, n=UPLINK_FRAME_BYTES):
    return AudioFrame(KIND_UPLINK_AUDIO, seq, session, 0, b"\x00\x01" * (n // 2))


class TestCodec(unittest.TestCase):
    def test_roundtrip_uplink_and_downlink(self):
        for kind, n in ((KIND_UPLINK_AUDIO, UPLINK_FRAME_BYTES),
                        (KIND_DOWNLINK_AUDIO, DOWNLINK_FRAME_BYTES)):
            f = AudioFrame(kind, 7, 100, 12345, b"\x01\x02" * (n // 2))
            self.assertEqual(AudioFrame.decode(f.encode()), f)

    def test_frame_sizes_are_20ms_pcm16(self):
        self.assertEqual(UPLINK_FRAME_BYTES, 640)    # 16kHz
        self.assertEqual(DOWNLINK_FRAME_BYTES, 960)  # 24kHz

    def test_rejects_bad_magic_version_and_length(self):
        good = uplink().encode()
        with self.assertRaises(ProtocolError):
            AudioFrame.decode(b"XX" + good[2:])
        with self.assertRaises(ProtocolError):
            AudioFrame.decode(good[:-2])  # truncated payload
        with self.assertRaises(ProtocolError):
            AudioFrame.decode(AudioFrame(KIND_UPLINK_AUDIO, 0, 1, 0,
                                         b"\x00" * 2000).encode())


class TestPrivacyInvariants(unittest.TestCase):
    def test_no_audio_before_wake(self):
        s = connected()
        with self.assertRaises(ProtocolError):
            s.accept_audio(uplink())
        self.assertEqual(s.audio_frames_accepted, 0)

    def test_muted_blocks_wake_and_audio(self):
        s = connected(muted=True)
        self.assertEqual(s.state, State.MUTED)
        out = wake(s)
        self.assertEqual(out[0]["code"], "muted")
        with self.assertRaises(ProtocolError):
            s.accept_audio(uplink())

    def test_mute_mid_session_cancels_and_blocks(self):
        s = connected()
        wake(s)
        s.accept_audio(uplink(seq=0))
        s.handle({"type": "mute", "seq": 2}, now_ms=200)
        self.assertEqual(s.state, State.MUTED)
        self.assertIsNone(s.session_id)
        with self.assertRaises(ProtocolError):
            s.accept_audio(uplink(seq=1))
        s.handle({"type": "unmute", "seq": 3}, now_ms=300)
        self.assertEqual(s.state, State.IDLE)

    def test_stale_session_audio_rejected(self):
        s = connected()
        wake(s, session=100)
        with self.assertRaises(ProtocolError):
            s.accept_audio(uplink(session=99))


class TestHappyPathAndBargeIn(unittest.TestCase):
    def test_full_turn(self):
        s = connected()
        out = wake(s)
        self.assertEqual([m["type"] for m in out], ["session_open", "led"])
        for i in range(5):
            s.accept_audio(uplink(seq=i))
        self.assertEqual(s.audio_bytes_accepted, 5 * UPLINK_FRAME_BYTES)
        s.handle({"type": "end_of_speech", "seq": 2, "session_id": 100},
                 now_ms=500)
        self.assertEqual(s.state, State.PROCESSING)
        out = s.start_speaking(now_ms=900)
        self.assertEqual(out[0]["type"], "tts_start")
        self.assertEqual(out[0]["sample_rate"], 24_000)
        s.handle({"type": "tts_done", "seq": 3, "session_id": 100}, now_ms=2000)
        self.assertEqual(s.state, State.IDLE)
        self.assertIsNone(s.session_id)

    def test_barge_in_cancels_tts_before_listening(self):
        s = connected()
        wake(s, session=100)
        s.handle({"type": "end_of_speech", "seq": 2, "session_id": 100},
                 now_ms=500)
        s.start_speaking(now_ms=900)
        out = wake(s, seq=3, session=101, now=1200)
        self.assertEqual(out[0]["type"], "cancel_tts")
        self.assertEqual(out[0]["session_id"], 100)
        self.assertEqual(s.state, State.LISTENING)
        self.assertEqual(s.session_id, 101)
        s.accept_audio(uplink(seq=0, session=101))  # new session audio ok
        with self.assertRaises(ProtocolError):      # old session audio dead
            s.accept_audio(uplink(seq=1, session=100))

    def test_button_stops_speech(self):
        s = connected()
        wake(s, session=100)
        s.handle({"type": "end_of_speech", "seq": 2, "session_id": 100},
                 now_ms=500)
        s.start_speaking(now_ms=900)
        out = s.handle({"type": "button", "seq": 3, "session_id": 100},
                       now_ms=1000)
        self.assertEqual(out[0]["type"], "cancel_tts")
        self.assertEqual(s.state, State.IDLE)

    def test_button_without_session_id_cancels_speaking_session(self):
        # Regression: stop button may omit session_id; cancel_tts must
        # carry the speaking session (100), never None. A stale id in
        # the button message must not override it either.
        for button in ({"type": "button", "seq": 3},
                       {"type": "button", "seq": 3, "session_id": 999}):
            s = connected()
            wake(s, session=100)
            s.handle({"type": "end_of_speech", "seq": 2,
                      "session_id": 100}, now_ms=500)
            s.start_speaking(now_ms=900)
            out = s.handle(button, now_ms=1000)
            self.assertEqual(out[0],
                             {"type": "cancel_tts", "session_id": 100})
            self.assertEqual(s.state, State.IDLE)

    def test_cancel_intent_from_processing(self):
        s = connected()
        wake(s, session=100)
        s.handle({"type": "end_of_speech", "seq": 2, "session_id": 100},
                 now_ms=500)
        s.handle({"type": "cancel", "seq": 3}, now_ms=600)
        self.assertEqual(s.state, State.IDLE)


class TestRobustness(unittest.TestCase):
    def test_duplicate_control_seq_rejected_without_state_change(self):
        s = connected()
        wake(s, seq=5)
        out = s.handle({"type": "end_of_speech", "seq": 5, "session_id": 100},
                       now_ms=200)
        self.assertEqual(out[0]["code"], "stale_seq")
        self.assertEqual(s.state, State.LISTENING)

    def test_duplicate_audio_seq_rejected(self):
        s = connected()
        wake(s)
        s.accept_audio(uplink(seq=3))
        with self.assertRaises(ProtocolError):
            s.accept_audio(uplink(seq=3))

    def test_hello_required_and_version_checked(self):
        s = DeviceSession()
        out = wake(s)
        self.assertEqual(out[0]["code"], "offline")
        out = s.handle({"type": "hello", "seq": 0, "protocol_version": 99,
                        "device_id": "esp32s3-main"}, now_ms=0)
        self.assertEqual(out[0]["code"], "version")

    def test_reconnect_resets_session(self):
        s = connected()
        wake(s, session=100)
        s.disconnect(now_ms=1000)
        self.assertEqual(s.state, State.OFFLINE)
        s.handle({"type": "hello", "seq": 0, "protocol_version": 1,
                  "device_id": "esp32s3-main"}, now_ms=2000)
        self.assertEqual(s.state, State.IDLE)
        with self.assertRaises(ProtocolError):
            s.accept_audio(uplink(session=100))

    def test_listening_timeout_returns_to_idle(self):
        s = connected()
        wake(s, now=100)
        s.handle({"type": "ping", "seq": 2, "ts_ms": 1}, now_ms=14_000)
        out = s.check_timeouts(now_ms=15_200)
        self.assertEqual(out[0]["type"], "session_timeout")
        self.assertEqual(s.state, State.IDLE)

    def test_heartbeat_loss_goes_offline(self):
        s = connected()
        out = s.check_timeouts(now_ms=10_001)
        self.assertEqual(s.state, State.OFFLINE)
        self.assertEqual(out[0]["pattern"], "off")

    def test_processing_timeout_is_error_then_idle(self):
        s = connected()
        wake(s, now=100)
        s.handle({"type": "end_of_speech", "seq": 2, "session_id": 100},
                 now_ms=500)
        s.handle({"type": "ping", "seq": 3, "ts_ms": 1}, now_ms=20_000)
        s.check_timeouts(now_ms=20_600)
        self.assertEqual(s.state, State.ERROR)
        s.handle({"type": "ping", "seq": 4, "ts_ms": 2}, now_ms=23_000)
        s.check_timeouts(now_ms=23_700)
        self.assertEqual(s.state, State.IDLE)

    def test_led_mapping_covers_every_state(self):
        from device_protocol import LED_FOR_STATE
        self.assertEqual(set(LED_FOR_STATE), set(State))
        self.assertEqual(LED_FOR_STATE[State.MUTED]["color"], "red")


if __name__ == "__main__":
    unittest.main(verbosity=2)
