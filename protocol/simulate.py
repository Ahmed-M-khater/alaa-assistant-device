#!/usr/bin/env python3
"""محاكاة حوار كامل ESP32-S3 <-> Pi من غير هاردوير: python3 simulate.py"""
import json

from device_protocol import (KIND_UPLINK_AUDIO, UPLINK_FRAME_BYTES, AudioFrame,
                             DeviceSession, ProtocolError)


def show(who, msg):
    print(f"{who:>6}  {json.dumps(msg, ensure_ascii=False)}")


def main():
    s = DeviceSession()
    seq = 0

    def send(msg, now):
        nonlocal seq
        msg = {**msg, "seq": seq}
        seq += 1
        show("ESP32", msg)
        for out in s.handle(msg, now_ms=now):
            show("Pi", out)
        print(f"        state={s.state.value}")

    print("== اتصال وكلمة تنبيه «أماني» ==")
    send({"type": "hello", "protocol_version": 1, "device_id": "esp32s3-main",
          "muted": False, "capabilities": {"leds": 7, "mics": 2}}, 0)
    send({"type": "wake", "session_id": 100, "wake_word": "أماني",
          "score": 0.93}, 100)
    for i in range(3):
        s.accept_audio(AudioFrame(KIND_UPLINK_AUDIO, i, 100, i * 20,
                                  b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
    print(f"        audio accepted: {s.audio_frames_accepted} frames "
          f"({s.audio_bytes_accepted}B @16kHz)")
    send({"type": "end_of_speech", "session_id": 100}, 900)
    for out in s.start_speaking(now_ms=1400):
        show("Pi", out)
    print(f"        state={s.state.value}  (رد مصري بينزل 24kHz)")

    print("\n== مقاطعة Barge-in أثناء الرد ==")
    send({"type": "wake", "session_id": 101, "wake_word": "أماني",
          "score": 0.91}, 1800)

    print("\n== كتم فعلي Hardware Mute ==")
    send({"type": "mute"}, 2000)
    send({"type": "wake", "session_id": 102}, 2100)
    try:
        s.accept_audio(AudioFrame(KIND_UPLINK_AUDIO, 0, 102, 0,
                                  b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
        print("        !! audio accepted while muted")
    except ProtocolError as e:
        print(f"        audio rejected as required: {e}")
    send({"type": "unmute"}, 2200)
    print(f"\nfinal state={s.state.value}")


if __name__ == "__main__":
    main()
