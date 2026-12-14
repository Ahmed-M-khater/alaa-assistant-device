#!/usr/bin/env python3
"""حوار كامل من غير هاردوير: wake -> صوت -> نسخ -> Intent -> رد مصري ->
إطارات صوت نازلة -> مقاطعة -> كتم. python3 simulate_full_turn.py

النسخ والنطق هنا بدائل خفيفة (نص ثابت + PCM مولّد) عشان المحاكاة تشتغل
بالمكتبة القياسية فقط؛ الـIntent Router والردود مصرية حقيقية من voice-test.
على الـPi تُستبدل البدائل بـfaster-whisper وtiny-voca من غير تغيير الربط.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "voice-test"))

from device_protocol import KIND_UPLINK_AUDIO, UPLINK_FRAME_BYTES, AudioFrame
from intent_router import route
from pi_orchestrator import PiOrchestrator
from reply import reply_for_route

TRANSCRIPTS = iter(["يا أماني شغل نور الصالة", "اطفي التكييف بعد نص ساعة"])


def main():
    orch = PiOrchestrator(
        transcribe=lambda pcm, sr: next(TRANSCRIPTS),
        reply_for=lambda t: reply_for_route(route(t)),
        synthesize=lambda text: b"\x01\x00" * (2400 * len(text)))
    seq = 0

    def ctl(msg, now):
        nonlocal seq
        msg = {**msg, "seq": seq}
        seq += 1
        print(f"ESP32  {json.dumps(msg, ensure_ascii=False)}")
        turn = orch.on_control(msg, now)
        for out in turn.control:
            print(f"   Pi  {json.dumps(out, ensure_ascii=False)}")
        if turn.transcript:
            print(f"   Pi  transcript={turn.transcript!r} "
                  f"reply={turn.reply_text!r}")
        if turn.audio:
            total = sum(len(AudioFrame.decode(b).payload)
                        for b in turn.audio)
            print(f"   Pi  {len(turn.audio)} downlink frames, "
                  f"{total}B PCM16 @24kHz "
                  f"({total / 2 / 24000:.2f}s)")
        print(f"        state={orch.session.state.value}")
        return turn

    def speak(session_id, frames=25):
        for i in range(frames):
            orch.on_audio(AudioFrame(KIND_UPLINK_AUDIO, i, session_id,
                                     i * 20,
                                     b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
        print(f"ESP32  {frames} uplink frames "
              f"({orch.buffered_uplink_bytes}B @16kHz)")

    print("== دورة كاملة: نور الصالة ==")
    ctl({"type": "hello", "protocol_version": 1,
         "device_id": "esp32s3-main", "muted": False}, 0)
    ctl({"type": "wake", "session_id": 100, "wake_word": "أماني",
         "score": 0.93}, 100)
    speak(100)
    ctl({"type": "end_of_speech", "session_id": 100}, 900)
    ctl({"type": "tts_done", "session_id": 100}, 4000)

    print("\n== دورة تانية ومقاطعة أثناء الرد ==")
    ctl({"type": "wake", "session_id": 101, "wake_word": "أماني",
         "score": 0.91}, 5000)
    speak(101)
    ctl({"type": "end_of_speech", "session_id": 101}, 6000)
    ctl({"type": "wake", "session_id": 102, "wake_word": "أماني",
         "score": 0.95}, 6500)

    print("\n== كتم فعلي: الصوت يُرفض ولا يُخزّن ==")
    ctl({"type": "mute"}, 7000)
    turn = orch.on_audio(AudioFrame(KIND_UPLINK_AUDIO, 0, 102, 0,
                                    b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
    print(f"        dropped: {turn.dropped_audio_reason}; "
          f"buffered={orch.buffered_uplink_bytes}B")
    ctl({"type": "unmute"}, 7500)
    print(f"\nfinal state={orch.session.state.value}")


if __name__ == "__main__":
    main()
