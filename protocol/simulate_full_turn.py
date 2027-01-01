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

import datetime
import tempfile

from device_protocol import KIND_UPLINK_AUDIO, UPLINK_FRAME_BYTES, AudioFrame
from executor import Executor, SimulatedHome, make_reply_for
from pi_orchestrator import PiOrchestrator
from scheduler import PersistentScheduler

TRANSCRIPTS = iter(["يا آلاء شغل نور الصالة", "اطفي التكييف بعد نص ساعة"])


def main():
    # المسار الكامل كما سيعمل على الـPi: نسخ -> راوتر -> تنفيذ فعلي على
    # backend (محاكاة هنا) -> رد من نتيجة التنفيذ -> نطق. والأمر المؤجل
    # يُحفظ في جدولة دائمة ثم يُطلق بـpoll_due ويُعلن صوتيًا.
    tz = datetime.timezone(datetime.timedelta(hours=3))
    now = datetime.datetime(2026, 12, 14, 18, 0, tzinfo=tz)
    tmp = tempfile.TemporaryDirectory()
    home = SimulatedHome()
    home.ac_on = True
    executor = Executor(home, scheduler=PersistentScheduler(
        f"{tmp.name}/jobs.db"), now_fn=lambda: now)
    orch = PiOrchestrator(
        transcribe=lambda pcm, sr: next(TRANSCRIPTS),
        reply_for=make_reply_for(executor),
        synthesize=lambda text: b"\x01\x00" * (2400 * len(text)),
        announcement_db_path=f"{tmp.name}/announcements.db")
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
    ctl({"type": "wake", "session_id": 100, "wake_word": "آلاء",
         "score": 0.93}, 100)
    speak(100)
    ctl({"type": "end_of_speech", "session_id": 100}, 900)
    ctl({"type": "tts_done", "session_id": 100}, 4000)

    print("\n== دورة تانية ومقاطعة أثناء الرد ==")
    ctl({"type": "wake", "session_id": 101, "wake_word": "آلاء",
         "score": 0.91}, 5000)
    speak(101)
    ctl({"type": "end_of_speech", "session_id": 101}, 6000)
    ctl({"type": "wake", "session_id": 102, "wake_word": "آلاء",
         "score": 0.95}, 6500)

    print("\n== كتم فعلي: الصوت يُرفض ولا يُخزّن ==")
    ctl({"type": "mute"}, 7000)
    turn = orch.on_audio(AudioFrame(KIND_UPLINK_AUDIO, 0, 102, 0,
                                    b"\x00\x01" * (UPLINK_FRAME_BYTES // 2)))
    print(f"        dropped: {turn.dropped_audio_reason}; "
          f"buffered={orch.buffered_uplink_bytes}B")
    ctl({"type": "unmute"}, 7500)

    print("\n== إعلان مجدول: التكييف المؤجل يستحق ==")
    # الدورة التانية جدّولت إطفاء التكييف بعد نص ساعة في SQLite؛
    # poll_due بعد 31 دقيقة ينفذه فعلًا ويعلنه من غير wake.
    turn = orch.poll_due(executor, 8000,
                         now=now + datetime.timedelta(minutes=31))
    for out in turn.control:
        print(f"   Pi  {json.dumps(out, ensure_ascii=False)}")
    print(f"   Pi  announcements={turn.announcements!r} "
          f"ac_on={home.ac_on} lights={home.lights}")
    if turn.audio:
        sid = [m for m in turn.control
               if m["type"] == "tts_start"][0]["session_id"]
        ctl({"type": "tts_done", "session_id": sid}, 10000)
    print(f"\nfinal state={orch.session.state.value}")
    tmp.cleanup()


if __name__ == "__main__":
    main()
