#!/usr/bin/env python3
"""Pi-side orchestrator: the glue between device_protocol and the voice loop.

Until now the two halves were islands: DeviceSession validated control/audio
frames but buffered nothing, and local_loop turned transcript text into an
Egyptian reply + TTS with no session around it. This module joins them:

  ESP32 wake -> uplink PCM16 frames (16kHz) buffered per session
  end_of_speech -> transcribe(buffer) -> reply_for(transcript) -> synthesize
  -> downlink PCM16 frames (24kHz, 20ms) streamed back under the same
     session_id, bracketed by tts_start / (device) tts_done.

Transport-agnostic on purpose: it consumes decoded control dicts and
AudioFrame objects and returns control dicts + encoded audio bytes. Whether
those ride our WebSocket or something else is still Ahmed's open decision;
this layer does not prejudge it. Stdlib only; ASR/TTS/router are injected
callables so the Pi wiring (faster-whisper, intent_router+reply, tiny-voca)
and the tests (fakes) share the same code path.

Announcements (due reminders/timers, scheduled-command confirmations)
are Pi-initiated speech: poll_due() fires the executor's persistent
scheduler and queues each announcement; one is spoken per announcement
session, only while the device is IDLE -- never over a live session and
never while hardware-muted. Queued announcements flush on the next
transition back to IDLE (tts_done, unmute, cancel, timeout). Device
commands themselves execute at fire time even if their confirmation
must wait to be spoken. With announcement_db_path set, the queue is
persisted in SQLite (WAL, synchronous=FULL, like the scheduler): a
queued announcement survives a Pi restart, and one interrupted
mid-speech by a crash is replayed on the next boot (at-least-once;
a reminder heard twice beats one lost). Announcements queued with a
dedupe_key (one per scheduler job) are stored once: a job refired
after a crash between persisting its announcement and marking the
job done re-queues under the same key and is ignored, so that crash
window no longer speaks the reminder twice. It is deleted only on the
device's tts_done for its session, or when Ahmed himself mutes /
cancels / barges in over it. Without a path the queue is in-memory
(tests, simulation).

Reference-implementation caveat: processing runs synchronously inside
on_control(). On the Pi this must move to a worker thread/queue so mute and
barge-in control frames are never stuck behind Whisper; the session checks
after the pipeline returns are written for that future, not just for today.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Callable

from device_protocol import (DOWNLINK_FRAME_BYTES, DOWNLINK_SAMPLE_RATE,
                             FRAME_MS, KIND_DOWNLINK_AUDIO,
                             UPLINK_SAMPLE_RATE, AudioFrame, DeviceSession,
                             ProtocolError, State)

# transcribe(pcm16_bytes, sample_rate) -> transcript text
Transcribe = Callable[[bytes, int], str]
# reply_for(transcript) -> reply text (router + templates, or LLM later)
ReplyFor = Callable[[str], str]
# synthesize(reply_text) -> PCM16 mono bytes at DOWNLINK_SAMPLE_RATE
Synthesize = Callable[[str], bytes]


@dataclass
class Turn:
    """Everything one inbound message produced, ready for the transport."""
    control: list[dict] = field(default_factory=list)
    audio: list[bytes] = field(default_factory=list)  # encoded AudioFrames
    transcript: str | None = None
    reply_text: str | None = None
    dropped_audio_reason: str | None = None
    announcements: list[str] = field(default_factory=list)  # spoken now
    # A due-job failure from poll_due, carried here instead of raised:
    # raising would discard this turn's control/audio -- including an
    # announcement already marked speaking -- so the caller logs this
    # after delivering the turn. Never sent to the device.
    error: Exception | None = None


class PiOrchestrator:
    def __init__(self, transcribe: Transcribe, reply_for: ReplyFor,
                 synthesize: Synthesize,
                 session: DeviceSession | None = None,
                 announcement_db_path: str | None = None):
        self.session = session or DeviceSession()
        self._transcribe = transcribe
        self._reply_for = reply_for
        self._synthesize = synthesize
        self._uplink = bytearray()
        self._uplink_session: int | None = None
        self._downlink_seq = 0
        # (row_id, text, dedupe_key); row_id None when in-memory.
        self._pending_announcements: list[
            tuple[int | None, str, str | None]] = []
        # (session_id, row_id, dedupe_key) being spoken now.
        self._speaking_announcement: tuple[
            int, int | None, str | None] | None = None
        self._announcement_keys: set[str] = set()  # pending + speaking
        # Pi-allocated announcement session ids, far above device wake ids.
        self._next_announcement_session = 2_000_000_000
        self._ann_db = None
        if announcement_db_path:
            self._ann_db = sqlite3.connect(
                announcement_db_path, check_same_thread=False)
            with self._ann_db:
                self._ann_db.execute("PRAGMA journal_mode=WAL")
                self._ann_db.execute("PRAGMA synchronous=FULL")
                self._ann_db.execute(
                    "CREATE TABLE IF NOT EXISTS announcements ("
                    " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                    " text TEXT NOT NULL,"
                    " status TEXT NOT NULL DEFAULT 'pending',"
                    " dedupe_key TEXT)")
                cols = {r[1] for r in self._ann_db.execute(
                    "PRAGMA table_info(announcements)")}
                if "dedupe_key" not in cols:  # pre-dedupe database
                    self._ann_db.execute(
                        "ALTER TABLE announcements"
                        " ADD COLUMN dedupe_key TEXT")
                self._ann_db.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS"
                    " announcements_dedupe"
                    " ON announcements(dedupe_key)")
                # Crash mid-speech: replay, don't lose (at-least-once).
                self._ann_db.execute(
                    "UPDATE announcements SET status='pending'"
                    " WHERE status='speaking'")
            self._pending_announcements = [
                (int(r[0]), r[1], r[2]) for r in self._ann_db.execute(
                    "SELECT id, text, dedupe_key FROM announcements"
                    " WHERE status='pending' ORDER BY id")]
            self._announcement_keys = {
                k for _, _, k in self._pending_announcements if k}
        self._announcement_blocked = False  # TTS failed; retry on poll
        # Last pipeline exception, kept Pi-side for logs; never sent out.
        self.last_error: Exception | None = None

    # -- inbound audio ----------------------------------------------------
    def on_audio(self, frame: AudioFrame) -> Turn:
        """Validate via the protocol first; buffer only accepted audio.
        Rejected audio (muted, stale session, before wake) is dropped and
        reported, never transcribed."""
        try:
            self.session.accept_audio(frame)
        except ProtocolError as e:
            return Turn(dropped_audio_reason=str(e))
        if frame.session_id != self._uplink_session:
            self._uplink = bytearray()
            self._uplink_session = frame.session_id
        self._uplink += frame.payload
        return Turn()

    # -- inbound control ----------------------------------------------------
    def on_control(self, msg: dict, now_ms: int) -> Turn:
        out = self.session.handle(msg, now_ms)
        turn = Turn(control=list(out))
        mtype = msg.get("type")

        # Any transition that kills or replaces the session must also kill
        # its buffered audio, or a later end_of_speech could transcribe
        # speech the user muted/cancelled. Privacy, not tidiness.
        if mtype in ("mute", "cancel", "hello", "device_error") or \
                any(m.get("type") in ("cancel_session", "cancel_tts")
                    for m in out):
            self._clear_uplink()
        if mtype == "wake" and self.session.state is State.LISTENING:
            self._clear_uplink()
            self._uplink_session = self.session.session_id

        if mtype == "end_of_speech" and \
                self.session.state is State.PROCESSING:
            self._process(turn, now_ms)
        self._settle_announcement(msg, out)
        self._flush_announcement(turn, now_ms)
        return turn

    # -- the pipeline -------------------------------------------------------
    def _process(self, turn: Turn, now_ms: int) -> None:
        session_id = self.session.session_id
        pcm = bytes(self._uplink)
        self._clear_uplink()

        if not pcm:
            turn.control += self.session.finish_without_reply(
                now_ms, "no_audio")
            return
        try:
            transcript = self._transcribe(pcm, UPLINK_SAMPLE_RATE).strip()
            turn.transcript = transcript
            if not transcript:
                turn.control += self.session.finish_without_reply(
                    now_ms, "empty_transcript")
                return
            reply = self._reply_for(transcript)
            turn.reply_text = reply
            downlink_pcm = self._synthesize(reply)
            if len(downlink_pcm) % 2:
                raise ValueError("TTS returned odd-length PCM16")
        except Exception as e:  # ASR/TTS crash must not wedge the session
            self.last_error = e
            if self._still_processing(session_id):
                turn.control += self.session.fail_processing(
                    now_ms, "pipeline_error")
            return

        # Mute/barge-in may have landed while the pipeline ran (worker
        # thread on the Pi). A reply for a dead session is discarded whole:
        # speaking it would talk over the user's cancel.
        if not self._still_processing(session_id):
            turn.reply_text = None
            return

        turn.control += self.session.start_speaking(now_ms)
        turn.audio = self._chunk_downlink(downlink_pcm, session_id, now_ms)

    def _still_processing(self, session_id: int | None) -> bool:
        return self.session.state is State.PROCESSING and \
            self.session.session_id == session_id

    def _chunk_downlink(self, pcm: bytes, session_id: int,
                        start_ms: int) -> list[bytes]:
        """20ms frames; the final partial frame goes as-is (decode accepts
        1..960B) instead of padding silence the ESP32 would have to play."""
        frames = []
        for i in range(0, len(pcm), DOWNLINK_FRAME_BYTES):
            chunk = pcm[i:i + DOWNLINK_FRAME_BYTES]
            frame = AudioFrame(
                kind=KIND_DOWNLINK_AUDIO, seq=self._downlink_seq,
                session_id=session_id,
                timestamp_ms=start_ms + (i // DOWNLINK_FRAME_BYTES) * FRAME_MS,
                payload=chunk)
            self._downlink_seq += 1
            frames.append(frame.encode())
        return frames

    def _clear_uplink(self) -> None:
        self._uplink = bytearray()
        self._uplink_session = None

    # -- announcements: Pi-initiated speech ----------------------------------
    def _queue_announcement(self, text: str,
                            dedupe_key: str | None = None) -> None:
        if dedupe_key and dedupe_key in self._announcement_keys:
            return  # already queued/speaking; refire after a crash
        row_id = None
        if self._ann_db is not None:
            with self._ann_db:
                cur = self._ann_db.execute(
                    "INSERT OR IGNORE INTO announcements"
                    " (text, dedupe_key) VALUES (?, ?)",
                    (text, dedupe_key))
            if cur.rowcount == 0:
                return  # same key already persisted (e.g. pre-restart)
            row_id = int(cur.lastrowid)
        if dedupe_key:
            self._announcement_keys.add(dedupe_key)
        self._pending_announcements.append((row_id, text, dedupe_key))

    def _settle_announcement(self, msg: dict, out: list[dict]) -> None:
        """Delete the speaking announcement once it is done -- or once
        Ahmed stops it himself (mute/cancel/barge-in): his action means
        heard-or-rejected, so no replay. A crash settles nothing, and
        the row replays on next boot."""
        if self._speaking_announcement is None:
            return
        session_id, row_id, dedupe_key = self._speaking_announcement
        done = msg.get("type") == "tts_done" and \
            msg.get("session_id") == session_id and \
            not any(m.get("type") == "error" for m in out)
        stopped = any(m.get("type") in ("cancel_tts", "cancel_session")
                      for m in out) or msg.get("type") in (
                          "mute", "hello", "device_error")
        if done or stopped:
            if self._ann_db is not None and row_id is not None:
                with self._ann_db:
                    self._ann_db.execute(
                        "DELETE FROM announcements WHERE id=?", (row_id,))
            if dedupe_key:
                self._announcement_keys.discard(dedupe_key)
            self._speaking_announcement = None

    def announce(self, text: str, now_ms: int,
                 dedupe_key: str | None = None) -> Turn:
        """Queue an announcement; speak it now if the device is idle."""
        self._queue_announcement(text, dedupe_key)
        self._announcement_blocked = False
        turn = Turn()
        self._flush_announcement(turn, now_ms)
        return turn

    def poll_due(self, executor, now_ms: int, now=None) -> Turn:
        """Fire due scheduler jobs via the executor and announce results.

        Call periodically from the Pi service loop (e.g. every second).
        Jobs execute at fire time regardless of device state; their
        announcements queue until the device is idle and unmuted, so a
        reminder due during a conversation or mute is spoken late,
        not lost and not talked over the user. `executor` is duck-typed
        so this module stays transport- and voice-test-agnostic. The
        announcement queue is handed to fire_due as a callback so each
        announcement is persisted *before* its job is marked done: a
        crash in between replays the job, whose announcement is
        re-queued under the same dedupe key and ignored, instead of
        losing the announcement forever or speaking it twice.

        A poison job makes fire_due raise after the rest of the batch
        fired and queued its announcements. That error must not escape
        here: raised, it would skip the flush below, and on the next
        poll tick() would flush into a turn that the same recurring
        error then discards -- announcement marked speaking, audio
        never delivered, session stuck SPEAKING. So the error rides
        back on Turn.error for the caller to log, and the healthy
        announcement is spoken in this same turn."""
        turn = Turn()
        self._announcement_blocked = False
        try:
            executor.fire_due(now, announce=self._queue_announcement)
        except Exception as e:
            turn.error = e
            self.last_error = e
        self._flush_announcement(turn, now_ms)
        return turn

    def _flush_announcement(self, turn: Turn, now_ms: int) -> None:
        if (self._announcement_blocked
                or not self._pending_announcements
                or self.session.state is not State.IDLE
                or turn.audio):
            return
        row_id, text, dedupe_key = self._pending_announcements[0]
        try:
            pcm = self._synthesize(text)
            if len(pcm) % 2:
                raise ValueError("TTS returned odd-length PCM16")
        except Exception as e:  # keep queued; retry on next poll/announce
            self.last_error = e
            self._announcement_blocked = True
            return
        # Persisted rows give monotonic session ids across restarts.
        session_id = (2_000_000_000 + row_id if row_id is not None
                      else self._next_announcement_session)
        self._next_announcement_session = max(
            self._next_announcement_session, session_id + 1)
        if self._ann_db is not None and row_id is not None:
            with self._ann_db:
                self._ann_db.execute(
                    "UPDATE announcements SET status='speaking'"
                    " WHERE id=?", (row_id,))
        turn.control += self.session.start_announcement(session_id, now_ms)
        turn.audio = self._chunk_downlink(pcm, session_id, now_ms)
        turn.announcements.append(text)
        self._pending_announcements.pop(0)
        self._speaking_announcement = (session_id, row_id, dedupe_key)

    @property
    def pending_announcements(self) -> int:
        return len(self._pending_announcements)

    def close(self) -> None:
        if self._ann_db is not None:
            self._ann_db.close()
            self._ann_db = None

    # -- housekeeping ---------------------------------------------------------
    def tick(self, now_ms: int) -> Turn:
        """Periodic timeouts; a timed-out session loses its buffer too."""
        out = self.session.check_timeouts(now_ms)
        if out:
            self._clear_uplink()
        turn = Turn(control=out)
        self._flush_announcement(turn, now_ms)
        return turn

    @property
    def buffered_uplink_bytes(self) -> int:
        return len(self._uplink)
