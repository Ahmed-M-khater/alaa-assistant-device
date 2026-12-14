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

Reference-implementation caveat: processing runs synchronously inside
on_control(). On the Pi this must move to a worker thread/queue so mute and
barge-in control frames are never stuck behind Whisper; the session checks
after the pipeline returns are written for that future, not just for today.
"""
from __future__ import annotations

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


class PiOrchestrator:
    def __init__(self, transcribe: Transcribe, reply_for: ReplyFor,
                 synthesize: Synthesize,
                 session: DeviceSession | None = None):
        self.session = session or DeviceSession()
        self._transcribe = transcribe
        self._reply_for = reply_for
        self._synthesize = synthesize
        self._uplink = bytearray()
        self._uplink_session: int | None = None
        self._downlink_seq = 0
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

    # -- housekeeping ---------------------------------------------------------
    def tick(self, now_ms: int) -> Turn:
        """Periodic timeouts; a timed-out session loses its buffer too."""
        out = self.session.check_timeouts(now_ms)
        if out:
            self._clear_uplink()
        return Turn(control=out)

    @property
    def buffered_uplink_bytes(self) -> int:
        return len(self._uplink)
