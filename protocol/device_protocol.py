#!/usr/bin/env python3
"""Reference implementation: ESP32-S3 <-> Raspberry Pi 5 device protocol.

Stdlib only, so the same state machine logic can be mirrored in ESP-IDF C
and run as-is on the Pi. Transport assumption (see PROTOCOL_AR.md):
one local WebSocket; JSON text frames for control, binary frames for audio.

Privacy invariants enforced here, not left to convention:
  * No uplink audio is accepted before a wake event opens a session.
  * Hardware mute cancels any live session and blocks wake + audio.
  * Audio for a stale/foreign session id is rejected, never processed.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import Enum

PROTOCOL_VERSION = 1
UPLINK_SAMPLE_RATE = 16_000      # Whisper input
DOWNLINK_SAMPLE_RATE = 24_000    # tiny-voca-neural output
FRAME_MS = 20
UPLINK_FRAME_BYTES = UPLINK_SAMPLE_RATE * FRAME_MS // 1000 * 2    # 640, PCM16 mono
DOWNLINK_FRAME_BYTES = DOWNLINK_SAMPLE_RATE * FRAME_MS // 1000 * 2  # 960

LISTENING_TIMEOUT_MS = 15_000
PROCESSING_TIMEOUT_MS = 20_000
HEARTBEAT_TIMEOUT_MS = 10_000

_HEADER = struct.Struct(">2sBBIIQH")  # magic, ver, kind, seq, session, ts_ms, len
MAGIC = b"AM"
KIND_UPLINK_AUDIO = 1
KIND_DOWNLINK_AUDIO = 2


class State(str, Enum):
    OFFLINE = "offline"
    IDLE = "idle"              # wake-word listening on ESP32 only, nothing sent
    LISTENING = "listening"    # session open, uplink audio flowing
    PROCESSING = "processing"  # end-of-speech received, Pi thinking
    SPEAKING = "speaking"      # downlink TTS playing on ESP32
    MUTED = "muted"            # hardware mute: mic path dead
    ERROR = "error"


LED_FOR_STATE = {
    State.OFFLINE: {"pattern": "off", "color": None},
    State.IDLE: {"pattern": "dim_breathing", "color": "teal"},
    State.LISTENING: {"pattern": "solid", "color": "teal"},
    State.PROCESSING: {"pattern": "spinning", "color": "teal"},
    State.SPEAKING: {"pattern": "pulse_with_voice", "color": "teal"},
    State.MUTED: {"pattern": "solid", "color": "red"},
    State.ERROR: {"pattern": "blink", "color": "amber"},
}


class ProtocolError(Exception):
    """A message that must be rejected with an error frame, not acted on."""


@dataclass
class AudioFrame:
    kind: int
    seq: int
    session_id: int
    timestamp_ms: int
    payload: bytes

    def encode(self) -> bytes:
        return _HEADER.pack(MAGIC, PROTOCOL_VERSION, self.kind, self.seq,
                            self.session_id, self.timestamp_ms,
                            len(self.payload)) + self.payload

    @classmethod
    def decode(cls, data: bytes) -> "AudioFrame":
        if len(data) < _HEADER.size:
            raise ProtocolError("audio frame shorter than header")
        magic, ver, kind, seq, session_id, ts, length = _HEADER.unpack(
            data[:_HEADER.size])
        if magic != MAGIC:
            raise ProtocolError("bad audio frame magic")
        if ver != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version {ver}")
        if kind not in (KIND_UPLINK_AUDIO, KIND_DOWNLINK_AUDIO):
            raise ProtocolError(f"unknown audio kind {kind}")
        payload = data[_HEADER.size:]
        if len(payload) != length:
            raise ProtocolError("audio payload length mismatch")
        if length % 2:
            raise ProtocolError("PCM16 payload must be even length")
        limit = (UPLINK_FRAME_BYTES if kind == KIND_UPLINK_AUDIO
                 else DOWNLINK_FRAME_BYTES)
        if length == 0 or length > limit:
            raise ProtocolError(f"audio payload {length}B outside 1..{limit}B")
        return cls(kind, seq, session_id, ts, payload)


@dataclass
class DeviceSession:
    """Pi-side authority for one ESP32-S3 satellite's state.

    handle() takes one decoded JSON control message and returns the list of
    control messages to send back (ack / led / cancel_tts / error / pong).
    Rejected messages return an error frame and never change state, except
    where a transition is the safe response (mute, disconnect, timeout).
    """
    device_id: str = "esp32s3-main"
    state: State = State.OFFLINE
    session_id: int | None = None
    capabilities: dict = field(default_factory=dict)
    _last_control_seq: int = -1
    _last_audio_seq: int = -1
    _state_since_ms: int = 0
    _last_seen_ms: int = 0
    audio_frames_accepted: int = 0
    audio_bytes_accepted: int = 0

    # -- helpers ---------------------------------------------------------
    def _set_state(self, state: State, now_ms: int) -> dict:
        self.state = state
        self._state_since_ms = now_ms
        return {"type": "led", "state": state.value, **LED_FOR_STATE[state]}

    @staticmethod
    def _error(code: str, detail: str) -> dict:
        return {"type": "error", "code": code, "detail": detail}

    def _close_session(self) -> None:
        self.session_id = None
        self._last_audio_seq = -1

    # -- control messages -------------------------------------------------
    def handle(self, msg: dict, now_ms: int) -> list[dict]:
        mtype = msg.get("type")
        seq = msg.get("seq")
        if not isinstance(mtype, str) or not isinstance(seq, int):
            return [self._error("malformed", "type (str) and seq (int) required")]

        if mtype == "hello":
            return self._hello(msg, seq, now_ms)

        if self.state is State.OFFLINE:
            return [self._error("offline", "hello required before any message")]
        if seq <= self._last_control_seq:
            return [self._error("stale_seq",
                                f"seq {seq} <= last {self._last_control_seq}")]
        self._last_control_seq = seq
        self._last_seen_ms = now_ms

        handler = {
            "ping": self._ping,
            "wake": self._wake,
            "button": self._button,
            "end_of_speech": self._end_of_speech,
            "cancel": self._cancel,
            "mute": self._mute,
            "unmute": self._unmute,
            "tts_done": self._tts_done,
            "device_error": self._device_error,
        }.get(mtype)
        if handler is None:
            return [self._error("unknown_type", mtype)]
        return handler(msg, now_ms)

    def _hello(self, msg: dict, seq: int, now_ms: int) -> list[dict]:
        if msg.get("protocol_version") != PROTOCOL_VERSION:
            return [self._error("version",
                                f"need protocol_version={PROTOCOL_VERSION}")]
        if msg.get("device_id") != self.device_id:
            return [self._error("device_id", "unknown device")]
        # (Re)connect always lands in a clean, session-less state. A muted
        # device reconnecting must say so in hello; mute is never assumed off
        # silently after a reboot... it is reported, then honored.
        self._close_session()
        self._last_control_seq = seq
        self._last_seen_ms = now_ms
        self.capabilities = dict(msg.get("capabilities") or {})
        start = State.MUTED if msg.get("muted") else State.IDLE
        return [{"type": "hello_ack", "protocol_version": PROTOCOL_VERSION,
                 "uplink_sample_rate": UPLINK_SAMPLE_RATE,
                 "downlink_sample_rate": DOWNLINK_SAMPLE_RATE,
                 "frame_ms": FRAME_MS},
                self._set_state(start, now_ms)]

    def _ping(self, msg: dict, now_ms: int) -> list[dict]:
        return [{"type": "pong", "echo_ts_ms": msg.get("ts_ms")}]

    def _open_listening(self, session_id: int, now_ms: int) -> list[dict]:
        self.session_id = session_id
        self._last_audio_seq = -1
        return [{"type": "session_open", "session_id": session_id},
                self._set_state(State.LISTENING, now_ms)]

    def _wake(self, msg: dict, now_ms: int) -> list[dict]:
        session_id = msg.get("session_id")
        if not isinstance(session_id, int) or session_id <= 0:
            return [self._error("malformed", "wake needs positive session_id")]
        if self.state is State.MUTED:
            return [self._error("muted", "wake ignored while hardware-muted")]
        out: list[dict] = []
        if self.state is State.SPEAKING:
            # Barge-in: stop TTS first, then listen. Order matters; the ESP32
            # must flush its playback buffer before the mic session opens,
            # or the tail of our own voice lands in Whisper.
            out.append({"type": "cancel_tts", "session_id": self.session_id})
        elif self.state in (State.LISTENING, State.PROCESSING):
            out.append({"type": "cancel_session", "session_id": self.session_id})
        out += self._open_listening(session_id, now_ms)
        return out

    def _button(self, msg: dict, now_ms: int) -> list[dict]:
        # Physical button = push-to-talk wake, or stop while speaking.
        if self.state is State.SPEAKING:
            # The stop button may carry no session_id (or a stale one);
            # cancel the session the Pi knows is speaking, never None.
            old = self.session_id
            self._close_session()
            return [{"type": "cancel_tts", "session_id": old},
                    self._set_state(State.IDLE, now_ms)]
        return self._wake(msg, now_ms)

    def _end_of_speech(self, msg: dict, now_ms: int) -> list[dict]:
        if self.state is not State.LISTENING:
            return [self._error("bad_state",
                                f"end_of_speech in {self.state.value}")]
        if msg.get("session_id") != self.session_id:
            return [self._error("stale_session", "end_of_speech session mismatch")]
        return [self._set_state(State.PROCESSING, now_ms)]

    def _cancel(self, msg: dict, now_ms: int) -> list[dict]:
        # «اسكتي / وقفي» from the intent router, or ESP32-side abort.
        if self.state in (State.LISTENING, State.PROCESSING, State.SPEAKING):
            old = self.session_id
            self._close_session()
            out = []
            if self.state is State.SPEAKING:
                out.append({"type": "cancel_tts", "session_id": old})
            out.append(self._set_state(State.IDLE, now_ms))
            return out
        return [{"type": "ack", "state": self.state.value}]

    def _mute(self, msg: dict, now_ms: int) -> list[dict]:
        out = []
        if self.state is State.SPEAKING:
            out.append({"type": "cancel_tts", "session_id": self.session_id})
        self._close_session()
        out.append(self._set_state(State.MUTED, now_ms))
        return out

    def _unmute(self, msg: dict, now_ms: int) -> list[dict]:
        if self.state is not State.MUTED:
            return [{"type": "ack", "state": self.state.value}]
        return [self._set_state(State.IDLE, now_ms)]

    def _tts_done(self, msg: dict, now_ms: int) -> list[dict]:
        if self.state is not State.SPEAKING:
            return [self._error("bad_state", f"tts_done in {self.state.value}")]
        if msg.get("session_id") != self.session_id:
            return [self._error("stale_session", "tts_done session mismatch")]
        self._close_session()
        return [self._set_state(State.IDLE, now_ms)]

    def _device_error(self, msg: dict, now_ms: int) -> list[dict]:
        self._close_session()
        return [self._set_state(State.ERROR, now_ms)]

    # -- Pi-initiated transitions ------------------------------------------
    def start_speaking(self, now_ms: int) -> list[dict]:
        """Pi calls this when the first TTS frame is ready to stream."""
        if self.state is not State.PROCESSING:
            raise ProtocolError(f"start_speaking from {self.state.value}")
        return [{"type": "tts_start", "session_id": self.session_id,
                 "sample_rate": DOWNLINK_SAMPLE_RATE},
                self._set_state(State.SPEAKING, now_ms)]

    def start_announcement(self, session_id: int, now_ms: int) -> list[dict]:
        """Pi-initiated speech with no wake first: a due reminder/timer or
        a scheduled command's confirmation. Only from IDLE -- never over a
        live session, and never while hardware-muted (mute already cancels
        speech in _mute, so speaking into it would contradict that). The
        caller queues the announcement and retries when the device is idle;
        the job itself stays pending in the scheduler until claimed.
        session_id is Pi-allocated and must not collide with device wake
        session ids (the orchestrator allocates from a high range)."""
        if not isinstance(session_id, int) or session_id <= 0:
            raise ProtocolError("announcement needs positive session_id")
        if self.state is not State.IDLE:
            raise ProtocolError(
                f"start_announcement from {self.state.value}")
        self.session_id = session_id
        self._last_audio_seq = -1
        return [{"type": "tts_start", "session_id": session_id,
                 "sample_rate": DOWNLINK_SAMPLE_RATE,
                 "announcement": True},
                self._set_state(State.SPEAKING, now_ms)]

    def finish_without_reply(self, now_ms: int, reason: str) -> list[dict]:
        """Pi ends a processing session with nothing to say (e.g. empty
        transcript). Distinct from an error: back to idle, session closed."""
        if self.state is not State.PROCESSING:
            raise ProtocolError(
                f"finish_without_reply from {self.state.value}")
        old = self.session_id
        self._close_session()
        return [{"type": "session_aborted", "session_id": old,
                 "reason": reason},
                self._set_state(State.IDLE, now_ms)]

    def fail_processing(self, now_ms: int, code: str) -> list[dict]:
        """Pi-side pipeline failure while processing (ASR/TTS crash).
        Goes to ERROR so the LED shows it; check_timeouts recovers to idle.
        The exception detail stays on the Pi, never sent to the device."""
        if self.state is not State.PROCESSING:
            raise ProtocolError(f"fail_processing from {self.state.value}")
        old = self.session_id
        self._close_session()
        return [{"type": "error", "code": code, "session_id": old},
                self._set_state(State.ERROR, now_ms)]

    def disconnect(self, now_ms: int) -> list[dict]:
        self._close_session()
        return [self._set_state(State.OFFLINE, now_ms)]

    def check_timeouts(self, now_ms: int) -> list[dict]:
        """Call periodically; returns frames to send (possibly empty)."""
        if self.state is State.OFFLINE:
            return []
        if now_ms - self._last_seen_ms > HEARTBEAT_TIMEOUT_MS:
            return self.disconnect(now_ms)
        age = now_ms - self._state_since_ms
        if self.state is State.LISTENING and age > LISTENING_TIMEOUT_MS:
            self._close_session()
            return [{"type": "session_timeout", "was": "listening"},
                    self._set_state(State.IDLE, now_ms)]
        if self.state is State.PROCESSING and age > PROCESSING_TIMEOUT_MS:
            self._close_session()
            return [{"type": "session_timeout", "was": "processing"},
                    self._set_state(State.ERROR, now_ms)]
        if self.state is State.ERROR and age > 3_000:
            return [self._set_state(State.IDLE, now_ms)]
        return []

    # -- audio --------------------------------------------------------------
    def accept_audio(self, frame: AudioFrame) -> None:
        """Validate one uplink frame. Raises ProtocolError if it must be
        dropped; dropped audio is never buffered or transcribed."""
        if frame.kind != KIND_UPLINK_AUDIO:
            raise ProtocolError("downlink frame on uplink path")
        if self.state is State.MUTED:
            raise ProtocolError("audio while hardware-muted")
        if self.state is not State.LISTENING:
            raise ProtocolError(f"audio before wake / in {self.state.value}")
        if frame.session_id != self.session_id:
            raise ProtocolError("audio for stale session")
        if frame.seq <= self._last_audio_seq:
            raise ProtocolError("duplicate/out-of-order audio seq")
        self._last_audio_seq = frame.seq
        self.audio_frames_accepted += 1
        self.audio_bytes_accepted += len(frame.payload)
