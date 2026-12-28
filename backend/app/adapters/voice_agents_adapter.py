"""Sarvam Voice Agents (Samvaad) adapter: play one recording to an agent and check its reply.

Contract: ``AsyncSamvaadAgent`` of ``sarvam-conv-ai-sdk`` 1.1.1, in either ``chat`` mode
(``send_voice_note``) or ``call`` mode (streaming PCM chunks via ``send_audio``). Both modes
run headlessly without PyAudio or audio hardware:

- Audio is raw 16-bit mono PCM without a WAV header, at the configured sample rate (16 kHz or
  48 kHz).
- The SDK sends the interaction start message itself.
- In ``chat`` mode, ``send_voice_note`` sends one ``client.media.audio`` message.
  ``text_callback`` receives the transcription of the note first and then the agent's reply,
  without saying which is which. Only ``transcript_callback`` messages name the speaker.
- In ``call`` mode, ``send_audio`` streams ``client.media.audio_chunk`` frames followed by
  short trailing silence so server VAD detects end-of-speech. The agent's audio arrives on
  ``audio_callback`` and transcripts/text arrive on ``transcript_callback`` / ``text_callback``.
- No event marks the end of a reply, and the SDK does not pass ``interaction_end`` on. A
  reply is therefore finished when a complete message has arrived, none is still streaming
  and nothing follows for ``settle_s``, or when the server disconnects after a message.
- The API key is sent once, as ``X-API-Key`` to ``apps.sarvam.ai``, to get a signed WebSocket
  URL. Voice Agents keys are managed in the settings of the Voice Agents dashboard, so the key
  has its own variable. ``SARVAM_API_KEY`` is never used here, not even as a fallback.
"""

import array
import asyncio
import base64
import binascii
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
import contextlib
from dataclasses import asdict, dataclass, field
import io
import json
import logging
import math
import os
import re
import time
from typing import Any
import wave

from pydantic import SecretStr
from sarvam_conv_ai_sdk import AsyncSamvaadAgent, InteractionConfig, InteractionType
import sarvam_conv_ai_sdk.conversation as _sdk_conversation
from sarvam_conv_ai_sdk.messages.types import UserIdentifierType
from sarvamai.core.api_error import ApiError
from websockets.exceptions import InvalidURI, WebSocketException

from app.metrics.numeric import evaluate_numeric_preservation
from app.metrics.schema import EvaluationRecord
from app.phase1_workflow import Evaluation

from .base import ProviderError
from .sarvam_common import has_response
from .sarvam_stt import classify_exception, elapsed_ms, provider_error


API_KEY_VARIABLE = "SARVAM_VOICE_AGENT_API_KEY"
ID_VARIABLES = {
    "org_id": "SARVAM_VOICE_AGENT_ORG_ID",
    "workspace_id": "SARVAM_VOICE_AGENT_WORKSPACE_ID",
    "app_id": "SARVAM_VOICE_AGENT_APP_ID",
}
VERSION_VARIABLE = "SARVAM_VOICE_AGENT_VERSION"
INTERACTION_TYPE_VARIABLE = "SARVAM_VOICE_AGENT_INTERACTION_TYPE"
INTERACTION_TYPES = (InteractionType.CHAT.value, InteractionType.CALL.value)
REQUIRED_VARIABLES = (API_KEY_VARIABLE, *ID_VARIABLES.values())
ENV_VARIABLES = (*REQUIRED_VARIABLES, VERSION_VARIABLE, INTERACTION_TYPE_VARIABLE)

# The SDK documents 48 kHz for voice notes. Its own check of the rate has no effect.
VOICE_NOTE_SAMPLE_RATE = 48000
CALL_SAMPLE_RATE = 16000
SAMPLE_RATES = (16000, 48000)

_STOP_TIMEOUT_S = 10.0
# These loggers can write signed URLs, account IDs and transcripts.
_SDK_LOGGERS = ("sarvam_conv_ai_sdk.conversation", "httpx", "websockets.client")


class VoiceAgentConfigError(ValueError):
    """The configuration is incomplete or invalid. The message names variables, never values."""


@dataclass(frozen=True)
class VoiceAgentConfig:
    """Credentials and agent identity. Private values are left out of ``repr``."""

    api_key: SecretStr = field(repr=False)
    org_id: str = field(repr=False)
    workspace_id: str = field(repr=False)
    app_id: str = field(repr=False)
    version: int | None = None
    interaction_type: InteractionType = InteractionType.CHAT

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "VoiceAgentConfig":
        """Read the process environment. Without a version, Sarvam uses the latest committed one."""
        environ = os.environ if environ is None else environ
        values = {name: environ.get(name, "").strip() for name in ENV_VARIABLES}
        problems = [f"{name} is not set" for name in REQUIRED_VARIABLES if not values[name]]
        # The IDs become parts of a URL path.
        problems += [
            f"{name} is not a valid ID"
            for name in ID_VARIABLES.values()
            if values[name] and (re.search(r"[\s/\\?#%]", values[name]) or values[name] in (".", ".."))
        ]
        version = values[VERSION_VARIABLE]
        if version and not re.fullmatch(r"[1-9][0-9]{0,8}", version):
            problems.append(f"{VERSION_VARIABLE} is not a positive whole number")
        interaction_type = values[INTERACTION_TYPE_VARIABLE]
        if interaction_type and interaction_type not in INTERACTION_TYPES:
            problems.append(f"{INTERACTION_TYPE_VARIABLE} must be 'chat' or 'call'")
        if problems:
            raise VoiceAgentConfigError("; ".join(problems) + ".")
        return cls(
            api_key=SecretStr(values[API_KEY_VARIABLE]),
            version=int(version) if version else None,
            interaction_type=InteractionType(interaction_type) if interaction_type else InteractionType.CHAT,
            **{name: values[variable] for name, variable in ID_VARIABLES.items()},
        )


@dataclass(frozen=True)
class VoiceNote:
    """Raw 16-bit mono PCM and the rate of the WAV file that it came from."""

    pcm: bytes = field(repr=False)
    sample_rate: int
    source_sample_rate: int
    duration_s: float


def _resample(samples: array.array, source: int, target: int) -> array.array:
    """Change the sample rate with a windowed-sinc low-pass filter."""
    divisor = math.gcd(source, target)
    up, down = target // divisor, source // divisor
    cutoff = min(1.0, target / source)
    half = math.ceil(16 / cutoff)
    filters = []
    for phase in range(up):
        weights = []
        for k in range(1 - half, half + 1):
            x = phase / up - k
            angle = math.pi * cutoff * x
            sinc = math.sin(angle) / angle if angle else 1.0
            weights.append(sinc * (0.5 + 0.5 * math.cos(math.pi * x / half)))
        total = sum(weights)
        filters.append([weight / total for weight in weights])
    padded = [0] * half + samples.tolist() + [0] * half
    output = array.array("h")
    for index in range(len(samples) * up // down):
        position, phase = divmod(index * down, up)
        value = round(math.sumprod(padded[position + 1 : position + 1 + 2 * half], filters[phase]))
        output.append(max(-32768, min(32767, value)))
    return output


def load_voice_note(wav: bytes, sample_rate: int = VOICE_NOTE_SAMPLE_RATE) -> VoiceNote:
    """Read a 16-bit mono PCM WAV file and resample it if its rate is not ``sample_rate``.

    Raises ``ValueError`` for any other format; channels and sample size are never converted.
    """
    if sample_rate not in SAMPLE_RATES:
        raise ValueError(f"The sample rate must be one of {SAMPLE_RATES}.")
    try:
        with wave.open(io.BytesIO(wav)) as audio:
            channels, width, source_rate, frames = audio.getparams()[:4]
            pcm = audio.readframes(frames)
    except (wave.Error, EOFError):
        raise ValueError("The audio is not a PCM WAV file.") from None
    if channels != 1 or width != 2:
        raise ValueError(f"The audio must be mono with 16-bit samples, not {channels} channels with {width * 8} bits.")
    if not frames or len(pcm) != frames * width:
        raise ValueError("The audio is empty or cut off.")
    if source_rate != sample_rate:
        pcm = _resample(array.array("h", pcm), source_rate, sample_rate).tobytes()
    return VoiceNote(pcm, sample_rate, source_rate, frames / source_rate)


@dataclass(frozen=True)
class VoiceSession:
    """Outcome of one conversation.

    Attributes:
        user_transcript: What the agent's speech recognition heard, or None.
        agent_transcript: The reply after the voice note, or None. After an error it may be partial.
        greeting: What the agent said before the voice note, or None.
        interaction_id: Set once Sarvam has confirmed the interaction.
        completion: ``reply_completed`` or ``server_disconnected``, or None on failure.
        latency_ms: Time from sending the voice note to the first complete reply message, or None.
        session_ms: Time from connecting to the end of the conversation.
        metadata: Audio details, agent version and session events. It has no account IDs. After
            a failure, ``failed_step`` is ``signed_url``, ``websocket`` or ``conversation``, and
            ``error_code`` is the code that Sarvam sent, if it is safe to keep.
        error: Set if the session failed.
        execution_mode: ``live`` or ``offline_fixture``.
    """

    user_transcript: str | None
    agent_transcript: str | None
    greeting: str | None
    interaction_id: str | None
    completion: str | None
    latency_ms: float | None
    session_ms: float
    metadata: Mapping[str, Any]
    error: ProviderError | None
    execution_mode: str


@contextlib.contextmanager
def _silent_sdk_logs() -> Iterator[None]:
    loggers = [logging.getLogger(name) for name in _SDK_LOGGERS]
    states = [logger.disabled for logger in loggers]
    for logger in loggers:
        logger.disabled = True
    try:
        yield
    finally:
        for logger, state in zip(loggers, states):
            logger.disabled = state


@contextlib.contextmanager
def _observe_sdk_parse_errors(talk: "_Conversation") -> Iterator[None]:
    """Record sanitized message types if the SDK's parser rejects a server frame."""
    original = _sdk_conversation.parse_server_message

    def wrapped(data: dict[str, Any]) -> Any:
        try:
            return original(data)
        except ValueError:
            raw_type = data.get("type") if isinstance(data, dict) else None
            safe_type = raw_type if isinstance(raw_type, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", raw_type) else "unknown"
            talk._update(f"sdk.parse_error:{safe_type}")
            raise

    _sdk_conversation.parse_server_message = wrapped
    try:
        yield
    finally:
        _sdk_conversation.parse_server_message = original


def _error_response(exception: BaseException) -> Any | None:
    """Return the HTTP response that caused an exception, if there is one."""
    # The SDK replaces an HTTP status error with a plain Exception, which keeps it as context.
    for candidate in (exception, exception.__context__):
        response = getattr(candidate, "response", None)
        if isinstance(getattr(response, "status_code", None), int):
            return response
    return None


def _error_code(exception: BaseException, private: tuple[str, ...]) -> str | None:
    """Return the error code of a response body. Other text of the body is never copied."""
    response = _error_response(exception)
    # httpx calls the body ``content``, websockets calls it ``body``.
    content = getattr(response, "content", None) or getattr(response, "body", None)
    try:
        body = json.loads(content or b"")
    except ValueError:
        return None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    code = body.get("code") if isinstance(body, dict) else None
    # Codes are plain words. Anything with digits or a private value could be a key or an ID.
    if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z_]{1,64}", code):
        return None
    return None if any(value in code or code in value for value in private) else code


def _classify(exception: BaseException) -> ProviderError:
    """Map an SDK, HTTP or WebSocket exception to a sanitized error."""
    response = _error_response(exception)
    if response is not None:
        return classify_exception(ApiError(status_code=response.status_code))
    if isinstance(exception, (KeyError, json.JSONDecodeError, InvalidURI)):
        return provider_error("invalid_response")
    if isinstance(exception, WebSocketException) or (
        isinstance(exception, OSError) and not isinstance(exception, TimeoutError)
    ):
        return provider_error("connection")
    return classify_exception(exception)


class _Conversation:
    """Collects the SDK callbacks of one session."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.sent_at: float | None = None
        self.replied_at: float | None = None
        self.connected = False
        self.disconnected = False
        self.stream_failed = False
        self.malformed_messages = 0
        self.audio_chunks_received = 0
        self.audio_bytes_received = 0
        self.audio_chunks_sent = 0
        self.audio_bytes_sent = 0
        self.leading_silence_chunks_sent = 0
        self.speech_chunks_sent = 0
        self.trailing_silence_chunks_sent = 0
        self.silence_chunks_sent = 0
        self.close_code: int | None = None
        self.close_reason: str | None = None
        self.step = "signed_url"
        self.error_code: str | None = None
        self.events: list[dict[str, Any]] = []
        self._texts: list[str] = []
        self._turns: list[tuple[str, str]] = []
        self._chunks: list[str] = []
        self._audio_streaming = False
        self._first_text = self._first_turn = 0
        self._activity = 0
        self._changed = asyncio.Event()

    @property
    def ended(self) -> bool:
        return self.disconnected or self.stream_failed

    def _update(self, event_type: str) -> None:
        self.events.append({"type": event_type, "at_ms": round(elapsed_ms(self.started), 1)})
        if self.sent_at is not None and self.replied_at is None and self.has_reply():
            self.replied_at = time.perf_counter()
        self._activity += 1
        self._changed.set()

    async def on_event(self, event: Any) -> None:
        event_type = str(getattr(event, "type", "unknown"))
        self.connected = self.connected or event_type == "server.action.interaction_connected"
        self._update(event_type)

    async def on_transcript(self, message: Any) -> None:
        role, text = getattr(message, "role", None), getattr(message, "content", None)
        if role not in ("user", "bot") or not isinstance(text, str):
            self.malformed_messages += 1
            return
        turn = (str(role), text)
        if text.strip() and self._turns[-1:] != [turn]:
            self._turns.append(turn)
        self._update(f"transcript.{role}")

    async def on_text(self, message: Any) -> None:
        text, status = getattr(message, "text", None), getattr(message, "status", None)
        if not isinstance(text, str) or status not in (None, "pending", "completed", "failed"):
            self.malformed_messages += 1
            return
        if status == "pending":
            self._chunks.append(text)
        elif status == "failed":
            self.stream_failed = True
        else:
            streamed = "".join(self._chunks)
            if status == "completed" and text != streamed:
                text = streamed + text
            if status == "completed" or text == streamed:
                self._chunks.clear()
            # A message can arrive both in chunks and as a whole.
            if text.strip() and self._texts[-1:] != [text]:
                self._texts.append(text)
        self._update(f"text.{status or 'message'}")

    async def on_audio(self, message: Any) -> None:
        audio_base64, status = getattr(message, "audio_base64", None), getattr(message, "status", None)
        if not isinstance(audio_base64, str) or status not in (None, "pending", "completed", "failed"):
            self.malformed_messages += 1
            return
        if status == "failed":
            self.stream_failed = True
        else:
            self.audio_chunks_received += 1
            if audio_base64:
                with contextlib.suppress(binascii.Error, ValueError):
                    self.audio_bytes_received += len(base64.b64decode(audio_base64, validate=True))
            self._audio_streaming = status == "pending"
        self._update(f"audio.{status or 'chunk'}")

    async def watch_disconnect(self, agent: Any) -> None:
        await agent.wait_for_disconnect()
        self.disconnected = True
        self._update("disconnected")

    def mark_sent(self) -> None:
        self._first_text, self._first_turn = len(self._texts), len(self._turns)
        self._audio_streaming = False
        self.sent_at = time.perf_counter()

    def greeting(self) -> str | None:
        turns = [text for role, text in self._turns[: self._first_turn] if role == "bot"]
        return "\n".join(turns or self._texts[: self._first_text]) or None

    def transcripts(self) -> tuple[str | None, str | None]:
        """Return the user's and the agent's text since the voice note.

        Named speakers are used if the server sent them. Otherwise the first text is the
        transcription of the note, which is the order that the SDK documents.
        """
        texts = self._texts[self._first_text :]
        turns = self._turns[self._first_turn :]
        user = [text for role, text in turns if role == "user"]
        agent = [text for role, text in turns if role == "bot"]
        if user:
            texts = [text for text in texts if text not in user]
        elif texts and texts[0] not in agent:
            user, texts = texts[:1], texts[1:]
        return "\n".join(user) or None, "\n".join(agent or texts) or None

    def has_greeting(self) -> bool:
        return (
            (bool(self._texts or self._turns) or self.audio_chunks_received > 0)
            and not self._chunks
            and not self._audio_streaming
        )

    def has_reply(self) -> bool:
        """Whether a complete reply message has arrived and no other is still streaming."""
        return (
            self.sent_at is not None
            and not self._chunks
            and not self._audio_streaming
            and self.transcripts()[1] is not None
        )

    async def wait_for(self, condition: Callable[[], bool]) -> None:
        """Return when ``condition`` holds or the session has ended."""
        while not condition() and not self.ended:
            self._changed.clear()
            await self._changed.wait()

    async def wait_for_reply(self, settle_s: float) -> None:
        """Return when a reply is complete and quiet, or the session has ended."""
        await self.wait_for(self.has_reply)
        while not self.ended:
            seen = self._activity
            try:
                async with asyncio.timeout(settle_s):
                    await self.wait_for(lambda: self._activity != seen)
            except TimeoutError:
                if self.has_reply():
                    return


class VoiceAgentsAdapter:
    """Hold one headless conversation per call; failures are returned, not raised.

    ``connect_timeout_s`` covers everything up to Sarvam's confirmation of the interaction,
    and ``response_timeout_s`` the whole reply. Before the voice note is sent, the adapter
    waits up to ``greeting_timeout_s`` for a greeting, so that it is not taken for the
    transcription. A session with an injected ``agent_factory`` counts as
    ``offline_fixture`` unless ``execution_mode`` says otherwise.
    """

    def __init__(
        self,
        config: VoiceAgentConfig | None = None,
        *,
        user_identifier: str = "bhashabench",
        connect_timeout_s: float = 20.0,
        greeting_timeout_s: float = 5.0,
        response_timeout_s: float = 60.0,
        settle_s: float = 3.0,
        audio_chunk_ms: int = 20,
        call_leading_silence_s: float = 4.5,
        trailing_silence_s: float = 0.5,
        agent_factory: Callable[..., Any] | None = None,
        execution_mode: str | None = None,
    ) -> None:
        if execution_mode not in (None, "live", "offline_fixture"):
            raise ValueError("execution_mode must be 'live' or 'offline_fixture'.")
        if agent_factory is None and execution_mode == "offline_fixture":
            raise ValueError("offline_fixture mode needs an injected agent_factory.")
        if audio_chunk_ms <= 0:
            raise ValueError("audio_chunk_ms must be positive.")
        if call_leading_silence_s < 0:
            raise ValueError("call_leading_silence_s must not be negative.")
        if trailing_silence_s < 0:
            raise ValueError("trailing_silence_s must not be negative.")
        self.config = config or VoiceAgentConfig.from_env()
        self.user_identifier = user_identifier
        self.connect_timeout_s = connect_timeout_s
        self.greeting_timeout_s = greeting_timeout_s
        self.response_timeout_s = response_timeout_s
        self.settle_s = settle_s
        self.audio_chunk_ms = audio_chunk_ms
        self.call_leading_silence_s = call_leading_silence_s
        self.trailing_silence_s = trailing_silence_s
        self.agent_factory = agent_factory or AsyncSamvaadAgent
        self.execution_mode = execution_mode or ("offline_fixture" if agent_factory else "live")

    async def converse(self, note: VoiceNote) -> VoiceSession:
        """Send ``note`` to the agent and collect its reply."""
        if self.config.interaction_type == InteractionType.CALL and note.sample_rate != CALL_SAMPLE_RATE:
            resampled = _resample(array.array("h", note.pcm), note.sample_rate, CALL_SAMPLE_RATE).tobytes()
            note = VoiceNote(resampled, CALL_SAMPLE_RATE, note.source_sample_rate, note.duration_s)
        talk = _Conversation()
        agent = None
        error = None
        with _silent_sdk_logs(), _observe_sdk_parse_errors(talk):
            try:
                agent = self.agent_factory(
                    api_key=self.config.api_key,
                    config=InteractionConfig(
                        user_identifier_type=UserIdentifierType.CUSTOM,
                        user_identifier=self.user_identifier,
                        org_id=self.config.org_id,
                        workspace_id=self.config.workspace_id,
                        app_id=self.config.app_id,
                        version=self.config.version,
                        interaction_type=self.config.interaction_type,
                        sample_rate=note.sample_rate,
                    ),
                    audio_interface=None,
                    audio_callback=talk.on_audio,
                    text_callback=talk.on_text,
                    event_callback=talk.on_event,
                    transcript_callback=talk.on_transcript,
                )
                error = await self._talk(agent, talk, note)
            except Exception as exception:
                error = self._failure(exception, talk)
            finally:
                session_ms = elapsed_ms(talk.started)
                if agent is not None:
                    # A failed cleanup does not change the result.
                    with contextlib.suppress(Exception):
                        async with asyncio.timeout(_STOP_TIMEOUT_S):
                            await agent.stop()

        user, reply = talk.transcripts() if talk.sent_at is not None else (None, None)
        completion = None
        if error is None:
            completion = "server_disconnected" if talk.disconnected else "reply_completed"
        return VoiceSession(
            user_transcript=user,
            agent_transcript=reply,
            greeting=talk.greeting(),
            interaction_id=agent.get_interaction_id() if agent is not None else None,
            completion=completion,
            latency_ms=None if talk.replied_at is None else (talk.replied_at - talk.sent_at) * 1000,
            session_ms=session_ms,
            metadata={
                "agent_version": self.config.version,
                "interaction_type": self.config.interaction_type.value,
                "audio": {name: value for name, value in vars(note).items() if name != "pcm"},
                "audio_chunks_received": talk.audio_chunks_received,
                "audio_bytes_received": talk.audio_bytes_received,
                "call_leading_silence_s": self.call_leading_silence_s,
                "leading_silence_chunks_sent": talk.leading_silence_chunks_sent,
                "speech_chunks_sent": talk.speech_chunks_sent,
                "trailing_silence_chunks_sent": talk.trailing_silence_chunks_sent,
                "audio_chunks_sent": talk.audio_chunks_sent,
                "audio_bytes_sent": talk.audio_bytes_sent,
                "silence_chunks_sent": talk.silence_chunks_sent,
                "close_code": talk.close_code,
                "close_reason": talk.close_reason,
                "malformed_messages": talk.malformed_messages,
                "events": talk.events,
                "failed_step": talk.step if error else None,
                "error_code": talk.error_code,
            },
            error=error,
            execution_mode=self.execution_mode,
        )

    def _failure(self, exception: BaseException, talk: _Conversation) -> ProviderError:
        config = self.config
        private = (config.api_key.get_secret_value(), config.org_id, config.workspace_id, config.app_id)
        talk.error_code = _error_code(exception, private)
        return _classify(exception)

    async def _talk(self, agent: Any, talk: _Conversation, note: VoiceNote) -> ProviderError | None:
        """Run the conversation. Return the error of a session that ended without a reply."""
        watcher = None
        ws_ref: Any = None
        agent_start_ms: float | None = None
        try:
            try:
                async with asyncio.timeout(self.connect_timeout_s):
                    await agent.start()
                    agent_start_ms = round(elapsed_ms(talk.started), 1)
                    talk.step = "websocket"
                    watcher = asyncio.create_task(talk.watch_disconnect(agent))
                    # An open socket is not enough in chat mode: Sarvam must also accept the interaction.
                    if self.config.interaction_type == InteractionType.CALL:
                        await self._wait_for_call_connect(agent, talk)
                    else:
                        await talk.wait_for(lambda: talk.connected)
                    ws_ref = getattr(agent, "_ws", None)
            except BaseException:
                if not talk.connected and not (
                    self.config.interaction_type == InteractionType.CALL and not talk.ended and agent.is_connected()
                ):
                    if agent_start_ms is not None:
                        talk.events.append({"type": "agent_start_returned", "at_ms": agent_start_ms})
                    is_connected = getattr(agent, "is_connected", None)
                    ws_state = "ws_connected" if callable(is_connected) and is_connected() else "ws_not_connected"
                    talk.events.append({"type": ws_state, "at_ms": round(elapsed_ms(talk.started), 1)})
                raise
            if talk.connected or (
                self.config.interaction_type == InteractionType.CALL and not talk.ended and agent.is_connected()
            ):
                talk.step = "conversation"
            if not talk.ended:
                if self.config.interaction_type == InteractionType.CALL:
                    if not agent.is_connected():
                        raise TimeoutError()
                    talk.mark_sent()
                    await self._send_call_audio(agent, talk, note)
                else:
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(self.greeting_timeout_s):
                            await talk.wait_for(talk.has_greeting)
                    if not talk.ended:
                        talk.mark_sent()
                        await agent.send_voice_note(note.pcm, transcribe=True)
                if not talk.ended:
                    async with asyncio.timeout(self.response_timeout_s):
                        await talk.wait_for_reply(self.settle_s)
        finally:
            if watcher is not None:
                watcher.cancel()
            self._record_close_details(ws_ref or getattr(agent, "_ws", None), talk)
        if talk.stream_failed:
            return provider_error("provider_error")
        if self.config.interaction_type == InteractionType.CALL and talk.disconnected:
            if talk.close_code == 1000 and talk.sent_at is not None and all(talk.transcripts()):
                return None
            return await self._disconnect_error(agent, talk)
        if talk.has_reply():
            return None
        return await self._disconnect_error(agent, talk)

    async def _wait_for_call_connect(self, agent: Any, talk: _Conversation) -> None:
        """Wait for WebSocket open in call mode, aborting early if the socket closes."""
        connect_task = asyncio.create_task(agent.wait_for_connect(timeout=self.connect_timeout_s))
        ended_task = asyncio.create_task(talk.wait_for(lambda: talk.ended))
        try:
            done, pending = await asyncio.wait(
                {connect_task, ended_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if connect_task in done and not connect_task.result() and not talk.ended:
                raise TimeoutError()
        except BaseException:
            for task in (connect_task, ended_task):
                if not task.done():
                    task.cancel()
            raise

    def _record_close_details(self, ws: Any, talk: _Conversation) -> None:
        """Capture sanitized WebSocket close code and reason if available."""
        if ws is None:
            return
        code = getattr(ws, "close_code", None)
        if isinstance(code, int):
            talk.close_code = code
        reason = getattr(ws, "close_reason", None)
        if isinstance(reason, str) and reason.strip():
            private = (
                self.config.api_key.get_secret_value(),
                self.config.org_id,
                self.config.workspace_id,
                self.config.app_id,
            )
            cleaned = re.sub(r"https?://\S+|wss?://\S+", "[redacted-url]", reason.strip())[:120]
            if not any(value and value in cleaned for value in private):
                talk.close_reason = cleaned

    async def _send_call_audio(self, agent: Any, talk: _Conversation, note: VoiceNote) -> None:
        """Stream leading silence, 16-bit mono PCM speech chunks, and trailing silence."""
        chunk_samples = max(1, note.sample_rate * self.audio_chunk_ms // 1000)
        chunk_bytes = chunk_samples * 2
        chunk_interval_s = chunk_samples / note.sample_rate
        silence_chunk = b"\x00" * chunk_bytes

        talk.events.append({"type": "call_audio.started", "at_ms": round(elapsed_ms(talk.started), 1)})
        try:
            if self.call_leading_silence_s > 0:
                leading_chunks = math.ceil(round(self.call_leading_silence_s / chunk_interval_s, 9))
                for _ in range(leading_chunks):
                    if talk.ended:
                        return
                    await agent.send_audio(silence_chunk)
                    talk.leading_silence_chunks_sent += 1
                    talk.audio_chunks_sent += 1
                    talk.audio_bytes_sent += len(silence_chunk)
                    await asyncio.sleep(chunk_interval_s)

            for offset in range(0, len(note.pcm), chunk_bytes):
                if talk.ended:
                    return
                if offset == 0:
                    talk.events.append({"type": "call_audio.speech_started", "at_ms": round(elapsed_ms(talk.started), 1)})
                chunk = note.pcm[offset : offset + chunk_bytes]
                await agent.send_audio(chunk)
                talk.speech_chunks_sent += 1
                talk.audio_chunks_sent += 1
                talk.audio_bytes_sent += len(chunk)
                await asyncio.sleep(chunk_interval_s)

            if self.trailing_silence_s > 0 and not talk.ended:
                trailing_chunks = math.ceil(round(self.trailing_silence_s / chunk_interval_s, 9))
                for _ in range(trailing_chunks):
                    if talk.ended:
                        return
                    await agent.send_audio(silence_chunk)
                    talk.trailing_silence_chunks_sent += 1
                    talk.silence_chunks_sent += 1
                    talk.audio_chunks_sent += 1
                    talk.audio_bytes_sent += len(silence_chunk)
                    await asyncio.sleep(chunk_interval_s)
        finally:
            talk.events.append({"type": "call_audio.completed", "at_ms": round(elapsed_ms(talk.started), 1)})

    async def _disconnect_error(self, agent: Any, talk: _Conversation) -> ProviderError:
        """Explain a disconnection. Only the SDK's private background task knows the reason."""
        task = getattr(agent, "_ws_task", None)
        if isinstance(task, asyncio.Task):
            await asyncio.wait({task}, timeout=1.0)
            if task.done() and not task.cancelled() and task.exception() is not None:
                return self._failure(task.exception(), talk)
        return provider_error("connection")


def evaluate_voice_session(
    input_id: str, reference: str, session: VoiceSession, *, language: str
) -> Evaluation | None:
    """Score a session, or return None for a live one that Sarvam never answered.

    ``reference`` is the text spoken in the recording. Its dates, amounts and numbers are
    what the reply must keep; the wording is not compared. ``status`` says whether the
    session worked, and the ``numeric_*`` scores whether the information survived.

    There are no scores if the reply has an expected value that is missing from the user
    transcript: then the two texts may be mixed up, and the score could be a false success.
    A repeated value lowers ``numeric_precision`` but is not listed as unexpected.
    """
    if session.execution_mode == "live" and session.interaction_id is None and not has_response(session.error):
        return None
    scores = evaluate_numeric_preservation(reference, session.agent_transcript or "", language)
    heard = evaluate_numeric_preservation(reference, session.user_transcript or "", language).hypothesis_entities
    expected, replied = scores.reference_entities, scores.hypothesis_entities
    preserved = expected & replied

    not_scored = None
    if session.error is not None:
        not_scored = "The session failed."
    elif not expected:
        not_scored = "The reference has no dates, amounts or numbers."
    elif preserved.keys() - heard.keys():
        not_scored = "The reply has expected values that are missing from the user transcript."

    metrics: dict[str, Any] = {
        "interaction_id": session.interaction_id,
        "agent_version": session.metadata.get("agent_version"),
        "completion": session.completion,
        "latency_ms": session.latency_ms,
        "session_ms": session.session_ms,
        "error_kind": session.error.kind if session.error else None,
        "error_status_code": session.error.status_code if session.error else None,
        "error_code": session.metadata.get("error_code"),
        "failed_step": session.metadata.get("failed_step"),
        "expected_entities": dict(expected),
        "heard_entities": dict(heard),
        "not_scored": not_scored,
    }
    checks: dict[str, bool] = {}
    if not_scored is None:
        metrics |= {
            "numeric_precision": scores.precision,
            "numeric_recall": scores.recall,
            "numeric_f1": scores.f1,
            "numeric_exact_match": scores.exact_match,
            "preserved_entities": dict(preserved),
            "missing_entities": dict(expected - replied),
            "unexpected_entities": dict(Counter({key: n for key, n in replied.items() if key not in expected})),
        }
        checks["expected_entities_preserved"] = not expected - replied
    record = EvaluationRecord(
        product="voice_agents",
        capability="conversation",
        input_id=input_id,
        language=language,
        evaluation_type="numeric_preservation",
        metrics=metrics,
        status="failed" if session.error else "completed",
        evidence_path=None,
        mode=session.execution_mode,
    )
    evidence = {"reference": reference, **asdict(session)}
    return Evaluation(record, evidence, checks)
