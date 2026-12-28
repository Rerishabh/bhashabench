"""Offline tests of the Voice Agents adapter. The real SDK runs against an in-memory server."""

import array
import asyncio
import base64
import io
import json
import logging
import math
from types import SimpleNamespace
import wave

import httpx
import pytest
from sarvam_conv_ai_sdk import AsyncSamvaadAgent, InteractionType
import websockets
from websockets.exceptions import ConnectionClosedOK, InvalidStatus
from websockets.protocol import State

from app.adapters import sarvam_stt, voice_agents_adapter as voice
from app.metrics.schema import EvaluationRecord


KEY, ORG, WORKSPACE, APP, TOKEN = "dummy-key", "dummy-org", "dummy-workspace", "dummy-app", "dummy-token"
STANDARD_KEY = "dummy-standard-key"
PRIVATE = (KEY, ORG, WORKSPACE, APP, TOKEN, STANDARD_KEY)
ENV = {
    "SARVAM_VOICE_AGENT_API_KEY": KEY,
    "SARVAM_VOICE_AGENT_ORG_ID": ORG,
    "SARVAM_VOICE_AGENT_WORKSPACE_ID": WORKSPACE,
    "SARVAM_VOICE_AGENT_APP_ID": APP,
}
REFERENCE = "आपका order 25 December को deliver होगा और total amount 1499 रुपये है।"
HEARD = "आपका order 25 December को deliver होगा और total amount ₹1499 है।"
REPLY = "जी, delivery 25 दिसंबर को है और total ₹1,499 है।"
NOTE = voice.VoiceNote(b"\x01\x00" * 480, 48000, 22050, 0.01)
CONNECTED = {"type": "server.action.interaction_connected", "reference_id": "ref-1", "interaction_id": "int-1"}
CLOSE = object()


def text(content, status=None):
    kind = "text" if status is None else "text_chunk"
    return {"type": f"server.media.{kind}", "text": content} | ({"status": status} if status else {})


def transcript(role, content):
    return {"type": "server.event.transcription", "role": role, "content": content}


def audio_chunk(data=b"\x02\x00" * 160, status="completed", sample_rate=16000):
    return {
        "type": "server.media.audio_chunk",
        "audio_base64": base64.b64encode(data).decode("ascii"),
        "format": "audio/wav",
        "sample_rate": sample_rate,
        "status": status,
    }


class Server:
    """Answers the signed-URL request and plays the agent. It also acts as the WebSocket."""

    def __init__(self, monkeypatch):
        self.on_connect = [CONNECTED]
        self.on_note = [text(HEARD), text(REPLY)]
        self.on_audio_chunk = []
        self.url_response = httpx.Response(200, json={"url": f"wss://agent.invalid/ws?token={TOKEN}", "reference_id": "r"})
        self.connect_error = None
        self.requests, self.sent = [], []
        self.closed = 0
        client = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda: client(transport=httpx.MockTransport(self.handle)))
        monkeypatch.setattr(websockets, "connect", self.connect)

    def handle(self, request):
        self.requests.append(request)
        if isinstance(self.url_response, Exception):
            raise self.url_response
        return self.url_response

    def connect(self, url):
        self.url = url
        return self

    async def __aenter__(self):
        if self.connect_error:
            raise self.connect_error
        self.state = State.OPEN
        self.queue = asyncio.Queue()
        return self

    async def __aexit__(self, *_):
        await self.close()

    def push(self, messages):
        for message in messages:
            self.queue.put_nowait(message)

    async def send(self, message):
        message = json.loads(message)
        self.sent.append(message)
        if message["type"] == "client.action.interaction_start":
            self.push(self.on_connect)
        elif message["type"] == "client.media.audio":
            self.push(self.on_note)
        elif message["type"] == "client.media.audio_chunk":
            if self.on_audio_chunk:
                self.push(self.on_audio_chunk)
                self.on_audio_chunk = []

    async def recv(self):
        message = await self.queue.get()
        if message is CLOSE:
            self.state = State.CLOSED
            raise ConnectionClosedOK(None, None)
        if isinstance(message, str):
            return message
        return json.dumps({"origin": "server", "timestamp": 1.0} | message)

    async def close(self):
        self.closed += 1
        self.state = State.CLOSED
        self.queue.put_nowait(CLOSE)


@pytest.fixture
def server(monkeypatch):
    return Server(monkeypatch)


def make_adapter(environ=None, **options):
    timeouts = {
        "connect_timeout_s": 0.3,
        "greeting_timeout_s": 0.05,
        "response_timeout_s": 0.4,
        "settle_s": 0.05,
        "call_leading_silence_s": 0.0,
        "trailing_silence_s": 0.0,
    }
    options = {"agent_factory": AsyncSamvaadAgent, **timeouts, **options}
    return voice.VoiceAgentsAdapter(voice.VoiceAgentConfig.from_env(ENV | (environ or {})), **options)


def converse(environ=None, **options):
    return asyncio.run(make_adapter(environ=environ, **options).converse(NOTE))


def evaluate(session):
    return voice.evaluate_voice_session("V1", REFERENCE, session, language="hi-IN")


def wav(samples=(0, 1, 2, 3), rate=48000, channels=1, width=2):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        audio.writeframes(array.array("h", samples).tobytes())
    return buffer.getvalue()


# --- Configuration ---


def test_config_is_read_without_exposing_values(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SARVAM_VOICE_AGENT_VERSION", "3")

    config = voice.VoiceAgentConfig.from_env()

    assert (config.org_id, config.workspace_id, config.app_id, config.version) == (ORG, WORKSPACE, APP, 3)
    assert config.api_key.get_secret_value() == KEY
    assert config.interaction_type is InteractionType.CHAT
    assert not any(value in repr(config) for value in PRIVATE)
    assert voice.VoiceAgentConfig.from_env(ENV).version is None


@pytest.mark.parametrize(
    "value, expected",
    [("", InteractionType.CHAT), ("chat", InteractionType.CHAT), ("call", InteractionType.CALL)],
)
def test_interaction_type_config(value, expected):
    environ = ENV | ({"SARVAM_VOICE_AGENT_INTERACTION_TYPE": value} if value else {})
    config = voice.VoiceAgentConfig.from_env(environ)
    assert config.interaction_type is expected


@pytest.mark.parametrize("name", ENV)
def test_missing_setting_is_named(name):
    with pytest.raises(voice.VoiceAgentConfigError, match=f"{name} is not set") as error:
        voice.VoiceAgentConfig.from_env(ENV | {name: " "})
    assert not any(value in str(error.value) for value in PRIVATE)


def test_standard_key_does_not_replace_a_missing_voice_agents_key():
    environ = ENV | {"SARVAM_API_KEY": STANDARD_KEY}
    del environ["SARVAM_VOICE_AGENT_API_KEY"]
    with pytest.raises(voice.VoiceAgentConfigError, match="^SARVAM_VOICE_AGENT_API_KEY is not set.$"):
        voice.VoiceAgentConfig.from_env(environ)


def test_each_product_uses_its_own_key(server, monkeypatch):
    for name, value in (ENV | {"SARVAM_API_KEY": STANDARD_KEY}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sarvam_stt, "SarvamAI", lambda **options: options)

    adapter = voice.VoiceAgentsAdapter(agent_factory=AsyncSamvaadAgent, greeting_timeout_s=0.05, settle_s=0.05)
    assert asyncio.run(adapter.converse(NOTE)).error is None
    (request,) = server.requests
    assert request.headers["X-API-Key"] == KEY
    assert STANDARD_KEY not in str(request.headers)
    assert sarvam_stt.build_client() == {"api_subscription_key": STANDARD_KEY}


@pytest.mark.parametrize(
    "name, value",
    [("SARVAM_VOICE_AGENT_APP_ID", "a/../b"), ("SARVAM_VOICE_AGENT_ORG_ID", "..")]
    + [("SARVAM_VOICE_AGENT_VERSION", value) for value in ("0", "-1", "1.5", "latest")]
    + [("SARVAM_VOICE_AGENT_INTERACTION_TYPE", value) for value in ("voice", "CALL", "text")],
)
def test_invalid_setting_is_rejected_without_its_value(name, value):
    with pytest.raises(voice.VoiceAgentConfigError) as error:
        voice.VoiceAgentConfig.from_env(ENV | {name: value})
    assert str(error.value).startswith(name) and f" {value}" not in str(error.value)


def test_execution_mode_labels():
    assert make_adapter().execution_mode == "offline_fixture"
    assert make_adapter(agent_factory=None).execution_mode == "live"
    for options in ({"agent_factory": None, "execution_mode": "offline_fixture"}, {"execution_mode": "imported"}):
        with pytest.raises(ValueError):
            make_adapter(**options)


# --- Audio ---


def test_matching_audio_is_sent_unchanged_and_without_header():
    note = voice.load_voice_note(wav((5, -6, 7)))
    assert note.pcm == array.array("h", (5, -6, 7)).tobytes()
    assert (note.sample_rate, note.source_sample_rate) == (48000, 48000)


@pytest.mark.parametrize("source, target", [(22050, 48000), (22050, 16000), (48000, 16000)])
def test_resampling_keeps_the_signal(source, target):
    def tone(rate, frequency=440):
        return [round(10000 * math.sin(2 * math.pi * frequency * n / rate)) for n in range(rate // 10)]

    note = voice.load_voice_note(wav(tone(source), source), target)

    samples, expected = array.array("h", note.pcm), tone(target)
    assert note.duration_s == pytest.approx(0.1)
    assert len(samples) == pytest.approx(len(expected), abs=1)
    # The filter has no neighbours at the edges.
    assert max(abs(a - b) for a, b in list(zip(samples, expected))[200:-200]) < 50


def test_resampling_removes_frequencies_above_the_new_limit():
    tone = [round(10000 * math.sin(2 * math.pi * 12000 * n / 48000)) for n in range(4800)]
    samples = array.array("h", voice.load_voice_note(wav(tone), 16000).pcm)
    assert max(map(abs, samples[100:-100])) < 100


@pytest.mark.parametrize(
    "data",
    [b"", b"not audio", wav(channels=2), wav(width=1), wav(()), wav()[:-2]],
    ids=["empty", "no wav", "stereo", "8-bit", "no frames", "cut off"],
)
def test_unusable_audio_is_rejected(data):
    with pytest.raises(ValueError):
        voice.load_voice_note(data)


def test_unsupported_target_rate_is_rejected():
    with pytest.raises(ValueError):
        voice.load_voice_note(wav(), 8000)


# --- Conversation ---


def test_session_sends_one_voice_note_and_collects_both_sides(server):
    session = converse()

    assert session.error is None
    assert (session.user_transcript, session.agent_transcript, session.greeting) == (HEARD, REPLY, None)
    assert (session.interaction_id, session.completion) == ("int-1", "reply_completed")
    assert (session.metadata["failed_step"], session.metadata["error_code"]) == (None, None)
    assert 0 <= session.latency_ms <= session.session_ms
    start, note = server.sent
    assert start["type"] == "client.action.interaction_start"
    assert (note["type"], note["transcribe"], note["sample_rate"]) == ("client.media.audio", True, 48000)
    assert base64.b64decode(note["audio_base64"]) == NOTE.pcm
    (request,) = server.requests
    assert request.url.path.endswith(f"/orgs/{ORG}/workspaces/{WORKSPACE}/apps/{APP}/url")
    assert dict(request.url.params) == {"interaction_type": "chat"}
    assert request.headers["X-API-Key"] == KEY
    assert server.state is State.CLOSED


def test_sdk_agent_is_headless_and_gets_the_configuration(server):
    arguments = {}

    def factory(**options):
        arguments.update(options)
        return AsyncSamvaadAgent(**options)

    assert converse(agent_factory=factory).error is None
    config = arguments["config"]
    assert arguments["audio_interface"] is None
    assert all(callable(arguments[f"{name}_callback"]) for name in ("audio", "text", "event", "transcript"))
    assert (config.interaction_type, config.user_identifier_type, config.sample_rate) == ("chat", "custom", 48000)
    assert (config.org_id, config.workspace_id, config.app_id, config.version) == (ORG, WORKSPACE, APP, None)


def test_call_mode_streams_headless_audio_and_receives_reply(server):
    arguments = {}

    def factory(**options):
        arguments.update(options)
        return AsyncSamvaadAgent(**options)

    server.on_audio_chunk = [
        transcript("user", HEARD),
        audio_chunk(b"\x02\x00" * 160, status="pending"),
        audio_chunk(b"\x03\x00" * 160, status="completed"),
        transcript("bot", REPLY),
    ]
    session = converse(
        environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"},
        agent_factory=factory,
        trailing_silence_s=0.02,
    )

    assert session.error is None
    assert (session.user_transcript, session.agent_transcript) == (HEARD, REPLY)
    assert (session.interaction_id, session.completion) == ("int-1", "reply_completed")
    assert session.metadata["interaction_type"] == "call"
    assert session.metadata["audio_chunks_received"] == 2
    assert session.metadata["audio_bytes_received"] == 640
    assert session.metadata["silence_chunks_sent"] >= 1
    assert session.metadata["audio_bytes_sent"] > len(NOTE.pcm) // 3
    assert (session.metadata["close_code"], session.metadata["close_reason"]) == (None, None)
    event_types = [event["type"] for event in session.metadata["events"]]
    assert "call_audio.started" in event_types and "call_audio.completed" in event_types
    assert event_types.index("call_audio.started") < event_types.index("call_audio.completed")
    assert arguments["audio_interface"] is None
    assert arguments["config"].interaction_type is InteractionType.CALL
    assert arguments["config"].sample_rate == 16000
    (request,) = server.requests
    assert dict(request.url.params) == {"interaction_type": "call"}
    start, *chunks = server.sent
    assert session.metadata["audio_chunks_sent"] == len(chunks)
    assert start["type"] == "client.action.interaction_start"
    assert chunks and all(chunk["type"] == "client.media.audio_chunk" for chunk in chunks)
    assert all(chunk["sample_rate"] == 16000 and chunk["format"] == "audio/wav" for chunk in chunks)
    sent_pcm = b"".join(base64.b64decode(chunk["audio_base64"]) for chunk in chunks)
    expected_pcm_len = (len(NOTE.pcm) // 3)
    assert len(sent_pcm) > expected_pcm_len
    assert set(sent_pcm[expected_pcm_len:]) == {0}


def test_call_mode_disconnect_after_reply_completes_session(server):
    server.close_code = 1000
    server.close_reason = f"normal closure wss://agent.invalid?token={TOKEN} {KEY}"
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(), transcript("bot", REPLY), CLOSE]
    session = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert (session.error, session.completion, session.agent_transcript) == (None, "server_disconnected", REPLY)
    assert session.metadata["close_code"] == 1000
    assert session.metadata["close_reason"] is None  # redacted because KEY was present

    server.close_reason = "normal closure https://agent.invalid/path"
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(), transcript("bot", REPLY), CLOSE]
    session2 = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert session2.metadata["close_reason"] == "normal closure [redacted-url]"


def test_call_mode_default_leading_and_trailing_silence_and_events(server, monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(voice.asyncio, "sleep", no_sleep)
    default_adapter = voice.VoiceAgentsAdapter(
        voice.VoiceAgentConfig.from_env(ENV | {"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}),
        agent_factory=AsyncSamvaadAgent,
        connect_timeout_s=0.3,
        response_timeout_s=0.4,
        settle_s=0.05,
    )
    assert default_adapter.call_leading_silence_s == 4.5

    # 1000 samples at 16 kHz = 2000 bytes -> 3 full 640-byte chunks + 1 partial 80-byte chunk (4 speech chunks)
    speech_pcm = b"".join(int(i % 200 + 1).to_bytes(2, "little", signed=True) for i in range(1000))
    note = voice.VoiceNote(speech_pcm, 16000, 22050, 1000 / 16000)
    server.on_connect = []
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="completed"), transcript("bot", REPLY)]

    session = asyncio.run(default_adapter.converse(note))

    assert session.error is None
    assert session.metadata["call_leading_silence_s"] == 4.5
    assert session.metadata["leading_silence_chunks_sent"] == 225
    assert session.metadata["speech_chunks_sent"] == 4
    assert session.metadata["trailing_silence_chunks_sent"] == 25
    assert session.metadata["audio_chunks_sent"] == 254
    assert session.metadata["audio_bytes_sent"] == 225 * 640 + len(speech_pcm) + 25 * 640

    event_types = [event["type"] for event in session.metadata["events"]]
    assert event_types.index("call_audio.started") < event_types.index("call_audio.speech_started")
    assert event_types.index("call_audio.speech_started") < event_types.index("call_audio.completed")

    sent_chunks = [msg for msg in server.sent if msg["type"] == "client.media.audio_chunk"]
    assert len(sent_chunks) == 254
    raw_chunks = [base64.b64decode(msg["audio_base64"]) for msg in sent_chunks]
    assert all(chunk == b"\x00" * 640 for chunk in raw_chunks[:225])
    assert b"".join(raw_chunks[225:229]) == speech_pcm
    assert len(raw_chunks[228]) == 80
    assert all(chunk == b"\x00" * 640 for chunk in raw_chunks[229:])


def test_call_mode_zero_leading_silence_and_immediate_send(server):
    server.on_connect = [audio_chunk(status="pending")]
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="completed"), transcript("bot", REPLY)]

    session = converse(
        environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"},
        call_leading_silence_s=0.0,
        trailing_silence_s=0.0,
    )
    assert session.error is None
    assert session.metadata["call_leading_silence_s"] == 0.0
    assert session.metadata["leading_silence_chunks_sent"] == 0
    assert session.metadata["speech_chunks_sent"] == 1
    assert session.metadata["trailing_silence_chunks_sent"] == 0
    event_types = [event["type"] for event in session.metadata["events"]]
    assert event_types.index("call_audio.started") < event_types.index("call_audio.speech_started")
    assert event_types.index("call_audio.speech_started") < event_types.index("call_audio.completed")


def test_call_mode_disconnect_during_leading_silence_aborts_cleanly(server):
    server.on_connect = [CLOSE]
    session = converse(
        environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"},
        call_leading_silence_s=4.5,
    )
    assert failure(session) == ("connection", None, None)
    assert session.metadata["audio_chunks_sent"] == 0
    assert "call_audio.started" not in [event["type"] for event in session.metadata["events"]]


def test_call_mode_normal_close_requires_both_transcripts_and_abnormal_close_fails(server):
    server.close_code = 1000
    # Missing user transcript -> failure even on close code 1000
    server.on_audio_chunk = [transcript("bot", REPLY), CLOSE]
    missing_user = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert failure(missing_user) == ("connection", None, "int-1")

    # Missing agent transcript -> failure even on close code 1000
    server.on_audio_chunk = [transcript("user", HEARD), CLOSE]
    missing_bot = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert failure(missing_bot) == ("connection", None, "int-1")

    # Both transcripts + close code 1000 (even with pending audio) -> completed
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="pending"), transcript("bot", REPLY), CLOSE]
    completed = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert (completed.error, completed.completion, completed.interaction_id) == (None, "server_disconnected", "int-1")
    assert (completed.user_transcript, completed.agent_transcript) == (HEARD, REPLY)

    # Abnormal close code after both transcripts -> failure
    server.close_code = 1011
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="completed"), transcript("bot", REPLY), CLOSE]
    abnormal = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert failure(abnormal) == ("connection", None, "int-1")
    assert abnormal.metadata["close_code"] == 1011

    # Missing close code (None) after both transcripts -> failure
    server.close_code = None
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="completed"), transcript("bot", REPLY), CLOSE]
    no_code = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, settle_s=5)
    assert failure(no_code) == ("connection", None, "int-1")
    assert no_code.metadata["close_code"] is None


def test_call_mode_allows_concurrent_incoming_audio_during_transmission(server):
    raw_wav = wav(tuple(0 for _ in range(1600)), rate=16000)
    note = voice.load_voice_note(raw_wav, sample_rate=voice.CALL_SAMPLE_RATE)
    server.on_connect = []
    server.on_audio_chunk = [audio_chunk(status="pending")]

    async def late_reply():
        await asyncio.sleep(0.04)
        server.push([transcript("user", HEARD), audio_chunk(status="completed"), transcript("bot", REPLY)])

    async def run():
        task = asyncio.create_task(late_reply())
        try:
            return await make_adapter(
                environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"},
                audio_chunk_ms=20,
            ).converse(note)
        finally:
            await task

    session = asyncio.run(run())
    assert session.error is None
    assert (session.user_transcript, session.agent_transcript) == (HEARD, REPLY)
    assert session.metadata["audio_chunks_received"] == 2
    assert session.metadata["audio_chunks_sent"] == 5


def test_call_mode_disconnect_during_transmission_is_handled_safely(server):
    raw_wav = wav(tuple(0 for _ in range(1600)), rate=16000)
    note = voice.load_voice_note(raw_wav, sample_rate=voice.CALL_SAMPLE_RATE)
    server.on_connect = []
    server.on_audio_chunk = [CLOSE]

    session = asyncio.run(
        make_adapter(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, audio_chunk_ms=20).converse(note)
    )
    assert failure(session) == ("connection", None, None)
    assert session.metadata["failed_step"] == "conversation"
    assert session.metadata["audio_chunks_sent"] >= 1
    event_types = [event["type"] for event in session.metadata["events"]]
    assert "call_audio.started" in event_types and "call_audio.completed" in event_types


def test_call_mode_connect_timeout_remains_bounded(server):
    server.on_connect = []

    class HangingConnectAgent(AsyncSamvaadAgent):
        async def wait_for_connect(self, timeout=5.0):
            await asyncio.sleep(timeout or 5.0)
            return False

    session = converse(
        environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"},
        agent_factory=HangingConnectAgent,
        connect_timeout_s=0.05,
    )
    assert failure(session) == ("timeout", None, None)
    assert session.metadata["failed_step"] == "websocket"
    assert session.metadata["audio_chunks_sent"] == 0
    assert "call_audio.started" not in [event["type"] for event in session.metadata["events"]]


def test_call_mode_chunk_size_and_pcm16_mono_after_22050_to_16000_resampling(server):
    raw_wav = wav(tuple(round(8000 * math.sin(2 * math.pi * 440 * n / 22050)) for n in range(441)), rate=22050)
    note = voice.load_voice_note(raw_wav, sample_rate=voice.CALL_SAMPLE_RATE)
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="completed"), transcript("bot", REPLY)]

    session = asyncio.run(
        make_adapter(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, audio_chunk_ms=20).converse(note)
    )
    assert session.error is None
    assert (note.sample_rate, note.source_sample_rate) == (16000, 22050)
    chunks = [msg for msg in server.sent if msg["type"] == "client.media.audio_chunk"]
    assert chunks
    assert all(len(base64.b64decode(chunk["audio_base64"])) == 640 for chunk in chunks)
    assert all(chunk["sample_rate"] == 16000 and chunk["format"] == "audio/wav" for chunk in chunks)


def test_call_mode_ws_failure_aborts_early_without_waiting_connect_timeout(server):
    server.connect_error = InvalidStatus(SimpleNamespace(status_code=403, body=b'{"code": "FORBIDDEN"}'))
    session = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}, connect_timeout_s=5.0)
    assert failure(session) == ("authentication", 403, None)
    assert (session.metadata["failed_step"], session.metadata["error_code"]) == ("websocket", "FORBIDDEN")
    assert session.session_ms < 1000


def test_call_mode_times_out_without_complete_reply(server):
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(status="pending")]
    session = converse(environ={"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"})
    assert (session.error.kind, session.metadata["failed_step"], session.interaction_id) == (
        "timeout",
        "conversation",
        "int-1",
    )


def test_call_mode_redacts_secrets_on_success_and_failure(server, caplog):
    caplog.set_level(logging.DEBUG)
    call_env = {"SARVAM_VOICE_AGENT_INTERACTION_TYPE": "call"}
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(), transcript("bot", REPLY)]
    sessions = [converse(environ=call_env)]
    server.connect_error = OSError(f"wss://agent.invalid?token={TOKEN}")
    sessions.append(converse(environ=call_env))
    server.url_response = httpx.Response(404, json={"detail": f"missing {APP} {KEY}"})
    sessions.append(converse(environ=call_env))

    stored = json.dumps([[evaluate(item).record.to_dict(), evaluate(item).evidence] for item in sessions])
    assert not any(value in stored + caplog.text for value in PRIVATE)


def test_events_are_recorded_by_type(server):
    server.on_note = [{"type": "server.event.user_interrupt"}, text(HEARD), text(REPLY)]
    types = [event["type"] for event in converse().metadata["events"]]
    assert types == ["server.action.interaction_connected", "server.event.user_interrupt", "text.message", "text.message"]


def test_greeting_is_not_taken_for_the_transcription(server):
    server.on_connect = [CONNECTED, text("नमस्ते", "pending"), text("!", "completed")]
    session = converse()
    assert (session.greeting, session.user_transcript, session.agent_transcript) == ("नमस्ते!", HEARD, REPLY)


@pytest.mark.parametrize("final", ["₹1499", "", "25 December को ₹1499"])
def test_streamed_reply_is_joined_once(server, final):
    pieces = ["25 December ", "को "] if final == "₹1499" else ["25 December ", "को ₹1499"]
    chunks = [text(piece, "pending") for piece in pieces]
    server.on_note = [text(HEARD), *chunks, text(final, "completed"), text("25 December को ₹1499")]
    assert converse().agent_transcript == "25 December को ₹1499"


def test_follow_up_messages_belong_to_the_reply(server):
    server.on_note = [text(HEARD), text("एक minute"), text(REPLY)]
    assert converse().agent_transcript == f"एक minute\n{REPLY}"


def test_named_speakers_take_precedence_over_the_order(server):
    server.on_note = [text(REPLY), transcript("user", HEARD), transcript("bot", REPLY), text(HEARD)]
    session = converse()
    assert (session.user_transcript, session.agent_transcript) == (HEARD, REPLY)


def test_disconnection_after_a_reply_completes_the_session(server):
    server.on_note.append(CLOSE)
    session = converse(settle_s=5)
    assert (session.error, session.completion, session.agent_transcript) == (None, "server_disconnected", REPLY)


def test_unreadable_messages_are_ignored(server):
    server.on_note = [{"type": "server.unknown"}, {"type": "server.media.text"}, text(HEARD), text(REPLY)]
    assert converse().agent_transcript == REPLY


def test_malformed_callback_payloads_are_counted():
    async def feed():
        talk = voice._Conversation()
        await talk.on_text(SimpleNamespace(text=None))
        await talk.on_text(SimpleNamespace(text="x", status="odd"))
        await talk.on_transcript(SimpleNamespace(role="other", content="x"))
        await talk.on_audio(SimpleNamespace(audio_base64=None, status="completed"))
        await talk.on_audio(SimpleNamespace(audio_base64="", status="odd"))
        return talk

    talk = asyncio.run(feed())
    assert (talk.malformed_messages, talk.transcripts()) == (5, (None, None))


# --- Failures ---


def failure(session):
    error = session.error
    return error.kind, error.status_code, session.interaction_id


@pytest.mark.parametrize(
    "status, kind",
    [(401, "authentication"), (403, "authentication"), (404, "invalid_request"), (429, "rate_limit"), (503, "server_error")],
)
def test_http_errors_are_classified(server, status, kind):
    server.url_response = httpx.Response(status, json={"detail": f"secret {KEY}"})
    session = converse()
    assert failure(session) == (kind, status, None)
    assert (session.metadata["failed_step"], session.metadata["error_code"]) == ("signed_url", None)
    assert server.sent == []


@pytest.mark.parametrize(
    "body, code",
    [
        ({"error": {"code": "invalid_api_key_error", "message": KEY}}, "invalid_api_key_error"),
        ({"code": "UNAUTHORIZED", "message": "x"}, "UNAUTHORIZED"),
        ({"code": 401}, None),
        ({"code": KEY}, None),
        ({"code": "sk_abc123"}, None),
        ({"code": "see https://agent.invalid"}, None),
        ({"detail": "Invalid API key"}, None),
        (["x"], None),
    ],
)
def test_only_plain_error_codes_are_kept(server, body, code):
    server.url_response = httpx.Response(401, json=body)
    session = converse()
    assert (session.error.status_code, session.metadata["error_code"]) == (401, code)
    metrics = evaluate(session).record.metrics
    assert (metrics["error_status_code"], metrics["error_code"], metrics["failed_step"]) == (401, code, "signed_url")
    assert KEY not in repr(session)


def test_private_word_is_not_taken_for_an_error_code():
    error = SimpleNamespace(response=SimpleNamespace(status_code=401, content=b'{"code": "acme"}'), __context__=None)
    assert voice._error_code(error, ("acme",)) is None
    assert voice._error_code(error, ("other",)) == "acme"


@pytest.mark.parametrize("response", [httpx.Response(200, json={}), httpx.Response(200, text="<html>")])
def test_unusable_url_response(server, response):
    server.url_response = response
    assert failure(converse()) == ("invalid_response", None, None)


@pytest.mark.parametrize("error, kind", [(httpx.ConnectError("x"), "connection"), (httpx.ReadTimeout("x"), "timeout")])
def test_http_network_failures(server, error, kind):
    server.url_response = error
    assert failure(converse()) == (kind, None, None)


def test_socket_failures(server):
    server.connect_error = OSError("x")
    assert failure(converse()) == ("connection", None, None)
    server.connect_error = InvalidStatus(SimpleNamespace(status_code=403, body=b'{"code": "FORBIDDEN"}'))
    session = converse()
    assert failure(session) == ("authentication", 403, None)
    assert (session.metadata["failed_step"], session.metadata["error_code"]) == ("websocket", "FORBIDDEN")


def test_unconfirmed_interaction_times_out(server):
    server.on_connect = []
    session = converse()
    assert failure(session) == ("timeout", None, None)
    assert [message["type"] for message in server.sent] == ["client.action.interaction_start"]
    event_types = [event["type"] for event in session.metadata["events"]]
    assert "agent_start_returned" in event_types
    assert "ws_connected" in event_types


def test_parse_error_records_sanitized_message_type(server):
    server.on_note = [{"type": "server.unknown", "secret": KEY}, text(HEARD), text(REPLY)]
    session = converse()
    assert session.agent_transcript == REPLY
    assert "sdk.parse_error:server.unknown" in [event["type"] for event in session.metadata["events"]]
    assert KEY not in repr(session)


@pytest.mark.parametrize(
    "messages",
    [[], [text(HEARD)], [text(HEARD), text(" ")], [text(HEARD), text("25 December", "pending")]],
    ids=["silence", "only the user", "blank reply", "unfinished reply"],
)
def test_session_without_a_complete_reply_times_out(server, messages):
    server.on_note = messages
    session = converse()
    assert failure(session) == ("timeout", None, "int-1")
    assert session.metadata["failed_step"] == "conversation"
    assert (session.agent_transcript, session.completion, session.latency_ms) == (None, None, None)
    assert server.state is State.CLOSED


def test_other_mid_session_failures(server):
    server.on_note = [text(HEARD), CLOSE]
    assert failure(converse()) == ("connection", None, "int-1")
    server.on_note = [text(HEARD), text("", "failed")]
    assert failure(converse()) == ("provider_error", None, "int-1")
    server.on_note = ["{broken"]
    assert failure(converse()) == ("invalid_response", None, "int-1")


class BrokenAgent:
    """Fails to start and to stop."""

    stopped = False

    def __init__(self, **_):
        pass

    async def start(self):
        raise RuntimeError(f"secret {KEY}")

    async def stop(self):
        BrokenAgent.stopped = True
        raise RuntimeError(f"secret {KEY}")

    def get_interaction_id(self):
        return None


def test_agent_is_stopped_after_a_failure():
    session = converse(agent_factory=BrokenAgent)
    assert session.error.kind == "provider_error"
    assert BrokenAgent.stopped
    assert KEY not in repr(session)


def test_a_hanging_stop_is_bounded(server, monkeypatch):
    class Hanging(AsyncSamvaadAgent):
        async def stop(self):
            await asyncio.sleep(60)

    monkeypatch.setattr(voice, "_STOP_TIMEOUT_S", 0.05)
    assert converse(agent_factory=Hanging).agent_transcript == REPLY


def test_nothing_private_is_logged_or_stored(server, caplog):
    caplog.set_level(logging.DEBUG)
    sessions = [converse()]
    server.connect_error = OSError(f"wss://agent.invalid?token={TOKEN}")
    sessions.append(converse())
    server.url_response = httpx.Response(403, text=KEY)
    sessions.append(converse())

    stored = json.dumps([[evaluate(item).record.to_dict(), evaluate(item).evidence] for item in sessions])
    assert not any(value in stored + caplog.text for value in PRIVATE)
    assert not logging.getLogger("httpx").disabled


# --- Evaluation ---


def session_with(reply=REPLY, heard=HEARD, **changes):
    values = {
        "user_transcript": heard, "agent_transcript": reply, "greeting": None, "interaction_id": "int-1",
        "completion": "reply_completed", "latency_ms": 5.0, "session_ms": 9.0, "metadata": {"agent_version": 2},
        "error": None, "execution_mode": "live",
    }
    return voice.VoiceSession(**values | changes)


def test_preserved_values_score_despite_other_wording():
    evaluation = evaluate(session_with())

    record, metrics = evaluation.record, evaluation.record.metrics
    assert (record.product, record.capability, record.status, record.mode) == (
        "voice_agents", "conversation", "completed", "live",
    )
    assert [metrics[f"numeric_{name}"] for name in ("precision", "recall", "f1", "exact_match")] == [1.0, 1.0, 1.0, True]
    assert metrics["expected_entities"] == metrics["preserved_entities"] == {"DATE:12-25": 1, "INR:1499": 1}
    assert metrics["missing_entities"] == metrics["unexpected_entities"] == {}
    assert (metrics["interaction_id"], metrics["agent_version"], metrics["latency_ms"]) == ("int-1", 2, 5.0)
    assert evaluation.checks == {"expected_entities_preserved": True}
    assert (evaluation.evidence["user_transcript"], evaluation.evidence["agent_transcript"]) == (HEARD, REPLY)
    assert EvaluationRecord.from_json(record.to_json()) == record


def test_missing_and_wrong_values_lower_the_score():
    evaluation = evaluate(session_with("Delivery 25 January को है, total ₹1499।"))
    metrics = evaluation.record.metrics
    assert (metrics["numeric_f1"], metrics["numeric_exact_match"]) == (0.5, False)
    assert metrics["missing_entities"] == {"DATE:12-25": 1}
    assert metrics["unexpected_entities"] == {"DATE:01-25": 1}
    assert evaluation.record.status == "completed"
    assert evaluation.checks == {"expected_entities_preserved": False}


def test_reply_without_values_scores_zero():
    evaluation = evaluate(session_with("ठीक है, धन्यवाद।"))
    assert evaluation.record.metrics["numeric_f1"] == 0.0
    assert evaluation.checks == {"expected_entities_preserved": False}


def test_repeated_value_is_preserved_but_not_exact():
    metrics = evaluate(session_with(f"{REPLY} ₹1499")).record.metrics
    assert (metrics["numeric_recall"], metrics["numeric_exact_match"]) == (1.0, False)
    assert metrics["unexpected_entities"] == {}


def test_late_greeting_cannot_fake_a_success(server):
    """The greeting takes the place of the transcription, and that of the reply goes to the transcription."""
    server.on_note = [text("नमस्ते"), text(HEARD)]
    evaluation = evaluate(converse())
    assert evaluation.record.status == "completed"
    assert "missing from the user transcript" in evaluation.record.metrics["not_scored"]
    assert "numeric_f1" not in evaluation.record.metrics
    assert evaluation.checks == {}


def test_misheard_value_is_scored_as_a_loss():
    misheard = HEARD.replace("December", "January")
    evaluation = evaluate(session_with(misheard, misheard))
    assert evaluation.record.metrics["numeric_f1"] == 0.5
    assert evaluation.record.metrics["heard_entities"] == {"DATE:01-25": 1, "INR:1499": 1}


def test_failed_sessions_are_recorded_only_if_sarvam_answered(server):
    server.on_note = []
    evaluation = evaluate(converse(execution_mode="live"))
    assert (evaluation.record.status, evaluation.record.metrics["error_kind"]) == ("failed", "timeout")
    assert evaluation.record.metrics["not_scored"] == "The session failed."
    assert evaluation.checks == {}

    server.url_response = httpx.Response(403)
    assert evaluate(converse(execution_mode="live")).record.status == "failed"
    server.url_response = httpx.ConnectError("x")
    assert evaluate(converse(execution_mode="live")) is None
