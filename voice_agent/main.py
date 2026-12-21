import collections
import os
import sys
import tempfile
import threading
import time
import warnings
import wave
from collections.abc import Callable
from dotenv import load_dotenv

# Ensure UTF-8 console output on Windows for Unicode waveform bars (▁ ▂ ▃ ▄ ▅ ▆ ▇ █)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    import speech_recognition as sr
except ImportError:
    print(
        "Missing dependency: SpeechRecognition is not installed.\n"
        "Install dependencies first: uv sync (or pip install -e .)",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    import pyttsx3
except ImportError:
    print(
        "Missing dependency: pyttsx3 is not installed.\n"
        "Install dependencies first: uv sync (or pip install -e .)",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    import torch
    from silero_vad import load_silero_vad
except ImportError:
    print(
        "Missing dependency: silero-vad is not installed.\n"
        "Install dependencies first: uv sync (or pip install -e .)",
        file=sys.stderr,
    )
    sys.exit(1)

import numpy as np
import sounddevice as sd
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from rich.console import Console, Group
from rich.live import Live
from rich.rule import Rule
from rich.text import Text

# ============================================================================
# Previous LiveKit Implementation (commented out as requested — none removed)
# ============================================================================
# from livekit import agents
# from livekit.agents import (
#     Agent,
#     AgentServer,
#     AgentSession,
#     TurnHandlingOptions,
#     UserInputTranscribedEvent,
#     inference,
# )
# from livekit.plugins import langchain as lk_langchain

from config import settings
from langchain_agent.tools import agenticsense_agent
from voice_agent.stt import normalize_stt_transcript

_ = load_dotenv()


# def _is_tool_token(item: object) -> bool:
#     """True for the (ToolMessage, metadata) pairs astream emits from the tools node."""
#     return isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], ToolMessage)
#
#
# class SpeechOnlyGraph:
#     """Wraps the graph so tool return values never reach TTS."""
#
#     def __init__(self, graph: object) -> None:
#         self._graph = graph
#
#     def astream(self, *args: object, **kwargs: object):
#         inner = self._graph.astream(*args, **kwargs)
#
#         async def _filtered():
#             async for item in inner:
#                 if not _is_tool_token(item):
#                     yield item
#
#         return _filtered()
#
#
# class LeadSenseAgent(Agent):
#     """AgenticSense sales and qualification assistant."""
#
#     def __init__(self) -> None:
#         super().__init__(
#             instructions="You are AgenticSense's LeadSense sales and qualification assistant.",
#             llm=lk_langchain.LLMAdapter(graph=SpeechOnlyGraph(leadsense_agent)),
#         )
#
#
# server = AgentServer()
#
#
# @server.rtc_session()
# async def entrypoint(ctx: agents.JobContext):
#     session = AgentSession(
#         stt=inference.STT(model=settings.stt_model, language=settings.stt_language),
#         tts=inference.TTS(
#             model=settings.tts_model,
#             voice=settings.tts_voice,
#         ),
#         turn_handling=TurnHandlingOptions(
#             turn_detection=inference.TurnDetector(),
#             endpointing={
#                 "mode": "fixed",
#                 "min_delay": 0.5,
#                 "max_delay": 6.0,
#             },
#         ),
#     )
#
#     @session.on("user_input_transcribed")
#     def print_user_transcript(event: UserInputTranscribedEvent) -> None:
#         if event.is_final and event.transcript.strip():
#             print(f"\nHeard: {event.transcript.strip()}", flush=True)
#
#     await session.start(agent=LeadSenseAgent(), room=ctx.room)
#
#     await session.generate_reply(
#         user_input=(
#             "Introduce yourself as AgenticSense's LeadSense assistant and ask which "
#             "business workflow or challenge the user would like to discuss."
#         )
#     )


# ============================================================================
# Pure Python Terminal Waveform UI + Nexa SpeechRecognition STT + pyttsx3 TTS
# ============================================================================

LANGUAGE = settings.stt_language
MIN_ENERGY_THRESHOLD = settings.min_energy_threshold
PAUSE_THRESHOLD_SECONDS = settings.pause_threshold_seconds
LISTEN_TIMEOUT_SECONDS = settings.listen_timeout_seconds
VAD_THRESHOLD = settings.vad_threshold
VAD_MIN_SPEECH_MS = settings.vad_min_speech_ms
VAD_PRE_ROLL_MS = settings.vad_pre_roll_ms

SILERO_SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512  # 32 ms window required by Silero VAD at 16 kHz

BAR_CHARS = "▁▂▃▄▅▆▇█"
NUM_BARS = 14


class TerminalVoiceUI:
    """Standalone terminal audio meter & status bar (no LiveKit dependency)."""

    def __init__(self, mic_name: str, speaker_name: str) -> None:
        self.console = Console()
        self.mic_name = mic_name[:31]
        self.speaker_name = speaker_name[:31]
        self._state = "Initializing"
        self._levels = np.zeros(NUM_BARS, dtype=np.float32)
        self._lock = threading.Lock()
        self._live: Live | None = None

    def __enter__(self) -> "TerminalVoiceUI":
        self.console.print(
            Rule("[bold cyan]AgenticSense Voice Assistant[/bold cyan]", style="cyan")
        )
        self.console.print(
            f"[dim]VAD: Silero VAD  |  STT: Google ({LANGUAGE})  |  TTS: pyttsx3  |  Ctrl+C to quit[/dim]\n"
        )
        self._live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=15,
            transient=False,
        )
        self._live.__enter__()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._live is not None:
            self._live.__exit__(exc_type, exc_val, exc_tb)
            self._live = None

    def set_state(self, state: str, *, reset_bars: bool = False) -> None:
        with self._lock:
            self._state = state
            if reset_bars:
                self._levels[:] = 0.0
        self._refresh()

    def update_from_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        """Update the 14 spectrum bars from a 16-bit mono PCM audio chunk."""
        if not pcm_bytes or len(pcm_bytes) < 4:
            return

        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < NUM_BARS * 2:
            return

        windowed = samples * np.hanning(samples.size)
        spectrum = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / max(sample_rate, 8000))

        # Focus on human voice frequencies (80 Hz - 4200 Hz) across 14 bands
        band_edges = np.geomspace(80.0, min(4200.0, sample_rate / 2.0 - 1.0), NUM_BARS + 1)
        new_levels = np.zeros(NUM_BARS, dtype=np.float32)
        rms = float(np.sqrt(np.mean(samples * samples)))

        if rms > 0.003:
            for idx in range(NUM_BARS):
                mask = (freqs >= band_edges[idx]) & (freqs < band_edges[idx + 1])
                if np.any(mask):
                    mag = float(np.mean(spectrum[mask]))
                else:
                    bin_idx = min(
                        spectrum.size - 1,
                        int((idx + 1) * spectrum.size / (NUM_BARS + 2)),
                    )
                    mag = float(spectrum[bin_idx])
                # Normalize FFT magnitude to [0.0, 1.0]
                normalized = min(1.0, (mag / max(0.25, samples.size * 0.018)) ** 0.6)
                new_levels[idx] = normalized

        with self._lock:
            self._levels = np.maximum(new_levels, self._levels * 0.58)
        self._refresh()

    def _render(self) -> Group:
        with self._lock:
            state = self._state
            levels = self._levels.copy()

        bars_list = []
        for lvl in levels:
            char_idx = min(len(BAR_CHARS) - 1, max(0, int(round(float(lvl) * (len(BAR_CHARS) - 1)))))
            bars_list.append(BAR_CHARS[char_idx])
        bars_str = " ".join(bars_list)

        state_styles = {
            "Initializing": ("yellow", "yellow"),
            "Calibrating": ("yellow", "yellow"),
            "Listening": ("bold green", "green"),
            "Voice Detected": ("bold bright_green", "bright_green"),
            "Transcribing": ("bold cyan", "cyan"),
            "Thinking": ("bold magenta", "magenta"),
            "Speaking": ("bold bright_cyan", "bright_cyan"),
        }
        badge_style, bar_style = state_styles.get(state, ("bold white", "white"))
        active_device = self.speaker_name if state == "Speaking" else self.mic_name

        meter_line = Text(no_wrap=True, overflow="ellipsis")
        meter_line.append(f"   {active_device:<31}    ", style="bold white")
        meter_line.append(bars_str, style=bar_style)
        meter_line.append("   ", style="dim")
        meter_line.append(f"[{state}]", style=badge_style)

        return Group(
            Rule(style="bright_black"),
            meter_line,
        )

    def _refresh(self) -> None:
        if self._live is not None:
            try:
                self._live.update(self._render())
            except Exception:
                pass

    def log_user(self, transcript: str) -> None:
        self.console.print(f"[bold green]Heard:[/bold green] {transcript}")

    def log_agent(self, reply: str) -> None:
        self.console.print(f"[bold bright_cyan]LeadSense:[/bold bright_cyan] {reply}\n")

    def log_info(self, message: str) -> None:
        self.console.print(f"[dim]{message}[/dim]")

    def log_error(self, message: str) -> None:
        self.console.print(f"[bold red]{message}[/bold red]")


# --- Microphone AudioSource with Live Meter Callback ---


class _MeteredSoundDeviceStream:
    """Stream wrapper compatible with SpeechRecognition's AudioSource stream interface."""

    def __init__(
        self,
        raw_stream: sd.RawInputStream,
        sample_rate: int,
        on_chunk: Callable[[bytes, int], None] | None = None,
    ) -> None:
        self._raw_stream = raw_stream
        self._sample_rate = sample_rate
        self._on_chunk = on_chunk

    def read(self, size: int) -> bytes:
        data, _overflowed = self._raw_stream.read(size)
        pcm = bytes(data)
        if self._on_chunk is not None:
            self._on_chunk(pcm, self._sample_rate)
        return pcm

    def pause(self) -> None:
        if self._raw_stream.active:
            self._raw_stream.stop()

    def resume(self) -> None:
        if not self._raw_stream.active:
            self._raw_stream.start()

    def close(self) -> None:
        try:
            if self._raw_stream.active:
                self._raw_stream.stop()
        finally:
            self._raw_stream.close()


class _MeteredPyAudioStream:
    """Wraps sr.Microphone.MicrophoneStream to feed chunks into the terminal waveform meter."""

    def __init__(
        self,
        inner_stream: object,
        sample_rate: int,
        on_chunk: Callable[[bytes, int], None] | None = None,
    ) -> None:
        self._inner = inner_stream
        self._sample_rate = sample_rate
        self._on_chunk = on_chunk

    def read(self, size: int) -> bytes:
        pcm = self._inner.read(size)
        if self._on_chunk is not None:
            self._on_chunk(pcm, self._sample_rate)
        return pcm

    def pause(self) -> None:
        pa_stream = getattr(self._inner, "pyaudio_stream", None)
        if pa_stream is not None and not pa_stream.is_stopped():
            pa_stream.stop_stream()

    def resume(self) -> None:
        pa_stream = getattr(self._inner, "pyaudio_stream", None)
        if pa_stream is not None and pa_stream.is_stopped():
            pa_stream.start_stream()

    def close(self) -> None:
        self._inner.close()


class SoundDeviceMicrophone(sr.AudioSource):
    """SpeechRecognition AudioSource powered by sounddevice (works on Python 3.14 Windows)."""

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int | None = None,
        chunk_size: int = 1024,
        on_chunk: Callable[[bytes, int], None] | None = None,
    ) -> None:
        device_info = sd.query_devices(device_index, "input")
        if sample_rate is None:
            sample_rate = int(device_info["default_samplerate"])

        self.device_index = device_index
        self.device_name = str(device_info.get("name", "Microphone"))
        self.SAMPLE_WIDTH = 2  # 16-bit signed PCM (int16)
        self.SAMPLE_RATE = sample_rate
        self.CHUNK = chunk_size
        self._on_chunk = on_chunk
        self.stream: _MeteredSoundDeviceStream | None = None

    def __enter__(self) -> "SoundDeviceMicrophone":
        raw_stream = sd.RawInputStream(
            samplerate=self.SAMPLE_RATE,
            blocksize=self.CHUNK,
            device=self.device_index,
            channels=1,
            dtype="int16",
        )
        raw_stream.start()
        self.stream = _MeteredSoundDeviceStream(
            raw_stream,
            self.SAMPLE_RATE,
            on_chunk=self._on_chunk,
        )
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self.stream is not None:
            try:
                self.stream.close()
            finally:
                self.stream = None


class MeteredPyAudioMicrophone(sr.Microphone):
    """Wraps sr.Microphone when PyAudio is installed so the terminal meter updates live."""

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int | None = None,
        chunk_size: int = 1024,
        on_chunk: Callable[[bytes, int], None] | None = None,
    ) -> None:
        super().__init__(device_index=device_index, sample_rate=sample_rate, chunk_size=chunk_size)
        self._on_chunk = on_chunk

    def __enter__(self) -> "MeteredPyAudioMicrophone":
        super().__enter__()
        if self.stream is not None:
            self.stream = _MeteredPyAudioStream(
                self.stream,
                self.SAMPLE_RATE,
                on_chunk=self._on_chunk,
            )
        return self


def get_audio_device_names() -> tuple[str, str]:
    """Return the system default input and output audio device names."""
    try:
        in_name = str(sd.query_devices(kind="input").get("name", "Default Microphone"))
    except Exception:
        in_name = "Default Microphone"
    try:
        out_name = str(sd.query_devices(kind="output").get("name", "Default Speakers"))
    except Exception:
        out_name = "Default Speakers"
    return in_name, out_name


def create_microphone(
    on_chunk: Callable[[bytes, int], None] | None = None,
) -> sr.AudioSource:
    """Open microphone at 16 kHz / 512-sample chunks for Silero VAD (falling back to device default)."""
    # try:
    #     return MeteredPyAudioMicrophone(on_chunk=on_chunk)
    # except AttributeError:
    #     return SoundDeviceMicrophone(on_chunk=on_chunk)
    try:
        return MeteredPyAudioMicrophone(
            sample_rate=SILERO_SAMPLE_RATE,
            chunk_size=SILERO_WINDOW_SAMPLES,
            on_chunk=on_chunk,
        )
    except AttributeError:
        try:
            sd.check_input_settings(samplerate=SILERO_SAMPLE_RATE, channels=1, dtype="int16")
            return SoundDeviceMicrophone(
                sample_rate=SILERO_SAMPLE_RATE,
                chunk_size=SILERO_WINDOW_SAMPLES,
                on_chunk=on_chunk,
            )
        except Exception:
            return SoundDeviceMicrophone(on_chunk=on_chunk)


# --- Silero VAD + STT Code from C:\Users\ziaah\Downloads\nexa-speech-lab\main.py ---


def create_vad_model() -> object:
    """Load the local bundled Silero VAD PyTorch model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return load_silero_vad()


def _pcm_to_16k_float32(pcm_bytes: bytes, src_rate: int) -> np.ndarray:
    """Convert 16-bit signed mono PCM bytes to 16 kHz float32 samples in [-1.0, 1.0]."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if src_rate == SILERO_SAMPLE_RATE or samples.size == 0:
        return samples
    target_len = max(1, int(round(samples.size * SILERO_SAMPLE_RATE / float(src_rate))))
    src_idx = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(dst_idx, src_idx, samples).astype(np.float32)


def listen_with_silero_vad(
    vad_model: object,
    source: sr.AudioSource,
    *,
    ui: TerminalVoiceUI | None = None,
    timeout: float | None = LISTEN_TIMEOUT_SECONDS,
    stop_event: threading.Event | None = None,
    speech_started_event: threading.Event | None = None,
    pre_roll_ms: int | None = None,
) -> sr.AudioData:
    """Capture a complete human speech utterance gated by neural Silero VAD."""
    if hasattr(vad_model, "reset_states"):
        vad_model.reset_states()  # type: ignore[attr-defined]

    window_ms = (SILERO_WINDOW_SAMPLES * 1000.0) / SILERO_SAMPLE_RATE  # 32.0 ms
    raw_chunk_ms = (source.CHUNK * 1000.0) / float(source.SAMPLE_RATE)
    pre_roll_duration_ms = VAD_PRE_ROLL_MS if pre_roll_ms is None else pre_roll_ms
    pre_roll_chunks = max(2, int(round(pre_roll_duration_ms / raw_chunk_ms)))
    min_speech_windows = max(1, int(round(VAD_MIN_SPEECH_MS / window_ms)))
    pause_windows = max(5, int(round((PAUSE_THRESHOLD_SECONDS * 1000.0) / window_ms)))
    timeout_windows = (
        int(round((timeout * 1000.0) / window_ms)) if timeout and timeout > 0 else None
    )
    end_threshold = max(0.2, VAD_THRESHOLD - 0.15)
    tail_keep_ms = 250.0  # Keep ~250 ms natural word ending

    pre_roll_pcm: collections.deque[bytes] = collections.deque(maxlen=pre_roll_chunks)
    speech_pcm: list[bytes] = []
    vad_float_buf = np.empty(0, dtype=np.float32)

    speech_started = False
    onset_streak = 0
    speech_windows = 0
    silence_windows = 0
    waited_windows = 0

    stream = source.stream
    assert stream is not None, "AudioSource must be entered inside a `with` block."

    while True:
        if stop_event is not None and stop_event.is_set() and not speech_started:
            break

        raw_chunk = stream.read(source.CHUNK)
        if not raw_chunk:
            break

        chunk_16k = _pcm_to_16k_float32(raw_chunk, source.SAMPLE_RATE)
        vad_float_buf = (
            chunk_16k
            if vad_float_buf.size == 0
            else np.concatenate((vad_float_buf, chunk_16k))
        )

        # If source.SAMPLE_RATE != 16000, buffer raw PCM before speech starts as well
        if not speech_started:
            pre_roll_pcm.append(raw_chunk)
        else:
            speech_pcm.append(raw_chunk)

        while vad_float_buf.size >= SILERO_WINDOW_SAMPLES:
            win = vad_float_buf[:SILERO_WINDOW_SAMPLES]
            vad_float_buf = vad_float_buf[SILERO_WINDOW_SAMPLES:]

            with torch.no_grad():
                tensor = torch.from_numpy(win.copy())
                speech_prob = float(vad_model(tensor, SILERO_SAMPLE_RATE).item())  # type: ignore[operator]

            if not speech_started:
                waited_windows += 1
                if speech_prob >= VAD_THRESHOLD:
                    onset_streak += 1
                    # Confirm speech onset after 2 consecutive windows (~64ms) or strong spike
                    if onset_streak >= 2 or speech_prob >= min(0.95, VAD_THRESHOLD + 0.25):
                        speech_started = True
                        speech_windows = onset_streak
                        silence_windows = 0
                        speech_pcm = list(pre_roll_pcm)
                        pre_roll_pcm.clear()
                        if ui is not None:
                            ui.set_state("Voice Detected")
                        if speech_started_event is not None:
                            speech_started_event.set()
                else:
                    onset_streak = 0
                    if timeout_windows is not None and waited_windows >= timeout_windows:
                        raise sr.WaitTimeoutError(
                            "listening timed out while waiting for Silero VAD speech onset"
                        )
            else:
                if speech_prob >= end_threshold:
                    speech_windows += 1
                    silence_windows = 0
                else:
                    silence_windows += 1
                    if silence_windows >= pause_windows:
                        # Discard ultra-brief false triggers (< vad_min_speech_ms)
                        if speech_windows < min_speech_windows:
                            speech_started = False
                            onset_streak = 0
                            speech_windows = 0
                            silence_windows = 0
                            waited_windows = 0
                            speech_pcm.clear()
                            if hasattr(vad_model, "reset_states"):
                                vad_model.reset_states()  # type: ignore[attr-defined]
                            if ui is not None:
                                ui.set_state("Listening")
                            continue

                        silence_ms = silence_windows * window_ms
                        trim_ms = max(0.0, silence_ms - tail_keep_ms)
                        trim_chunks = int(trim_ms / raw_chunk_ms)
                        if trim_chunks > 0 and len(speech_pcm) > trim_chunks:
                            speech_pcm = speech_pcm[:-trim_chunks]

                        return sr.AudioData(
                            b"".join(speech_pcm),
                            source.SAMPLE_RATE,
                            source.SAMPLE_WIDTH,
                        )

    return sr.AudioData(b"".join(speech_pcm), source.SAMPLE_RATE, source.SAMPLE_WIDTH)


def create_recognizer() -> sr.Recognizer:
    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = PAUSE_THRESHOLD_SECONDS
    return recognizer


# --- pyttsx3 TTS Synthesis & Direct Speaker Playback (No LiveKit) ---

_TTS_LOCK = threading.Lock()


def _synthesize_with_pyttsx3(text: str, *, rate: int, volume: float) -> str:
    """Synthesize speech using pyttsx3 into a temporary WAV file on an STA COM thread."""
    with _TTS_LOCK:
        com_initialized = False
        try:
            import pythoncom

            pythoncom.CoInitialize()
            com_initialized = True
        except ImportError:
            pythoncom = None  # type: ignore[assignment]

        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            engine = pyttsx3.Engine()
            engine.setProperty("rate", rate)
            engine.setProperty("volume", volume)
            engine.save_to_file(text, wav_path)
            engine.runAndWait()
            return wav_path
        except Exception:
            if os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass
            raise
        finally:
            if com_initialized and pythoncom is not None:
                pythoncom.CoUninitialize()


def _play_wav_to_speakers(
    wav_path: str,
    ui: TerminalVoiceUI | None = None,
    *,
    interrupt_event: threading.Event | None = None,
) -> None:
    """Play a pyttsx3-generated WAV directly to the active speakers and animate the meter."""
    if not os.path.exists(wav_path) or os.path.getsize(wav_path) <= 44:
        return

    try:
        with wave.open(wav_path, "rb") as wf:
            sample_rate = wf.getframerate()
            num_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            dtype_map = {1: "int8", 2: "int16", 4: "int32"}
            dtype = dtype_map.get(sample_width, "int16")
            chunk_frames = max(256, sample_rate // 25)  # ~40ms chunks

            with sd.RawOutputStream(
                samplerate=sample_rate,
                channels=num_channels,
                dtype=dtype,
            ) as out_stream:
                while True:
                    if interrupt_event is not None and interrupt_event.is_set():
                        break
                    pcm_chunk = wf.readframes(chunk_frames)
                    if not pcm_chunk:
                        break
                    out_stream.write(pcm_chunk)
                    if ui is not None and sample_width == 2:
                        ui.update_from_pcm(pcm_chunk, sample_rate=sample_rate)
        return
    except Exception:
        # Fallback to built-in Windows PlaySound if sounddevice output stream fails
        try:
            import winsound

            with wave.open(wav_path, "rb") as wf:
                duration = wf.getnframes() / float(wf.getframerate())

            winsound.PlaySound(
                wav_path,
                winsound.SND_FILENAME | winsound.SND_ASYNC,
            )
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                if interrupt_event is not None and interrupt_event.is_set():
                    winsound.PlaySound(None, winsound.SND_PURGE)
                    break
                time.sleep(0.01)
        except Exception:
            pass


def _pause_microphone(source: sr.AudioSource | None) -> None:
    stream = getattr(source, "stream", None)
    if stream is not None and hasattr(stream, "pause"):
        stream.pause()


def _resume_microphone(source: sr.AudioSource | None) -> None:
    stream = getattr(source, "stream", None)
    if stream is not None and hasattr(stream, "resume"):
        stream.resume()


def speak_text(
    text: str,
    *,
    source: sr.AudioSource | None = None,
    ui: TerminalVoiceUI | None = None,
    vad_model: object | None = None,
) -> sr.AudioData | None:
    """Speak text aloud and return an utterance that interrupted playback, if any."""
    cleaned = text.strip()
    if not cleaned:
        return None

    if ui is not None:
        ui.log_agent(cleaned)
        ui.set_state("Speaking", reset_bars=True)
    else:
        print(f"\nLeadSense: {cleaned}", flush=True)

    _pause_microphone(source)
    wav_path: str | None = None
    interrupted_audio: sr.AudioData | None = None
    try:
        # Synthesize in a dedicated thread so COM STA is always clean even after torch/Qdrant init
        result_holder: dict[str, str | Exception] = {}

        def _worker() -> None:
            try:
                result_holder["path"] = _synthesize_with_pyttsx3(
                    cleaned,
                    rate=settings.tts_rate,
                    volume=settings.tts_volume,
                )
            except Exception as exc:
                result_holder["error"] = exc

        synth_thread = threading.Thread(target=_worker, daemon=True)
        synth_thread.start()
        synth_thread.join()

        if "error" in result_holder:
            raise result_holder["error"]  # type: ignore[misc]

        wav_path = str(result_holder.get("path", ""))
        if wav_path and source is not None and vad_model is not None:
            speech_started = threading.Event()
            stop_monitor = threading.Event()
            monitor_ready = threading.Event()
            monitor_result: dict[str, sr.AudioData | Exception] = {}

            def _monitor_for_barge_in() -> None:
                monitor_ready.set()
                try:
                    monitor_result["audio"] = listen_with_silero_vad(
                        vad_model,
                        source,
                        ui=ui,
                        timeout=None,
                        stop_event=stop_monitor,
                        speech_started_event=speech_started,
                        pre_roll_ms=100,
                    )
                except Exception as exc:
                    monitor_result["error"] = exc
                    speech_started.set()

            _resume_microphone(source)
            monitor_thread = threading.Thread(
                target=_monitor_for_barge_in,
                name="voice-barge-in",
                daemon=True,
            )
            monitor_thread.start()
            monitor_ready.wait()
            try:
                _play_wav_to_speakers(
                    wav_path,
                    ui=ui,
                    interrupt_event=speech_started,
                )
            finally:
                stop_monitor.set()
                monitor_thread.join()

            if "error" in monitor_result:
                raise RuntimeError(
                    "Microphone VAD failed during speech playback"
                ) from monitor_result["error"]
            audio = monitor_result.get("audio")
            if speech_started.is_set() and isinstance(audio, sr.AudioData) and audio.frame_data:
                interrupted_audio = audio
        elif wav_path:
            _play_wav_to_speakers(wav_path, ui=ui)
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
        if ui is not None and interrupted_audio is None:
            ui.set_state("Listening", reset_bars=True)
        _resume_microphone(source)
    return interrupted_audio


# --- LangChain Agent Helpers ---


def _extract_ai_reply(messages: list[BaseMessage]) -> str:
    """Return the latest AIMessage text while filtering out internal ToolMessage results."""
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            continue
        if isinstance(message, AIMessage):
            text = getattr(message, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
            if isinstance(message.content, str) and message.content.strip():
                return message.content.strip()
    return ""


def generate_agent_reply(
    user_text: str,
    conversation_history: list[BaseMessage],
) -> tuple[str, list[BaseMessage]]:
    updated_input = [*conversation_history, HumanMessage(content=user_text)]
    result = agenticsense_agent.invoke({"messages": updated_input})
    updated_history = list(result.get("messages", updated_input))
    return _extract_ai_reply(updated_history), updated_history


# --- Nexa Speech Lab Listen Loop (No LiveKit) ---


def listen_loop(
    recognizer: sr.Recognizer,
    vad_model: object,
    source: sr.AudioSource,
    ui: TerminalVoiceUI,
    conversation_history: list[BaseMessage],
    pending_audio: sr.AudioData | None = None,
) -> None:
    ui.set_state("Listening", reset_bars=True)

    while True:
        if pending_audio is not None:
            audio, pending_audio = pending_audio, None
        else:
            try:
                # audio = recognizer.listen(source, timeout=LISTEN_TIMEOUT_SECONDS)
                audio = listen_with_silero_vad(
                    vad_model,
                    source,
                    ui=ui,
                    timeout=LISTEN_TIMEOUT_SECONDS,
                )
            except sr.WaitTimeoutError:
                # Silence: keep waiting without spamming the terminal or sending empty audio.
                continue

        if not audio.frame_data:
            continue

        ui.set_state("Transcribing", reset_bars=True)
        try:
            transcript = recognizer.recognize_google(audio, language=LANGUAGE)
        except sr.UnknownValueError:
            ui.log_info("Could not understand audio. Please speak clearly.")
            ui.set_state("Listening", reset_bars=True)
            continue
        except sr.RequestError as exc:
            ui.log_error(f"Network/Service Error: Google Speech Recognition request failed ({exc}).")
            ui.set_state("Listening", reset_bars=True)
            continue

        if not transcript or not transcript.strip():
            ui.set_state("Listening", reset_bars=True)
            continue

        transcript = normalize_stt_transcript(transcript.strip())
        ui.log_user(transcript)

        ui.set_state("Thinking", reset_bars=True)
        try:
            reply, conversation_history = generate_agent_reply(
                transcript,
                conversation_history,
            )
            if reply:
                pending_audio = speak_text(
                    reply,
                    source=source,
                    ui=ui,
                    vad_model=vad_model,
                )
        except Exception as exc:
            ui.log_error(f"Agent Error: Failed to generate response ({exc}).")

        ui.set_state("Listening", reset_bars=True)


def main() -> int:
    mic_name, speaker_name = get_audio_device_names()
    recognizer = create_recognizer()
    vad_model = create_vad_model()
    conversation_history: list[BaseMessage] = []

    with TerminalVoiceUI(mic_name=mic_name, speaker_name=speaker_name) as ui:
        try:
            microphone = create_microphone(on_chunk=ui.update_from_pcm)
        except (AttributeError, OSError, Exception) as exc:
            ui.log_error(f"Microphone Error: Failed to initialize microphone ({exc}).")
            return 1

        try:
            with microphone as source:
                # Previous energy-threshold calibration (replaced by neural Silero VAD):
                # ui.set_state("Calibrating")
                # recognizer.adjust_for_ambient_noise(source, duration=1)
                # recognizer.energy_threshold = max(
                #     recognizer.energy_threshold,
                #     MIN_ENERGY_THRESHOLD,
                # )

                # Initial greeting (mirrors original assistant introduction without LiveKit)
                ui.set_state("Thinking", reset_bars=True)
                pending_audio: sr.AudioData | None = None
                intro_prompt = (
                    "Introduce yourself as internal AI sales and qualification voice assistant and ask which "
                    "business workflow or challenge the user would like to discuss."
                )
                try:
                    greeting, conversation_history = generate_agent_reply(
                        intro_prompt,
                        conversation_history,
                    )
                    if greeting:
                        pending_audio = speak_text(
                            greeting,
                            source=source,
                            ui=ui,
                            vad_model=vad_model,
                        )
                except Exception as exc:
                    ui.log_error(f"Greeting Warning: Could not generate initial greeting ({exc}).")

                # listen_loop(recognizer, source, ui, conversation_history)
                listen_loop(
                    recognizer,
                    vad_model,
                    source,
                    ui,
                    conversation_history,
                    pending_audio=pending_audio,
                )
        except KeyboardInterrupt:
            ui.log_info("\nExiting Voice Assistant.")
            return 0
        except OSError as exc:
            ui.log_error(f"Microphone Error: Audio device failure ({exc}).")
            return 1

    return 0


if __name__ == "__main__":
    # agents.cli.run_app(server)
    sys.exit(main())
