"""100% local Apple Silicon voice capture & MLX Speech-to-Text for Mantis.

Zero cloud APIs, zero external apps:
- `MicRecorder`: non-blocking 16 kHz mono audio capture via `sounddevice` with live
  RMS level metering for the floating Wispr-Flow-style bottom pill.
- `LocalMLXTranscriber`: runs `mlx-community/whisper-base.en-mlx` (~65 ms, 0.15 GB RAM)
  or `mlx-community/whisper-small.en-mlx` natively on M4 Metal GPU via `mlx_audio.stt`,
  with desktop-command prompt conditioning and silence/hallucination filtering.
"""

from __future__ import annotations

import re
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000

DEFAULT_STT_MODEL = "mlx-community/whisper-base.en-mlx"
DEFAULT_STT_PROCESSOR_MAP: dict[str, str] = {
    "mlx-community/whisper-base.en-mlx": "openai/whisper-base.en",
    "mlx-community/whisper-small.en-mlx": "openai/whisper-small.en",
    "mlx-community/whisper-tiny.en-mlx": "openai/whisper-tiny.en",
    "mlx-community/whisper-large-v3-turbo": "openai/whisper-large-v3-turbo",
}

DESKTOP_COMMAND_PROMPT = (
    "macOS voice commands: open Finder, open Maps, open Chrome, open Slack, "
    "open System Settings, close this tab, new tab, reopen tab, next tab, "
    "previous tab, refresh, go back, go forward, scroll down, scroll up, "
    "copy, paste, undo, save, click Export CSV, toggle dark mode, Bluetooth, "
    "fill this form with my profile."
)

# Common Whisper hallucinations emitted on silent/click-only recordings
_HALLUCINATION_RE = re.compile(
    r"^(?:"
    r"thank\s+you(?:\s+for\s+watching)?|"
    r"thanks(?:\s+for\s+watching)?|"
    r"you|"
    r"bye|"
    r"okay|"
    r"\[.*\]|\(.*\)|"
    r"\.+|"
    r"subtitles?.*|"
    r"subscribe.*"
    r")$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TranscriptionResult:
    """Output of a single local MLX speech-to-text pass."""

    text: str
    raw_text: str
    latency_ms: float
    audio_duration_s: float
    rms: float
    filtered_as_silence: bool = False
    zero_signal: bool = False


def clean_transcript(raw_text: str) -> str:
    """Normalize Whisper output and drop known silence hallucinations."""
    text = re.sub(r"\s+", " ", (raw_text or "").strip())
    # Drop bracketed sound tags like [BLANK_AUDIO] or (music)
    text = re.sub(r"[\[(][^\])]{1,30}[\])]", "", text).strip()
    if not text:
        return ""
    stripped = text.strip(".,!?;:\"' ")
    if not stripped or _HALLUCINATION_RE.match(stripped):
        return ""
    return text


def compute_audio_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))


class MicRecorder:
    """Non-blocking 16 kHz mono microphone recorder with live audio level metering."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        max_duration_s: float = 15.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.max_duration_s = float(max_duration_s)
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._total_frames: int = 0
        self._max_frames: int = int(self.sample_rate * self.max_duration_s)
        self._stream: Any = None
        self._recording: bool = False
        self._level: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def current_level(self) -> float:
        """Normalized live mic level in [0.0, 1.0] for UI waveform feedback."""
        return self._level

    def start(self) -> None:
        import sounddevice as sd

        with self._lock:
            if self._recording:
                return
            self._chunks = []
            self._total_frames = 0
            self._level = 0.0
            self._recording = True

        def _callback(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            mono = indata[:, 0].copy() if indata.ndim == 2 else indata.copy()
            rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
            # Scale typical speech RMS (~0.01-0.12) smoothly into [0, 1]
            self._level = min(1.0, rms * 10.0)
            with self._lock:
                if not self._recording:
                    return
                if self._total_frames < self._max_frames:
                    self._chunks.append(mono)
                    self._total_frames += len(mono)

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=512,
            callback=_callback,
        )
        stream.start()
        with self._lock:
            self._stream = stream

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            stream = self._stream
            self._stream = None
            chunks = self._chunks
            self._chunks = []
            self._level = 0.0

        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

        if not chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


class LocalMLXTranscriber:
    """Fast resident Apple Silicon Whisper transcriber (~65 ms, ~0.15 GB RAM)."""

    def __init__(
        self,
        model_id: str = DEFAULT_STT_MODEL,
        *,
        processor_id: str | None = None,
        initial_prompt: str = DESKTOP_COMMAND_PROMPT,
        min_duration_s: float = 0.18,
        min_rms: float = 0.0008,
    ) -> None:
        import mlx.core as mx
        from mlx_audio.stt import load
        from transformers import WhisperProcessor

        self.model_id = model_id
        self.processor_id = processor_id or DEFAULT_STT_PROCESSOR_MAP.get(model_id, model_id)
        self.initial_prompt = initial_prompt
        self.min_duration_s = float(min_duration_s)
        self.min_rms = float(min_rms)

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not load WhisperProcessor")
            self.model = load(self.model_id)
        if getattr(self.model, "_processor", None) is None:
            self.model._processor = WhisperProcessor.from_pretrained(self.processor_id)
        mx.eval(self.model.parameters())
        self.load_time_s = round(time.perf_counter() - t0, 3)

    def warmup(self) -> None:
        """Compile Metal shaders upfront on a 0.5s silent buffer."""
        dummy = np.zeros((SAMPLE_RATE // 2,), dtype=np.float32)
        self.model.generate(
            dummy,
            language="en",
            condition_on_previous_text=False,
            return_timestamps=False,
            initial_prompt=self.initial_prompt,
        )

    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> TranscriptionResult:
        """Transcribe 16 kHz mono float32 audio locally on Apple Silicon MLX."""
        audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        duration_s = len(audio) / float(sample_rate)
        rms = compute_audio_rms(audio)

        zero_signal = audio.size > 0 and rms < 1e-6
        if duration_s < self.min_duration_s or rms < self.min_rms:
            return TranscriptionResult(
                text="",
                raw_text="",
                latency_ms=0.0,
                audio_duration_s=round(duration_s, 2),
                rms=round(rms, 6),
                filtered_as_silence=True,
                zero_signal=zero_signal,
            )

        t0 = time.perf_counter()
        out = self.model.generate(
            audio,
            language="en",
            condition_on_previous_text=False,
            return_timestamps=False,
            initial_prompt=self.initial_prompt,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw_text = str(getattr(out, "text", "") or "").strip()
        cleaned = clean_transcript(raw_text)
        return TranscriptionResult(
            text=cleaned,
            raw_text=raw_text,
            latency_ms=latency_ms,
            audio_duration_s=round(duration_s, 2),
            rms=round(rms, 5),
            filtered_as_silence=(cleaned == ""),
        )
