"""100% local Apple Silicon voice capture, VAD endpointing & pluggable STT for Mantis.

Zero cloud APIs, zero external apps:
- `MicRecorder`: non-blocking 16 kHz mono audio capture via `sounddevice` with live
  RMS level metering for the floating Wispr-Flow-style bottom pill.
- `LocalMLXTranscriber` (default): runs `mlx-community/whisper-base.en-mlx` (~65 ms,
  0.15 GB RAM) natively on M4 Metal GPU via `mlx_audio.stt`, paired with zero-latency
  hold-to-talk (`Right ⌥`) and desktop-command prompt conditioning.
- `SherpaOnnxParakeetTranscriber` (optional Phase 11 backend): runs NVIDIA Parakeet TDT
  0.6B int8 locally via `sherpa-onnx` for improved proper-noun/app-name WER without
  requiring Metal GPU contention.
- `SpeechEndpointDetector` & `strip_wake_phrase`: pure-Python streaming VAD endpointing
  (compatible with optional Silero VAD probability hooks) and wake-phrase extraction for
  optional hands-free voice mode.
"""

from __future__ import annotations

import re
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

SAMPLE_RATE = 16_000

DEFAULT_STT_MODEL = "mlx-community/whisper-base.en-mlx"
DEFAULT_STT_PROCESSOR_MAP: dict[str, str] = {
    "mlx-community/whisper-base.en-mlx": "openai/whisper-base.en",
    "mlx-community/whisper-small.en-mlx": "openai/whisper-small.en",
    "mlx-community/whisper-tiny.en-mlx": "openai/whisper-tiny.en",
    "mlx-community/whisper-large-v3-turbo": "openai/whisper-large-v3-turbo",
}

DEFAULT_WAKE_PHRASES: tuple[str, ...] = ("hey mantis", "ok mantis", "okay mantis", "mantis")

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
    """Output of a single local speech-to-text pass."""

    text: str
    raw_text: str
    latency_ms: float
    audio_duration_s: float
    rms: float
    filtered_as_silence: bool = False
    zero_signal: bool = False
    backend: str = "whisper_mlx"


class STTBackend(Protocol):
    """Pluggable local speech-to-text backend interface."""

    def warmup(self) -> None: ...

    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> TranscriptionResult: ...


def clean_transcript(raw_text: str) -> str:
    """Normalize STT output and drop known silence hallucinations."""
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


def strip_wake_phrase(
    text: str,
    *,
    wake_phrases: Sequence[str] = DEFAULT_WAKE_PHRASES,
) -> tuple[bool, str]:
    """Check whether `text` starts with a wake phrase and return `(matched, remaining_command)`.

    Examples:
    - `"Hey Mantis, open Finder"` -> `(True, "open Finder")`
    - `"Mantis click Forward"` -> `(True, "click Forward")`
    - `"Hey Mantis"` -> `(True, "")`
    - `"open Finder"` -> `(False, "open Finder")`
    - `"the praying mantis"` -> `(False, "the praying mantis")`
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return False, ""
    ordered = sorted((p.strip() for p in wake_phrases if p.strip()), key=len, reverse=True)
    for phrase in ordered:
        pattern = re.compile(
            rf"^(?:{re.escape(phrase)})(?:[\s,.:;!\-]+(.*))?$",
            re.IGNORECASE,
        )
        m = pattern.match(cleaned)
        if m:
            rest = (m.group(1) or "").strip(" ,.:;!-")
            return True, rest
    return False, cleaned


class SpeechEndpointDetector:
    """Lightweight streaming VAD endpointing state machine for optional hands-free mode.

    Works out-of-the-box with pure-Python RMS energy thresholding AND accepts an optional
    `vad_prob_fn(frame_16k) -> float` hook (e.g. Silero VAD ONNX via `sherpa-onnx` or
    `onnxruntime`) for noisy environments.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        start_rms: float = 0.012,
        end_rms: float = 0.006,
        vad_threshold: float = 0.50,
        min_speech_ms: float = 180.0,
        silence_timeout_ms: float = 320.0,
        max_utterance_ms: float = 12_000.0,
        vad_prob_fn: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.start_rms = float(start_rms)
        self.end_rms = float(end_rms)
        self.vad_threshold = float(vad_threshold)
        self.min_speech_ms = float(min_speech_ms)
        self.silence_timeout_ms = float(silence_timeout_ms)
        self.max_utterance_ms = float(max_utterance_ms)
        self._vad_prob_fn = vad_prob_fn
        self.reset()

    def reset(self) -> None:
        self._in_speech: bool = False
        self._speech_ms: float = 0.0
        self._silence_ms: float = 0.0
        self._total_ms: float = 0.0
        self._chunks: list[np.ndarray] = []

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def _frame_has_voice(self, frame: np.ndarray) -> bool:
        if self._vad_prob_fn is not None:
            prob = float(self._vad_prob_fn(frame))
            threshold = self.vad_threshold if not self._in_speech else self.vad_threshold * 0.75
            return prob >= threshold
        rms = compute_audio_rms(frame)
        return rms >= (self.end_rms if self._in_speech else self.start_rms)

    def push_frame(self, frame_16k: np.ndarray) -> np.ndarray | None:
        """Feed one audio chunk; returns concatenated utterance audio when speech endpoints."""
        mono = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return None
        frame_ms = (mono.size / float(self.sample_rate)) * 1000.0
        voiced = self._frame_has_voice(mono)

        if not self._in_speech:
            if voiced:
                self._in_speech = True
                self._speech_ms = frame_ms
                self._silence_ms = 0.0
                self._total_ms = frame_ms
                self._chunks = [mono.copy()]
            return None

        self._chunks.append(mono.copy())
        self._total_ms += frame_ms
        if voiced:
            self._speech_ms += frame_ms
            self._silence_ms = 0.0
        else:
            self._silence_ms += frame_ms

        if self._total_ms >= self.max_utterance_ms or self._silence_ms >= self.silence_timeout_ms:
            if self._speech_ms >= self.min_speech_ms and self._chunks:
                utterance = np.concatenate(self._chunks, axis=0).astype(np.float32, copy=False)
                self.reset()
                return utterance
            self.reset()
        return None

    def flush(self) -> np.ndarray | None:
        """Force-emit any buffered speech meeting `min_speech_ms` (e.g. on manual stop)."""
        if self._in_speech and self._speech_ms >= self.min_speech_ms and self._chunks:
            utterance = np.concatenate(self._chunks, axis=0).astype(np.float32, copy=False)
            self.reset()
            return utterance
        self.reset()
        return None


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
                backend="whisper_mlx",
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
            backend="whisper_mlx",
        )


def is_sherpa_onnx_available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401  # type: ignore[import-not-found]

        return True
    except ImportError:
        return False


class SherpaOnnxParakeetTranscriber:
    """Optional `sherpa-onnx` NVIDIA Parakeet TDT 0.6B int8 offline recognizer.

    Runs on CPU / CoreML (zero Metal GPU contention with Mantis MLX) and yields lower WER
    on proper nouns and macOS app names. Lazily imports `sherpa_onnx` so default Mantis
    installs need zero extra dependencies.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        num_threads: int = 4,
        provider: str = "cpu",
        min_duration_s: float = 0.18,
        min_rms: float = 0.0008,
        recognizer: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.num_threads = int(num_threads)
        self.provider = str(provider)
        self.min_duration_s = float(min_duration_s)
        self.min_rms = float(min_rms)
        self.load_time_s: float = 0.0

        if recognizer is not None:
            self._recognizer = recognizer
            return

        if self.model_dir is None or not self.model_dir.is_dir():
            raise FileNotFoundError(
                "Parakeet TDT model directory not found. Download a sherpa-onnx Parakeet TDT int8 "
                "bundle (encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt) and "
                "pass --parakeet-dir."
            )

        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency `sherpa-onnx` is not installed. Install it via "
                "`pip install sherpa-onnx` to enable the Parakeet TDT voice backend."
            ) from exc

        encoder = self._find_onnx_file("encoder")
        decoder = self._find_onnx_file("decoder")
        joiner = self._find_onnx_file("joiner")
        tokens = self.model_dir / "tokens.txt"
        if not tokens.is_file():
            raise FileNotFoundError(f"Missing tokens.txt in {self.model_dir}")

        t0 = time.perf_counter()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=self.num_threads,
            provider=self.provider,
            model_type="nemo_transducer",
        )
        self.load_time_s = round(time.perf_counter() - t0, 3)

    def _find_onnx_file(self, stem: str) -> Path:
        assert self.model_dir is not None
        for name in (f"{stem}.int8.onnx", f"{stem}.onnx"):
            candidate = self.model_dir / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Missing {stem}.int8.onnx (or {stem}.onnx) in {self.model_dir}")

    def warmup(self) -> None:
        dummy = np.zeros((SAMPLE_RATE // 4,), dtype=np.float32)
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, dummy)
        self._recognizer.decode_stream(stream)

    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> TranscriptionResult:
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
                backend="parakeet_onnx",
            )

        t0 = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(int(sample_rate), audio)
        self._recognizer.decode_stream(stream)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw_text = str(getattr(stream.result, "text", "") or "").strip()
        cleaned = clean_transcript(raw_text)
        return TranscriptionResult(
            text=cleaned,
            raw_text=raw_text,
            latency_ms=latency_ms,
            audio_duration_s=round(duration_s, 2),
            rms=round(rms, 5),
            filtered_as_silence=(cleaned == ""),
            backend="parakeet_onnx",
        )


def create_transcriber(
    *,
    backend: str = "whisper_mlx",
    model_id: str = DEFAULT_STT_MODEL,
    parakeet_dir: str | Path | None = None,
) -> STTBackend:
    """Factory returning the requested local STT backend (default: Whisper MLX)."""
    choice = (backend or "whisper_mlx").strip().lower()
    if choice in ("whisper", "whisper_mlx", "mlx"):
        return LocalMLXTranscriber(model_id=model_id)
    if choice in ("parakeet", "parakeet_onnx", "sherpa", "sherpa_onnx"):
        return SherpaOnnxParakeetTranscriber(model_dir=parakeet_dir)
    raise ValueError(f"Unsupported STT backend: {backend!r} (expected 'whisper_mlx' or 'parakeet_onnx')")
