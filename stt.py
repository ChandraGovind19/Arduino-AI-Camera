"""
stt.py — Speech to Text via Moonshine tiny-en + ffmpeg
Uses energy-based silence detection to cut chunks at natural pause
boundaries rather than fixed time intervals, eliminating sentence bleeding.
"""

import os
import queue
import subprocess
import threading
import numpy as np
from datetime import datetime

SAMPLE_RATE     = 16000
# Accumulate up to this many seconds before forcing a cut
MAX_CHUNK_SECS  = 8
MAX_CHUNK_BYTES = SAMPLE_RATE * 2 * MAX_CHUNK_SECS

# Minimum audio before we consider cutting (avoid tiny fragments)
MIN_CHUNK_SECS  = 4
MIN_CHUNK_BYTES = SAMPLE_RATE * 2 * MIN_CHUNK_SECS

# Silence detection parameters
# Window size for RMS energy calculation (100ms)
SILENCE_WINDOW  = int(SAMPLE_RATE * 0.1)
# RMS threshold below which audio is considered silence (0-1 scale)
SILENCE_THRESH  = 0.025
# How many consecutive silent windows before we cut (400ms)
SILENCE_COUNT   = 4


def _log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] [STT] {msg}")


def _is_duplicate(text: str, last_text: str, threshold: float = 0.6) -> bool:
    if not last_text or not text:
        return False
    t  = text.lower().strip()
    lt = last_text.lower().strip()
    if t in lt or lt in t:
        return True
    words_text = set(t.split())
    words_last = set(lt.split())
    if not words_text:
        return False
    return len(words_text & words_last) / len(words_text) > threshold


def _find_silence_cut(pcm_bytes: bytes, min_bytes: int) -> int:
    """
    Find the best cut point in a PCM buffer by looking for a silence
    region after min_bytes have been accumulated.

    Returns byte offset of best cut point, or len(pcm_bytes) if no
    silence found (caller should cut at max length).
    """
    if len(pcm_bytes) < min_bytes:
        return len(pcm_bytes)

    # Convert to float32 for energy calculation
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    samples /= 32768.0

    # Only look for silence after minimum chunk length
    min_sample = min_bytes // 2
    silent_count = 0
    best_cut = -1

    i = min_sample
    while i + SILENCE_WINDOW < len(samples):
        window = samples[i:i + SILENCE_WINDOW]
        rms = float(np.sqrt(np.mean(window ** 2)))

        if rms < SILENCE_THRESH:
            silent_count += 1
            if silent_count >= SILENCE_COUNT:
                # Found a silence region — cut at start of it
                best_cut = (i - SILENCE_WINDOW * (SILENCE_COUNT - 1)) * 2
                break
        else:
            silent_count = 0

        i += SILENCE_WINDOW

    if best_cut > min_bytes:
        return best_cut

    # No silence found — return full buffer length to force cut at max
    return len(pcm_bytes)


class STTManager:
    """
    Moonshine STT with silence-aware chunking.

    Producer: accumulates audio and cuts at silence boundaries
    Consumer: transcribes chunks as they arrive
    """

    def __init__(self) -> None:
        self._producer_thread = None
        self._consumer_thread = None
        self._proc            = None
        self._stop            = threading.Event()
        self._running         = False
        self._transcriber     = None
        self._model_lock      = threading.Lock()
        self._loading         = False
        self._audio_queue     = queue.Queue(maxsize=2)
        self.result_queue     = queue.Queue(maxsize=100)
        self._last_error      = ""

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, rtsp_url: str) -> None:
        if self._running:
            _log("Already running.", "WARN")
            return
        if self._loading:
            _log("Model still loading.", "WARN")
            return

        self._stop.clear()
        while not self._audio_queue.empty():
            try: self._audio_queue.get_nowait()
            except queue.Empty: break

        self._running    = True
        self._last_error = ""

        self._consumer_thread = threading.Thread(
            target=self._consumer, daemon=True, name="STT-Consumer"
        )
        self._producer_thread = threading.Thread(
            target=self._producer, args=(rtsp_url,),
            daemon=True, name="STT-Producer"
        )
        self._consumer_thread.start()
        self._producer_thread.start()
        _log(f"STT pipeline started for {rtsp_url}")

    def stop(self) -> None:
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try: self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired: self._proc.kill()
        try: self._audio_queue.put_nowait(None)
        except queue.Full:
            try: self._audio_queue.get_nowait()
            except queue.Empty: pass
            try: self._audio_queue.put_nowait(None)
            except queue.Full: pass
        if self._producer_thread and self._producer_thread.is_alive():
            self._producer_thread.join(timeout=8)
        if self._consumer_thread and self._consumer_thread.is_alive():
            self._consumer_thread.join(timeout=12)
        self._running  = False
        self._loading  = False
        _log("STT stopped.")

    def is_running(self) -> bool:
        return self._running

    def status(self) -> dict:
        return {
            "running": self._running,
            "loading": self._loading,
            "error":   self._last_error,
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _push(self, text: str) -> None:
        payload = {
            "type": "transcript",
            "data": {"text": text, "ts": datetime.now().strftime("%H:%M:%S")},
        }
        if self.result_queue.full():
            try: self.result_queue.get_nowait()
            except queue.Empty: pass
        self.result_queue.put_nowait(payload)

    def _load_model(self) -> bool:
        if self._transcriber is not None:
            return True
        with self._model_lock:
            if self._transcriber is not None:
                return True
            self._loading = True
            try:
                _log("Loading Moonshine tiny-en...")
                from moonshine_voice import Transcriber, ModelArch
                from moonshine_voice.utils import get_assets_path
                model_path = str(get_assets_path() / "tiny-en")
                self._transcriber = Transcriber(
                    model_path=model_path,
                    model_arch=ModelArch.TINY,
                )
                _log("Moonshine tiny-en loaded.")
                return True
            except Exception as e:
                self._last_error = f"Model load failed: {e}"
                _log(self._last_error, "ERROR")
                self._running = False
                return False
            finally:
                self._loading = False

    def _build_ffmpeg_cmd(self, rtsp_url: str) -> list:
        return [
            "ffmpeg",
            "-loglevel",                    "quiet",
            "-rtsp_transport",              "tcp",
            "-use_wallclock_as_timestamps", "1",
            "-i",                           rtsp_url,
            "-vn",
            "-af", (
                "volume=20dB,"
                "highpass=f=200,"
                "lowpass=f=3000,"
                "afftdn=nf=-35,"
                "afftdn=nf=-35,"
                "dynaudnorm=p=0.9"
            ),
            "-acodec", "pcm_s16le",
            "-ar",     "16000",
            "-ac",     "1",
            "-f",      "s16le",
            "pipe:1",
        ]

    def _pcm_to_float(self, pcm_bytes: bytes) -> list:
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        arr /= 32768.0
        return arr.tolist()

    # ── Producer ──────────────────────────────────────────────────────────────

    def _producer(self, rtsp_url: str) -> None:
        while not self._stop.is_set():
            _log("Producer: opening audio stream...")
            try:
                self._proc = subprocess.Popen(
                    self._build_ffmpeg_cmd(rtsp_url),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                self._last_error = "ffmpeg not found."
                _log(self._last_error, "ERROR")
                self._running = False
                try: self._audio_queue.put_nowait(None)
                except queue.Full: pass
                return

            _log("Producer: capturing...")
            buffer = b""

            try:
                while not self._stop.is_set():
                    chunk = self._proc.stdout.read(4096)
                    if not chunk:
                        _log("Producer: stream ended.", "WARN")
                        break
                    buffer += chunk

                    # Check for a silence cut point once we have min audio
                    if len(buffer) >= MIN_CHUNK_BYTES:
                        cut = _find_silence_cut(buffer, MIN_CHUNK_BYTES)

                        # If silence found or buffer hit max, send chunk
                        if cut < len(buffer) or len(buffer) >= MAX_CHUNK_BYTES:
                            cut   = min(cut, len(buffer))
                            # Round cut to int16 boundary
                            cut   = (cut // 2) * 2
                            pcm   = buffer[:cut]
                            buffer = buffer[cut:]

                            secs = len(pcm) / (SAMPLE_RATE * 2)
                            _log(f"Producer: cut at {secs:.1f}s "
                                 f"({'silence' if cut < MAX_CHUNK_BYTES else 'max'})")

                            try:
                                self._audio_queue.put(pcm, timeout=0.1)
                            except queue.Full:
                                # Consumer busy — drop oldest, queue fresh
                                try: self._audio_queue.get_nowait()
                                except queue.Empty: pass
                                try: self._audio_queue.put_nowait(pcm)
                                except queue.Full: pass

            except Exception as e:
                _log(f"Producer error: {e}", "ERROR")
            finally:
                if self._proc and self._proc.poll() is None:
                    self._proc.terminate()
                    self._proc.wait()

            if not self._stop.is_set():
                self._stop.wait(timeout=2)

        try: self._audio_queue.put_nowait(None)
        except queue.Full:
            try: self._audio_queue.get_nowait()
            except queue.Empty: pass
            try: self._audio_queue.put_nowait(None)
            except queue.Full: pass
        _log("Producer: exited.")

    # ── Consumer ──────────────────────────────────────────────────────────────

    def _consumer(self) -> None:
        if not self._load_model():
            self._running = False
            return

        _log("Consumer: ready.")
        last_text = ""

        while not self._stop.is_set():
            try:
                pcm = self._audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            if pcm is None:
                break

            audio = self._pcm_to_float(pcm)
            t     = datetime.now()

            try:
                result  = self._transcriber.transcribe_without_streaming(
                    audio, sample_rate=SAMPLE_RATE
                )
                text    = " ".join(line.text for line in result.lines).strip()
                elapsed = (datetime.now() - t).total_seconds()

                if text:
                    if _is_duplicate(text, last_text):
                        _log(f"Consumer: [{elapsed:.1f}s] duplicate → {text}")
                    else:
                        _log(f"Consumer: [{elapsed:.1f}s] → {text}")
                        self._push(text)
                        last_text = text
                else:
                    _log(f"Consumer: [{elapsed:.1f}s] no speech")

            except Exception as e:
                _log(f"Consumer error: {e}", "ERROR")

        self._running = False
        _log("Consumer: exited.")