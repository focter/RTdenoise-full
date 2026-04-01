"""Audio output: to file or PulseAudio (via pacat subprocess)."""
import numpy as np
import subprocess
import threading
import queue
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class FileOutput:
    """Collect processed frames and save to WAV file."""

    def __init__(self, filepath: str, sample_rate: int = 48000):
        self.filepath = filepath
        self.sample_rate = sample_rate
        self._frames = []
        self._lock = threading.Lock()

    def write(self, frame: np.ndarray):
        with self._lock:
            self._frames.append(frame.copy())

    def save(self):
        from src.utils.audio import save_audio
        with self._lock:
            if not self._frames:
                logger.warning("No frames to save")
                return
            audio = np.concatenate(self._frames)
        save_audio(self.filepath, audio, self.sample_rate)
        logger.info(f"Saved {len(audio)/self.sample_rate:.2f}s to {self.filepath}")

    def clear(self):
        with self._lock:
            self._frames.clear()


class PulseOutput:
    """
    Real-time audio output to PulseAudio using pacat.

    No portaudio/sounddevice dependency.
    Frames are written as raw float32le PCM to pacat's stdin.
    """

    def __init__(self, device: str = None, frame_size: int = 480,
                 sample_rate: int = 48000, channels: int = 1,
                 buffer_frames: int = 8):
        self.device = device
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self.channels = channels
        self.buffer_frames = buffer_frames
        self._proc: Optional[subprocess.Popen] = None
        self._queue: Optional[queue.Queue] = None
        self._write_thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        cmd = [
            'pacat',
            '--playback',
            f'--rate={self.sample_rate}',
            f'--channels={self.channels}',
            '--format=float32le',
            '--latency-msec=50',
        ]
        if self.device:
            cmd += [f'--device={self.device}']

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._queue = queue.Queue(maxsize=self.buffer_frames * 2)
        self._running = True

        def _write_loop():
            while self._running or not self._queue.empty():
                try:
                    frame = self._queue.get(timeout=0.1)
                    data = frame.astype(np.float32).tobytes()
                    self._proc.stdin.write(data)
                    self._proc.stdin.flush()
                except queue.Empty:
                    continue
                except BrokenPipeError:
                    break

        self._write_thread = threading.Thread(target=_write_loop, daemon=True)
        self._write_thread.start()
        logger.info(f"PulseOutput started: device={self.device or 'default'} "
                    f"sr={self.sample_rate}")

    def write(self, frame: np.ndarray):
        if self._queue is not None:
            try:
                self._queue.put_nowait(frame.copy().astype(np.float32))
            except queue.Full:
                pass  # Drop frame to maintain real-time constraint

    def stop(self):
        self._running = False
        if self._write_thread:
            self._write_thread.join(timeout=2.0)
        if self._proc:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()


# Backwards-compatible alias
class DeviceOutput(PulseOutput):
    pass
