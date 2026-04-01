"""Audio capture: from file or PulseAudio (via parec subprocess)."""
import numpy as np
import subprocess
import threading
import logging
import time
from pathlib import Path
from typing import Optional, Callable

logger = logging.getLogger(__name__)


class FileCapture:
    """Simulate real-time capture by reading from a file in chunks."""

    def __init__(self, filepath: str, frame_size: int = 480,
                 sample_rate: int = 48000, loop: bool = False):
        from src.utils.audio import load_audio
        self.audio, self.sr = load_audio(filepath, target_sr=sample_rate)
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self.loop = loop
        self._pos = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self, callback: Callable[[np.ndarray], None]):
        self._running = True
        self._thread = threading.Thread(target=self._run, args=(callback,), daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self, callback):
        frame_duration = self.frame_size / self.sample_rate
        while self._running:
            end = self._pos + self.frame_size
            if end > len(self.audio):
                if self.loop:
                    self._pos = 0
                    continue
                frame = np.zeros(self.frame_size, dtype=np.float32)
                frame[:len(self.audio) - self._pos] = self.audio[self._pos:]
                callback(frame)
                self._running = False
                break
            callback(self.audio[self._pos:end].copy())
            self._pos = end
            time.sleep(frame_duration)


class PulseCapture:
    """
    Capture audio from PulseAudio using parec.

    No portaudio/sounddevice dependency — uses PulseAudio natively.
    Use device='<sink_name>.monitor' to capture system (loopback) audio.
    """

    def __init__(self, device: str = None, frame_size: int = 480,
                 sample_rate: int = 48000, channels: int = 1):
        self.device = device
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self.channels = channels
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self, callback: Callable[[np.ndarray], None]):
        cmd = [
            'parec',
            f'--rate={self.sample_rate}',
            f'--channels={self.channels}',
            '--format=float32le',
            '--latency-msec=20',
        ]
        if self.device:
            cmd += [f'--device={self.device}']

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._running = True

        bytes_per_frame = self.frame_size * self.channels * 4  # float32 = 4 bytes

        def _read_loop():
            while self._running:
                data = self._proc.stdout.read(bytes_per_frame)
                if len(data) < bytes_per_frame:
                    break
                frame = np.frombuffer(data, dtype=np.float32).copy()
                if self.channels > 1:
                    frame = frame.reshape(-1, self.channels).mean(axis=1)
                callback(frame)

        self._thread = threading.Thread(target=_read_loop, daemon=True)
        self._thread.start()
        logger.info(f"PulseCapture started: device={self.device or 'default'} "
                    f"sr={self.sample_rate} frame={self.frame_size}")

    def stop(self):
        self._running = False
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2.0)


# Backwards-compatible alias
class DeviceCapture(PulseCapture):
    pass


def list_pulse_sources() -> list:
    """Return list of PulseAudio sources."""
    try:
        result = subprocess.run(
            ['pactl', 'list', 'sources', 'short'],
            capture_output=True, text=True, timeout=5,
        )
        lines = []
        for line in result.stdout.strip().split('\n'):
            parts = line.split('\t')
            if len(parts) >= 2:
                lines.append({'index': parts[0], 'name': parts[1]})
        return lines
    except Exception as e:
        logger.warning(f"Could not list PulseAudio sources: {e}")
        return []


def list_audio_devices():
    return list_pulse_sources()
