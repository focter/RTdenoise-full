"""RNNoise wrapper — lightweight real-time baseline."""
import numpy as np
import logging
import ctypes
import os
import struct
from pathlib import Path
from .base import BaseModel

logger = logging.getLogger(__name__)

# RNNoise works at 48kHz with 480-sample frames (10ms)
RNNOISE_FRAME_SIZE = 480
RNNOISE_SAMPLE_RATE = 48000


class RNNoiseModel(BaseModel):
    """
    RNNoise lightweight noise suppressor.

    Requires librnnoise shared library. On Ubuntu/Debian:
        sudo apt install librnnoise-dev
    Or compile from source: https://github.com/xiph/rnnoise
    """

    def __init__(self):
        self._state = None
        self._lib = None
        self._load_library()

    def _load_library(self):
        """Try to load librnnoise from system paths and common install locations."""
        lib_names = [
            os.path.expanduser('~/.local/lib/librnnoise.so.0'),
            os.path.expanduser('~/.local/lib/librnnoise.so'),
            'librnnoise.so.0',
            'librnnoise.so',
            '/usr/lib/librnnoise.so.0',
            '/usr/local/lib/librnnoise.so.0',
        ]

        for name in lib_names:
            try:
                self._lib = ctypes.CDLL(name)
                self._setup_api()
                self._state = self._lib.rnnoise_create(None)
                logger.info(f"RNNoise loaded from {name}")
                return
            except (OSError, AttributeError):
                continue

        logger.warning(
            "librnnoise not found. RNNoise will use spectral subtraction fallback.\n"
            "Compiled library expected at: ~/.local/lib/librnnoise.so.0"
        )
        self._lib = None

    def _setup_api(self):
        """Configure ctypes function signatures."""
        self._lib.rnnoise_create.restype = ctypes.c_void_p
        self._lib.rnnoise_create.argtypes = [ctypes.c_void_p]

        self._lib.rnnoise_destroy.restype = None
        self._lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]

        self._lib.rnnoise_process_frame.restype = ctypes.c_float
        self._lib.rnnoise_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float)
        ]

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process 480-sample frame at 48kHz."""
        if len(frame) != RNNOISE_FRAME_SIZE:
            frame = np.pad(frame, (0, max(0, RNNOISE_FRAME_SIZE - len(frame))))[:RNNOISE_FRAME_SIZE]

        if self._lib is not None and self._state:
            return self._process_with_rnnoise(frame)
        else:
            return self._spectral_subtraction(frame)

    def _process_with_rnnoise(self, frame: np.ndarray) -> np.ndarray:
        """Use actual RNNoise library."""
        # RNNoise expects int16 range (scale float32 to short range)
        frame_scaled = (frame * 32768.0).astype(np.float32)

        in_buf = frame_scaled.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_buf = np.zeros(RNNOISE_FRAME_SIZE, dtype=np.float32)
        out_ptr = out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        self._lib.rnnoise_process_frame(self._state, out_ptr, in_buf)

        return (out_buf / 32768.0).astype(np.float32)

    def _spectral_subtraction(self, frame: np.ndarray) -> np.ndarray:
        """Simple spectral subtraction fallback."""
        fft = np.fft.rfft(frame)
        mag = np.abs(fft)
        phase = np.angle(fft)

        # Estimate noise floor (simple power spectral subtraction)
        if not hasattr(self, '_noise_estimate'):
            self._noise_estimate = mag.copy()

        alpha = 0.98
        self._noise_estimate = alpha * self._noise_estimate + (1 - alpha) * mag

        # Subtract noise
        beta = 2.0
        mag_enhanced = np.maximum(mag - beta * self._noise_estimate, 0.01 * mag)

        fft_enhanced = mag_enhanced * np.exp(1j * phase)
        return np.fft.irfft(fft_enhanced).astype(np.float32)

    def process_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Process full audio array.
        RNNoise has a 1-frame output delay. We reset state and process
        directly without warmup — using the actual audio as warmup would
        bias the internal noise estimate toward speech, causing over-suppression.
        """
        self.reset()

        # Process the actual audio with warmed-up state
        enhanced_frames = []
        for i in range(0, len(audio), RNNOISE_FRAME_SIZE):
            frame = audio[i:i + RNNOISE_FRAME_SIZE]
            if len(frame) < RNNOISE_FRAME_SIZE:
                frame = np.pad(frame, (0, RNNOISE_FRAME_SIZE - len(frame)))
            enhanced_frames.append(self.process_frame(frame.astype(np.float32)))

        return np.concatenate(enhanced_frames)[:len(audio)]

    def reset(self):
        if hasattr(self, '_noise_estimate'):
            del self._noise_estimate
        if self._lib and self._state:
            self._lib.rnnoise_destroy(self._state)
            self._state = self._lib.rnnoise_create(None)

    def __del__(self):
        if self._lib and self._state:
            try:
                self._lib.rnnoise_destroy(self._state)
            except Exception:
                pass

    @property
    def name(self) -> str:
        if self._lib:
            return "RNNoise"
        return "RNNoise (spectral subtraction fallback)"
