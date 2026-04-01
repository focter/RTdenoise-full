"""Audio utilities for loading, saving, resampling, and mixing audio."""
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
from pathlib import Path
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


def load_audio(path: Union[str, Path], target_sr: Optional[int] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Load audio from WAV file. Returns (audio_float32, sample_rate)."""
    path = Path(path)
    sr, audio = wav.read(str(path))

    # Convert to float32 in range [-1, 1]
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128.0) / 128.0
    else:
        audio = audio.astype(np.float32)

    # Convert to mono
    if mono and audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample if needed
    if target_sr is not None and sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr

    return audio, sr


def save_audio(path: Union[str, Path], audio: np.ndarray, sr: int) -> None:
    """Save float32 audio array to WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Clip and convert to int16
    audio_clipped = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio_clipped * 32767).astype(np.int16)
    wav.write(str(path), sr, audio_int16)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio array from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return audio
    target_length = int(len(audio) * target_sr / orig_sr)
    resampled = signal.resample(audio, target_length)
    return resampled.astype(np.float32)


def normalize_audio(audio: np.ndarray, target_db: float = -23.0) -> np.ndarray:
    """Normalize audio to target RMS level in dBFS."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    target_rms = 10 ** (target_db / 20.0)
    return audio * (target_rms / rms)


def mix_signals(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix clean signal with noise at given SNR (dB)."""
    # Align lengths
    min_len = min(len(clean), len(noise))
    clean = clean[:min_len]
    noise = noise[:min_len]

    clean_rms = np.sqrt(np.mean(clean ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))

    if noise_rms < 1e-8:
        return clean

    target_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
    noise_scaled = noise * (target_noise_rms / noise_rms)

    return (clean + noise_scaled).astype(np.float32)


def compute_snr(clean: np.ndarray, enhanced: np.ndarray) -> float:
    """Compute SNR between reference (clean) and enhanced signal."""
    noise = enhanced - clean[:len(enhanced)]
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power < 1e-12:
        return float('inf')
    return 10 * np.log10(signal_power / noise_power)


def segment_audio(audio: np.ndarray, sr: int, segment_sec: float, hop_sec: Optional[float] = None) -> list:
    """Split audio into overlapping or non-overlapping segments."""
    seg_len = int(segment_sec * sr)
    hop_len = int((hop_sec or segment_sec) * sr)
    segments = []
    for start in range(0, len(audio) - seg_len + 1, hop_len):
        segments.append(audio[start:start + seg_len])
    return segments


def pad_to_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Pad or truncate audio to exact length."""
    if len(audio) >= length:
        return audio[:length]
    return np.pad(audio, (0, length - len(audio)))
