"""Speech quality metrics: PESQ, STOI, SI-SDR."""
import numpy as np
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def align_signals(reference: np.ndarray, enhanced: np.ndarray, max_lag_samples: int = 4800) -> np.ndarray:
    """
    Time-align enhanced to reference using FFT-based cross-correlation.
    Uses only the first 2*max_lag+segment window for speed (O(N log N) not O(N^2)).
    Returns aligned enhanced signal (same length as reference).
    """
    # Use first 2s or full signal, whichever is shorter (for speed)
    analysis_len = min(len(reference), len(enhanced), 96000)  # up to 2s at 48kHz

    ref = reference[:analysis_len].astype(np.float64)
    enh = enhanced[:analysis_len].astype(np.float64)

    # FFT-based cross-correlation (O(N log N))
    n_fft = int(2 ** np.ceil(np.log2(len(ref) + len(enh) - 1)))
    R = np.fft.rfft(ref, n=n_fft)
    E = np.fft.rfft(enh, n=n_fft)
    corr = np.fft.irfft(R * np.conj(E), n=n_fft)

    # Circular shift: lags in [-N/2, N/2]
    corr = np.fft.fftshift(corr[:n_fft])
    lag_range = np.arange(-n_fft//2, n_fft//2)

    # Restrict to allowed lag range
    valid = np.abs(lag_range) <= max_lag_samples
    best_idx = np.argmax(np.abs(corr[valid]))
    lag = int(lag_range[valid][best_idx])

    # lag < 0 → enhanced is delayed; shift left to align
    # lag > 0 → enhanced is ahead; shift right (prepend zeros) to align
    if lag < 0:
        aligned = np.concatenate([enhanced[-lag:], np.zeros(-lag)])
    elif lag > 0:
        aligned = np.concatenate([np.zeros(lag), enhanced[:len(enhanced) - lag]])
    else:
        aligned = enhanced.copy()

    return aligned[:len(reference)]


def compute_si_sdr(reference: np.ndarray, enhanced: np.ndarray, align: bool = True) -> float:
    """
    Scale-Invariant Signal-to-Distortion Ratio (SI-SDR).
    Higher is better. Typical range: -inf to ~30 dB.
    align=True: compensate for processing delay before scoring (important for streaming models).
    """
    reference = reference.flatten().astype(np.float64)
    enhanced = enhanced.flatten().astype(np.float64)

    # Align lengths
    min_len = min(len(reference), len(enhanced))
    reference = reference[:min_len]
    enhanced = enhanced[:min_len]

    # Time alignment (handles per-frame processing delay)
    if align:
        enhanced = align_signals(reference, enhanced)[:min_len]

    # Remove DC
    reference = reference - reference.mean()
    enhanced = enhanced - enhanced.mean()

    # SI-SDR
    alpha = np.dot(enhanced, reference) / (np.dot(reference, reference) + 1e-8)
    target = alpha * reference
    noise = enhanced - target

    si_sdr = 10 * np.log10((np.dot(target, target) + 1e-8) / (np.dot(noise, noise) + 1e-8))
    return float(si_sdr)


def compute_sdr(reference: np.ndarray, enhanced: np.ndarray, align: bool = True) -> float:
    """Signal-to-Distortion Ratio (SDR)."""
    reference = reference.flatten().astype(np.float64)
    enhanced = enhanced.flatten().astype(np.float64)
    min_len = min(len(reference), len(enhanced))
    reference = reference[:min_len]
    enhanced = enhanced[:min_len]

    if align:
        enhanced = align_signals(reference, enhanced)[:min_len]

    noise = enhanced - reference
    signal_power = np.dot(reference, reference)
    noise_power = np.dot(noise, noise)
    if noise_power < 1e-12:
        return float('inf')
    return float(10 * np.log10(signal_power / noise_power))


def compute_pesq(reference: np.ndarray, enhanced: np.ndarray, sample_rate: int = 16000) -> Optional[float]:
    """
    Perceptual Evaluation of Speech Quality (PESQ).
    Range: -0.5 to 4.5 (WB-MOS). Higher is better.
    Requires: pip install pesq
    """
    try:
        from pesq import pesq, PesqError

        # PESQ works at 8kHz or 16kHz
        if sample_rate == 48000:
            from scipy.signal import resample
            ref_16k = resample(reference, int(len(reference) * 16000 / 48000))
            enh_16k = resample(enhanced, int(len(enhanced) * 16000 / 48000))
            sr_use = 16000
        elif sample_rate == 16000:
            ref_16k = reference
            enh_16k = enhanced
            sr_use = 16000
        else:
            from scipy.signal import resample
            ref_16k = resample(reference, int(len(reference) * 16000 / sample_rate))
            enh_16k = resample(enhanced, int(len(enhanced) * 16000 / sample_rate))
            sr_use = 16000

        min_len = min(len(ref_16k), len(enh_16k))
        ref_16k = ref_16k[:min_len].astype(np.float32)
        enh_16k = enh_16k[:min_len].astype(np.float32)

        score = pesq(sr_use, ref_16k, enh_16k, 'wb')
        return float(score)
    except ImportError:
        logger.warning("pesq not installed. Run: pip install pesq")
        return None
    except Exception as e:
        logger.warning(f"PESQ computation failed: {e}")
        return None


def compute_stoi(reference: np.ndarray, enhanced: np.ndarray, sample_rate: int = 16000) -> Optional[float]:
    """
    Short-Time Objective Intelligibility (STOI).
    Range: 0 to 1. Higher is better.
    Requires: pip install pystoi
    """
    try:
        from pystoi import stoi

        # STOI expects 10kHz minimum; works at 8kHz or 16kHz
        if sample_rate != 16000:
            from scipy.signal import resample
            reference = resample(reference, int(len(reference) * 16000 / sample_rate))
            enhanced = resample(enhanced, int(len(enhanced) * 16000 / sample_rate))
            sample_rate = 16000

        min_len = min(len(reference), len(enhanced))
        ref = reference[:min_len].astype(np.float64)
        enh = enhanced[:min_len].astype(np.float64)

        score = stoi(ref, enh, sample_rate, extended=False)
        return float(score)
    except ImportError:
        logger.warning("pystoi not installed. Run: pip install pystoi")
        return None
    except Exception as e:
        logger.warning(f"STOI computation failed: {e}")
        return None


def compute_all_metrics(
    reference: np.ndarray,
    enhanced: np.ndarray,
    sample_rate: int = 16000,
    noisy: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute all available metrics for a pair of reference/enhanced signals."""
    metrics = {
        'si_sdr': compute_si_sdr(reference, enhanced),
        'sdr': compute_sdr(reference, enhanced),
        'pesq': compute_pesq(reference, enhanced, sample_rate),
        'stoi': compute_stoi(reference, enhanced, sample_rate),
    }

    # Also compute improvement metrics if noisy input is provided
    if noisy is not None:
        metrics['si_sdr_i'] = metrics['si_sdr'] - compute_si_sdr(reference, noisy)
        pesq_noisy = compute_pesq(reference, noisy, sample_rate)
        stoi_noisy = compute_stoi(reference, noisy, sample_rate)
        if metrics['pesq'] is not None and pesq_noisy is not None:
            metrics['pesq_i'] = metrics['pesq'] - pesq_noisy
        if metrics['stoi'] is not None and stoi_noisy is not None:
            metrics['stoi_i'] = metrics['stoi'] - stoi_noisy

    return metrics


def format_metrics(metrics: Dict[str, Optional[float]]) -> str:
    """Format metrics dict as a readable string."""
    lines = []
    for k, v in metrics.items():
        if not isinstance(v, (int, float)):
            continue  # skip non-numeric entries (model name, n_files, etc.)
        if v is None:
            lines.append(f"  {k:12s}: N/A")
        elif 'sdr' in k.lower():
            lines.append(f"  {k:12s}: {v:+.2f} dB")
        elif k in ('avg_rtf', 'rtf'):
            lines.append(f"  {k:12s}: {v:.2f}x")
        else:
            lines.append(f"  {k:12s}: {v:.4f}")
    return "\n".join(lines)
