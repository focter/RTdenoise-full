"""Data preparation: download, resample, and organize datasets."""
import os
import logging
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

from src.utils.audio import load_audio, save_audio

logger = logging.getLogger(__name__)


def resample_dataset(src_dir: str, dst_dir: str, target_sr: int = 48000) -> int:
    """
    Resample all WAV files from src_dir to target_sr and save in dst_dir.
    Returns number of files processed.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    wav_files = list(src_dir.glob("**/*.wav"))
    logger.info(f"Resampling {len(wav_files)} files from {src_dir} -> {dst_dir} at {target_sr}Hz")

    for wav_file in tqdm(wav_files, desc="Resampling"):
        rel_path = wav_file.relative_to(src_dir)
        out_path = dst_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists():
            continue

        audio, sr = load_audio(str(wav_file))
        if sr != target_sr:
            from src.utils.audio import resample_audio
            audio = resample_audio(audio, sr, target_sr)
        save_audio(str(out_path), audio, target_sr)

    return len(wav_files)


def split_dataset(audio_dir: str, output_dir: str, segment_sec: float = 4.0, sample_rate: int = 48000):
    """Split long audio files into fixed-length segments."""
    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for wav_file in tqdm(sorted(audio_dir.glob("*.wav")), desc="Splitting"):
        audio, sr = load_audio(str(wav_file), target_sr=sample_rate)
        seg_len = int(segment_sec * sample_rate)

        for i, start in enumerate(range(0, len(audio) - seg_len + 1, seg_len)):
            segment = audio[start:start + seg_len]
            out_name = f"{wav_file.stem}_{i:04d}.wav"
            save_audio(str(output_dir / out_name), segment, sample_rate)
            total += 1

    logger.info(f"Created {total} segments in {output_dir}")
    return total


def compute_dataset_stats(audio_dir: str, sample_rate: int = 48000) -> dict:
    """Compute statistics for an audio dataset."""
    audio_dir = Path(audio_dir)
    files = sorted(audio_dir.glob("**/*.wav"))

    if not files:
        return {}

    durations = []
    levels = []

    for f in tqdm(files, desc="Computing stats"):
        audio, sr = load_audio(str(f), target_sr=sample_rate)
        durations.append(len(audio) / sample_rate)
        levels.append(float(np.sqrt(np.mean(audio ** 2))))

    return {
        'n_files': len(files),
        'total_hours': sum(durations) / 3600,
        'mean_duration_sec': float(np.mean(durations)),
        'std_duration_sec': float(np.std(durations)),
        'mean_rms': float(np.mean(levels)),
    }


def create_synthetic_noisy(
    clean_dir: str,
    noise_dir: str,
    output_dir: str,
    snr_db: float = 5.0,
    sample_rate: int = 48000
) -> int:
    """Create noisy mixtures from clean speech and noise files."""
    import random
    from src.utils.audio import mix_signals

    clean_dir = Path(clean_dir)
    noise_dir = Path(noise_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    noise_files = list(noise_dir.glob("*.wav"))
    if not noise_files:
        logger.error(f"No noise files in {noise_dir}")
        return 0

    total = 0
    for clean_file in tqdm(sorted(clean_dir.glob("*.wav")), desc="Mixing"):
        clean, _ = load_audio(str(clean_file), target_sr=sample_rate)
        noise_file = random.choice(noise_files)
        noise, _ = load_audio(str(noise_file), target_sr=sample_rate)

        # Repeat noise if shorter than clean
        if len(noise) < len(clean):
            repeats = (len(clean) // len(noise)) + 1
            noise = np.tile(noise, repeats)
        noise = noise[:len(clean)]

        noisy = mix_signals(clean, noise, snr_db)
        out_path = output_dir / clean_file.name
        save_audio(str(out_path), noisy, sample_rate)
        total += 1

    logger.info(f"Created {total} noisy files in {output_dir}")
    return total


def download_voicebank_instructions():
    """Print instructions for downloading VoiceBank+DEMAND."""
    print("""
VoiceBank+DEMAND Dataset Download Instructions:
================================================
1. Visit: https://datashare.ed.ac.uk/handle/10283/2791
2. Download:
   - clean_trainset_28spk_wav.zip  (clean training set)
   - noisy_trainset_28spk_wav.zip  (noisy training set)
   - clean_testset_wav.zip          (clean test set)
   - noisy_testset_wav.zip          (noisy test set)
3. Extract to: data/voicebank/
4. Run: python scripts/prepare_data.py --dataset voicebank

Or use the direct download script (requires account registration):
   wget https://datashare.ed.ac.uk/download/DS_10283_2791.zip
""")


def download_dns_instructions():
    """Print instructions for downloading DNS Challenge data."""
    print("""
DNS Challenge Dataset Download Instructions:
============================================
1. Visit: https://github.com/microsoft/DNS-Challenge
2. Follow instructions to download DNS4 (ICASSP 2022) or DNS5 (INTERSPEECH 2022)
3. Run the provided download scripts:
   git clone https://github.com/microsoft/DNS-Challenge.git
   cd DNS-Challenge
   bash download-dns-challenge-4.sh  # or bash download-dns-challenge-5.sh
4. Copy/symlink to: data/dns/clean/ and data/dns/noise/
""")
