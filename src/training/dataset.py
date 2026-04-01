"""PyTorch Dataset classes for speech enhancement training."""
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Optional, Tuple
import logging

from src.utils.audio import load_audio, mix_signals, segment_audio, pad_to_length

logger = logging.getLogger(__name__)


class VoiceBankDataset(Dataset):
    """
    VoiceBank+DEMAND dataset.

    Download from: https://datashare.ed.ac.uk/handle/10283/2791
    Expected structure:
        data/voicebank/
            clean_trainset_28spk_wav/
            noisy_trainset_28spk_wav/
            clean_testset_wav/
            noisy_testset_wav/
    """

    def __init__(
        self,
        clean_dir: str,
        noisy_dir: str,
        sample_rate: int = 48000,
        segment_length: float = 4.0,
        is_train: bool = True,
        max_files: Optional[int] = None,
    ):
        self.clean_dir = Path(clean_dir)
        self.noisy_dir = Path(noisy_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.is_train = is_train

        self.pairs = self._find_pairs(max_files)
        logger.info(f"VoiceBank dataset: {len(self.pairs)} files in {clean_dir}")

    def _find_pairs(self, max_files: Optional[int]) -> List[Tuple[str, str]]:
        pairs = []
        for clean_file in sorted(self.clean_dir.glob("*.wav")):
            noisy_file = self.noisy_dir / clean_file.name
            if noisy_file.exists():
                pairs.append((str(clean_file), str(noisy_file)))
        if max_files:
            pairs = pairs[:max_files]
        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        clean_path, noisy_path = self.pairs[idx]

        clean, _ = load_audio(clean_path, target_sr=self.sample_rate)
        noisy, _ = load_audio(noisy_path, target_sr=self.sample_rate)

        # Align lengths
        min_len = min(len(clean), len(noisy))
        clean = clean[:min_len]
        noisy = noisy[:min_len]

        if self.is_train:
            # Random crop
            if len(clean) >= self.segment_samples:
                start = random.randint(0, len(clean) - self.segment_samples)
                clean = clean[start:start + self.segment_samples]
                noisy = noisy[start:start + self.segment_samples]
            else:
                clean = pad_to_length(clean, self.segment_samples)
                noisy = pad_to_length(noisy, self.segment_samples)
        else:
            # Pad to multiple of frame size for evaluation
            frame_size = 480
            pad_to = ((len(clean) + frame_size - 1) // frame_size) * frame_size
            clean = pad_to_length(clean, pad_to)
            noisy = pad_to_length(noisy, pad_to)

        return (
            torch.from_numpy(clean).unsqueeze(0),   # [1, T]
            torch.from_numpy(noisy).unsqueeze(0),   # [1, T]
        )


class DNSDataset(Dataset):
    """
    DNS Challenge dataset with on-the-fly mixing.

    Download from: https://github.com/microsoft/DNS-Challenge
    Expected structure:
        data/dns/
            clean/
            noise/
    """

    def __init__(
        self,
        dns_dir: str,
        sample_rate: int = 48000,
        segment_length: float = 4.0,
        snr_range: Tuple[float, float] = (-5, 20),
        max_files: Optional[int] = None,
    ):
        self.dns_dir = Path(dns_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.snr_range = snr_range

        self.clean_files = sorted((self.dns_dir / 'clean').glob("*.wav"))
        self.noise_files = sorted((self.dns_dir / 'noise').glob("*.wav"))

        if max_files:
            self.clean_files = self.clean_files[:max_files]

        logger.info(f"DNS dataset: {len(self.clean_files)} clean, {len(self.noise_files)} noise files")

    def __len__(self) -> int:
        return len(self.clean_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        clean, _ = load_audio(str(self.clean_files[idx]), target_sr=self.sample_rate)
        noise_file = random.choice(self.noise_files)
        noise, _ = load_audio(str(noise_file), target_sr=self.sample_rate)

        # Random crop clean
        if len(clean) >= self.segment_samples:
            start = random.randint(0, len(clean) - self.segment_samples)
            clean = clean[start:start + self.segment_samples]
        else:
            clean = pad_to_length(clean, self.segment_samples)

        # Random crop noise
        if len(noise) >= self.segment_samples:
            start = random.randint(0, len(noise) - self.segment_samples)
            noise = noise[start:start + self.segment_samples]
        else:
            noise = pad_to_length(noise, self.segment_samples)

        # Mix at random SNR
        snr = random.uniform(*self.snr_range)
        noisy = mix_signals(clean, noise, snr)

        return (
            torch.from_numpy(clean).unsqueeze(0),
            torch.from_numpy(noisy).unsqueeze(0),
        )


class CombinedDataset(Dataset):
    """Combine VoiceBank and DNS datasets."""

    def __init__(self, datasets: List[Dataset], weights: Optional[List[float]] = None):
        self.datasets = datasets
        self.weights = weights or [1.0] * len(datasets)

        # Build index map
        self._index_map = []
        for i, ds in enumerate(datasets):
            self._index_map.extend([(i, j) for j in range(len(ds))])

        random.shuffle(self._index_map)

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ds_idx, item_idx = self._index_map[idx]
        return self.datasets[ds_idx][item_idx]
