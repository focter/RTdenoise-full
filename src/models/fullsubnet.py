"""FullSubNet wrapper — real pretrained model (ICASSP 2021).

Checkpoint: checkpoints/fullsubnet/fullsubnet_best_model_58epochs.tar
SR: 16 kHz internally; FilePipeline handles resampling from/to 48 kHz.
STFT: n_fft=512, hop=256, win=512 (32 ms frames, 16 ms hop at 16 kHz).

Reference: "FullSubNet: A Full-Band and Sub-Band Fusion Model for
Real-Time Single-Channel Speech Enhancement" (ICASSP 2021).
"""
import sys
import os
import logging
import numpy as np
from pathlib import Path

import torch

from .base import BaseModel

logger = logging.getLogger(__name__)

# STFT config (must match training)
_SR        = 16000
_N_FFT     = 512
_HOP       = 256
_WIN       = 512
_NUM_FREQS = _N_FFT // 2 + 1   # 257

# Checkpoint and source paths
_CKPT = Path(__file__).parent.parent.parent / 'checkpoints' / 'fullsubnet' / 'fullsubnet_best_model_58epochs.tar'
_SRC  = Path(__file__).parent.parent.parent / 'third_party' / 'fullsubnet'


def _add_src():
    src = str(_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)


def _load_fullsubnet_model(device):
    """Instantiate and load FullSubNet weights from checkpoint."""
    _add_src()
    from recipes.dns_interspeech_2020.fullsubnet.model import Model as FSNModel

    model = FSNModel(
        num_freqs=_NUM_FREQS,
        look_ahead=2,
        sequence_model='LSTM',
        fb_num_neighbors=0,
        sb_num_neighbors=15,
        fb_output_activate_function='ReLU',
        sb_output_activate_function=False,
        fb_model_hidden_size=512,
        sb_model_hidden_size=384,
        norm_type='offline_laplace_norm',
        num_groups_in_drop_band=2,
        weight_init=False,
    ).to(device)

    ckpt = torch.load(str(_CKPT), map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    logger.info(f'FullSubNet loaded: epoch={ckpt["epoch"]}, best_score={ckpt["best_score"]:.4f}')
    return model


def _stft(y: torch.Tensor):
    """y: [T] or [B, T] → (mag, real, imag) each [B, 257, T_frames]."""
    if y.dim() == 1:
        y = y.unsqueeze(0)
    window = torch.hann_window(_N_FFT, device=y.device)
    spec = torch.stft(y, _N_FFT, _HOP, _WIN, window=window, return_complex=True)
    return torch.abs(spec), spec.real, spec.imag


def _istft(real: torch.Tensor, imag: torch.Tensor, length: int) -> torch.Tensor:
    """real/imag: [B, 257, T_frames] → [B, T]."""
    window = torch.hann_window(_N_FFT, device=real.device)
    return torch.istft(torch.complex(real, imag), _N_FFT, _HOP, _WIN, window=window, length=length)


def _decompress_cIRM(mask: torch.Tensor, K: float = 10.0, limit: float = 9.9) -> torch.Tensor:
    mask = limit * (mask >= limit) - limit * (mask <= -limit) + mask * (torch.abs(mask) < limit)
    return -K * torch.log((K - mask) / (K + mask))


class FullSubNetModel(BaseModel):
    """
    FullSubNet: Full-Band and Sub-Band Fusion Model (ICASSP 2021).

    Operates at 16 kHz internally. FilePipeline resamples automatically
    so this integrates transparently with the 48 kHz pipeline.
    """

    def __init__(self, checkpoint_path: str = None, device: str = 'auto'):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        ckpt = Path(checkpoint_path) if checkpoint_path else _CKPT
        if not ckpt.exists():
            raise FileNotFoundError(
                f'FullSubNet checkpoint not found: {ckpt}\n'
                'Download from: https://github.com/Audio-WestlakeU/FullSubNet/releases/download/v0.2/'
                'fullsubnet_best_model_58epochs.tar'
            )

        logger.info(f'Loading FullSubNet on {device}...')
        self._model = _load_fullsubnet_model(device)
        self._stream_buf = np.array([], dtype=np.float32)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return 'FullSubNet'

    @property
    def sample_rate(self) -> int:
        return _SR   # 16 000 Hz — FilePipeline resamples input/output

    @property
    def frame_size(self) -> int:
        return _HOP  # 256 samples = 16 ms at 16 kHz

    def reset(self):
        self._stream_buf = np.array([], dtype=np.float32)

    # ── Batch mode (evaluation) ───────────────────────────────────────────────

    def process_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Full-file batch inference at 16 kHz.
        Called by FilePipeline after resampling to self.sample_rate.
        Returns float32 array of the same length.
        """
        audio = audio.astype(np.float32)
        y = torch.from_numpy(audio).to(self.device)

        with torch.no_grad():
            mag, real, imag = _stft(y)               # [1, 257, T_frames]
            noisy_mag = mag.unsqueeze(1)              # [1, 1, 257, T_frames]

            cRM = self._model(noisy_mag)              # [1, 2, 257, T_frames]
            cRM = _decompress_cIRM(cRM)

            mask_real = cRM[:, 0, :, :]              # [1, 257, T_frames]
            mask_imag = cRM[:, 1, :, :]

            # Complex multiplication: (mask_real + j*mask_imag) × (real + j*imag)
            enh_real = mask_real * real - mask_imag * imag
            enh_imag = mask_real * imag + mask_imag * real

            enhanced = _istft(enh_real, enh_imag, length=y.shape[-1])  # [1, T]

        out = enhanced.squeeze(0).cpu().numpy().astype(np.float32)
        return out[:len(audio)]

    # ── Streaming (real-time demo) ────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Frame-by-frame streaming at 16 kHz (256-sample / 16 ms hop).
        Buffers input to full STFT frame, runs inference, returns one hop of output.
        process_audio() should be preferred for evaluation (no boundary artefacts).
        """
        frame = np.asarray(frame, dtype=np.float32)
        if len(frame) != _HOP:
            frame = np.pad(frame, (0, max(0, _HOP - len(frame))))[:_HOP]

        self._stream_buf = np.concatenate([self._stream_buf, frame])

        if len(self._stream_buf) < _N_FFT:
            return np.zeros(_HOP, dtype=np.float32)

        segment = self._stream_buf.copy()
        self._stream_buf = self._stream_buf[_HOP:]

        y = torch.from_numpy(segment).to(self.device)
        with torch.no_grad():
            mag, real, imag = _stft(y)
            noisy_mag = mag.unsqueeze(1)
            cRM = _decompress_cIRM(self._model(noisy_mag))
            mask_real, mask_imag = cRM[:, 0], cRM[:, 1]
            enh_real = mask_real * real - mask_imag * imag
            enh_imag = mask_real * imag + mask_imag * real
            enhanced = _istft(enh_real, enh_imag, length=len(segment))

        out = enhanced.squeeze(0).cpu().numpy().astype(np.float32)
        return out[:_HOP]
