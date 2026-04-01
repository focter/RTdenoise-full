"""DeepFilterNet2 wrapper for streaming inference."""
import numpy as np
import torch
import logging
from .base import BaseModel

logger = logging.getLogger(__name__)


class DeepFilterModel(BaseModel):
    """
    DeepFilterNet2 streaming inference wrapper.
    Uses the deepfilternet package's init_df / enhance API.
    Supports frame-by-frame processing with maintained state.
    """

    def __init__(self, model_path: str = None, device: str = 'auto', post_filter: bool = True):
        try:
            from df import init_df
            from df.enhance import enhance
        except ImportError:
            raise ImportError(
                "deepfilternet not installed.\n"
                "Run: pip install deepfilternet"
            )

        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        logger.info(f"Loading DeepFilterNet2 on {device}...")

        if model_path:
            # Load custom/fine-tuned model
            self.model, self.df_state, _ = init_df(model_path)
        else:
            # Load pretrained
            self.model, self.df_state, _ = init_df()

        self.model = self.model.to(device)
        self.model.eval()
        self._enhance_fn = enhance
        self._post_filter = post_filter

        self._sr = self.df_state.sr()
        self._frame_size = self.df_state.hop_size()

        logger.info(f"DeepFilterNet2 loaded. SR={self._sr}, frame={self._frame_size}")

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process one frame using DeepFilterNet2 streaming inference."""
        # Ensure correct length
        if len(frame) != self._frame_size:
            if len(frame) < self._frame_size:
                frame = np.pad(frame, (0, self._frame_size - len(frame)))
            else:
                frame = frame[:self._frame_size]

        # df.enhance expects [C, T] (2D CPU tensor); df.analysis calls .numpy() internally
        x = torch.from_numpy(frame).float().unsqueeze(0)  # [1, T]

        with torch.no_grad():
            enhanced = self._enhance_fn(
                self.model,
                self.df_state,
                x,
                pad=True,
                atten_lim_db=100.0 if self._post_filter else 0.0,
            )

        # enhanced: tensor [C, T]
        out = enhanced.squeeze(0).numpy().astype(np.float32)

        # Handle length mismatch after pad=True processing
        if len(out) < self._frame_size:
            out = np.pad(out, (0, self._frame_size - len(out)))

        return out[:self._frame_size]

    def process_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Process a full audio array at once (batch mode).
        More accurate than frame-by-frame — avoids STFT boundary artifacts.
        Use this for evaluation; use process_frame() for real-time streaming.
        """
        x = torch.from_numpy(audio).float().unsqueeze(0)  # [1, T] CPU tensor
        with torch.no_grad():
            enhanced = self._enhance_fn(
                self.model,
                self.df_state,
                x,
                pad=True,
                atten_lim_db=100.0 if self._post_filter else 0.0,
            )
        return enhanced.squeeze(0).numpy().astype(np.float32)

    def reset(self):
        """Reset DF state for new audio segment (reinitialize state without reloading weights)."""
        try:
            from df import DfState
            self.df_state = DfState(self.df_state.config())
        except Exception:
            pass

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def frame_size(self) -> int:
        return self._frame_size

    @property
    def name(self) -> str:
        return "DeepFilterNet3"


class DeepFilterModelBatch(DeepFilterModel):
    """DeepFilterNet2 with batch processing for evaluation (processes full files)."""

    def process_audio_batch(self, audio: np.ndarray) -> np.ndarray:
        """Process full audio array at once (more efficient for evaluation)."""
        # df.enhance expects [C, T] 2D CPU tensor
        x = torch.from_numpy(audio).float().unsqueeze(0)  # [1, T]

        with torch.no_grad():
            enhanced = self._enhance_fn(
                self.model,
                self.df_state,
                x,
                pad=True,
            )

        return enhanced.squeeze(0).numpy().astype(np.float32)
