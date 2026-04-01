"""Base interface for all noise reduction models."""
import numpy as np
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Base class for noise reduction models."""

    @abstractmethod
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single audio frame. Input/output: float32 numpy array."""
        pass

    def reset(self):
        """Reset internal state (e.g., for processing a new file)."""
        pass

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @property
    def sample_rate(self) -> int:
        return 48000

    @property
    def frame_size(self) -> int:
        return 480
