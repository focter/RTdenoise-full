"""Passthrough model — no processing, for latency baseline."""
import numpy as np
from .base import BaseModel


class PassthroughModel(BaseModel):
    """Pass audio through unchanged. Used for latency baseline."""

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return frame.copy()

    @property
    def name(self) -> str:
        return "Passthrough"
