"""Thread-safe frame buffer for real-time audio pipeline."""
import threading
import numpy as np
from collections import deque
from typing import Optional


class FrameBuffer:
    """Thread-safe circular buffer for audio frames."""

    def __init__(self, max_frames: int = 64, frame_size: int = 480):
        self.max_frames = max_frames
        self.frame_size = frame_size
        self._buffer = deque(maxlen=max_frames)
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)

    def put(self, frame: np.ndarray, block: bool = True, timeout: Optional[float] = None) -> bool:
        """Put a frame into the buffer. Returns False if buffer full and not blocking."""
        with self._not_full:
            if len(self._buffer) >= self.max_frames:
                if not block:
                    return False
                if not self._not_full.wait(timeout):
                    return False
            self._buffer.append(frame.copy())
            self._not_empty.notify()
        return True

    def get(self, block: bool = True, timeout: Optional[float] = 1.0) -> Optional[np.ndarray]:
        """Get a frame from the buffer. Returns None on timeout."""
        with self._not_empty:
            if len(self._buffer) == 0:
                if not block:
                    return None
                if not self._not_empty.wait(timeout):
                    return None
            if len(self._buffer) == 0:
                return None
            frame = self._buffer.popleft()
            self._not_full.notify()
        return frame

    def qsize(self) -> int:
        with self._lock:
            return len(self._buffer)

    def empty(self) -> bool:
        with self._lock:
            return len(self._buffer) == 0

    def clear(self):
        with self._lock:
            self._buffer.clear()
