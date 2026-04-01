"""Real-time noise reduction pipeline orchestrator."""
import threading
import time
import logging
import numpy as np
from typing import Optional, Callable
from pathlib import Path

from .buffer import FrameBuffer

logger = logging.getLogger(__name__)


class RealtimePipeline:
    """
    End-to-end real-time audio noise reduction pipeline.

    Chain: Capture -> FrameBuffer -> Model Inference -> OutputBuffer -> Output
    """

    def __init__(self, model, config: dict):
        self.model = model
        self.config = config
        self.sample_rate = config.get('sample_rate', 48000)
        self.frame_size = config.get('frame_size', 480)

        self._input_buffer = FrameBuffer(max_frames=32, frame_size=self.frame_size)
        self._output_buffer = FrameBuffer(max_frames=32, frame_size=self.frame_size)

        self._capture = None
        self._output = None
        self._running = False
        self._inference_thread: Optional[threading.Thread] = None
        self._output_thread: Optional[threading.Thread] = None

        # Stats
        self._frames_processed = 0
        self._total_latency_ms = 0.0
        self._start_time = 0.0

        # Optional callback for monitoring
        self.on_frame_processed: Optional[Callable] = None

    def set_capture(self, capture):
        self._capture = capture

    def set_output(self, output):
        self._output = output

    def start(self):
        """Start the pipeline."""
        self._running = True
        self._start_time = time.time()

        # Start output handler
        if self._output and hasattr(self._output, 'start'):
            self._output.start()

        # Start inference thread
        self._inference_thread = threading.Thread(target=self._inference_loop, daemon=True, name="inference")
        self._inference_thread.start()

        # Start output dispatch thread
        self._output_thread = threading.Thread(target=self._output_loop, daemon=True, name="output")
        self._output_thread.start()

        # Start capture (blocking for file, non-blocking for device)
        if self._capture:
            self._capture.start(self._on_input_frame)

        logger.info("Pipeline started")

    def stop(self):
        """Stop the pipeline and flush buffers."""
        self._running = False
        if self._capture:
            self._capture.stop()
        # Wait for inference to drain input buffer first, then output loop drains output buffer
        if self._inference_thread:
            self._inference_thread.join(timeout=5.0)
        if self._output_thread:
            self._output_thread.join(timeout=5.0)
        if self._output and hasattr(self._output, 'stop'):
            self._output.stop()
        logger.info(f"Pipeline stopped. Processed {self._frames_processed} frames.")

    def wait_for_completion(self, timeout: Optional[float] = None):
        """Wait until capture finishes (for file-based processing)."""
        if self._capture and hasattr(self._capture, '_thread') and self._capture._thread:
            self._capture._thread.join(timeout=timeout)
        # Wait for buffers to drain
        deadline = time.time() + (timeout or 30.0)
        while time.time() < deadline:
            if self._input_buffer.empty() and self._output_buffer.empty():
                break
            time.sleep(0.01)

    def get_stats(self) -> dict:
        elapsed = time.time() - self._start_time
        return {
            'frames_processed': self._frames_processed,
            'elapsed_seconds': elapsed,
            'real_time_factor': (self._frames_processed * self.frame_size / self.sample_rate) / max(elapsed, 1e-6),
            'avg_latency_ms': self._total_latency_ms / max(self._frames_processed, 1),
            'input_buffer_size': self._input_buffer.qsize(),
            'output_buffer_size': self._output_buffer.qsize(),
        }

    def _on_input_frame(self, frame: np.ndarray):
        """Callback from capture — put frame into input buffer."""
        self._input_buffer.put(frame, block=False)

    def _inference_loop(self):
        """Pull from input buffer, run model, push to output buffer."""
        while self._running or not self._input_buffer.empty():
            frame = self._input_buffer.get(block=True, timeout=0.1)
            if frame is None:
                continue

            t0 = time.perf_counter()
            try:
                enhanced = self.model.process_frame(frame)
            except Exception as e:
                logger.error(f"Inference error: {e}")
                enhanced = frame  # Pass through on error

            latency_ms = (time.perf_counter() - t0) * 1000
            self._total_latency_ms += latency_ms
            self._frames_processed += 1

            self._output_buffer.put(enhanced, block=False)

            if self.on_frame_processed:
                self.on_frame_processed(self._frames_processed, latency_ms)

    def _output_loop(self):
        """Pull from output buffer and send to output handler."""
        while self._running or not self._output_buffer.empty():
            frame = self._output_buffer.get(block=True, timeout=0.1)
            if frame is None:
                continue
            if self._output:
                self._output.write(frame)


class FilePipeline:
    """
    Batch/file-based pipeline: process a complete audio file.
    No threading — processes synchronously for evaluation.
    """

    def __init__(self, model, sample_rate: int = 48000, frame_size: int = 480):
        self.model = model
        self.sample_rate = sample_rate
        self.frame_size = frame_size

    def process_file(self, input_path: str, output_path: str) -> dict:
        """Process an audio file and save enhanced output. Returns stats."""
        from src.utils.audio import load_audio, save_audio, resample_audio
        import time

        model_sr = getattr(self.model, 'sample_rate', self.sample_rate)
        model_frame = getattr(self.model, 'frame_size', self.frame_size)

        # Load at model's native SR for lossless processing
        audio, _ = load_audio(input_path, target_sr=model_sr)
        audio_out_sr, _ = load_audio(input_path, target_sr=self.sample_rate)  # for duration

        if hasattr(self.model, 'reset'):
            self.model.reset()

        t_start = time.perf_counter()

        # Prefer batch processing (more accurate, avoids STFT boundary artifacts)
        if hasattr(self.model, 'process_audio'):
            enhanced_model = self.model.process_audio(audio)
        else:
            enhanced_frames = []
            for i in range(0, len(audio), model_frame):
                frame = audio[i:i + model_frame]
                if len(frame) < model_frame:
                    frame = np.pad(frame, (0, model_frame - len(frame)))
                enhanced_frames.append(self.model.process_frame(frame))
            enhanced_model = np.concatenate(enhanced_frames)[:len(audio)]

        elapsed = time.perf_counter() - t_start

        # Resample output to pipeline SR if they differ
        if model_sr != self.sample_rate:
            enhanced = resample_audio(enhanced_model, model_sr, self.sample_rate)
        else:
            enhanced = enhanced_model
        enhanced = enhanced[:len(audio_out_sr)]

        save_audio(output_path, enhanced, self.sample_rate)

        audio_duration = len(audio) / self.sample_rate
        return {
            'duration': audio_duration,
            'processing_time': elapsed,
            'real_time_factor': audio_duration / elapsed,
            'input': input_path,
            'output': output_path,
        }

    def process_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Process numpy audio array in-memory.
        - If model has process_audio(), uses it (batch mode — more accurate, avoids STFT artifacts).
        - Otherwise falls back to frame-by-frame process_frame().
        Handles sample-rate mismatch automatically.
        """
        from src.utils.audio import resample_audio

        model_sr = getattr(self.model, 'sample_rate', self.sample_rate)

        # Resample to model's native SR if needed
        if model_sr != self.sample_rate:
            audio_model = resample_audio(audio, self.sample_rate, model_sr)
        else:
            audio_model = audio

        if hasattr(self.model, 'reset'):
            self.model.reset()

        # Prefer batch processing (more accurate for evaluation)
        if hasattr(self.model, 'process_audio'):
            enhanced_model = self.model.process_audio(audio_model)
        else:
            model_frame = getattr(self.model, 'frame_size', self.frame_size)
            enhanced_frames = []
            for i in range(0, len(audio_model), model_frame):
                frame = audio_model[i:i + model_frame]
                if len(frame) < model_frame:
                    frame = np.pad(frame, (0, model_frame - len(frame)))
                enhanced_frames.append(self.model.process_frame(frame))
            enhanced_model = np.concatenate(enhanced_frames)[:len(audio_model)]

        # Resample back to evaluation SR
        if model_sr != self.sample_rate:
            enhanced = resample_audio(enhanced_model, model_sr, self.sample_rate)
            return enhanced[:len(audio)]
        return enhanced_model[:len(audio)]
