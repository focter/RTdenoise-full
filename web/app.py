"""
Real-time audio noise reduction web server.

FastAPI + WebSocket: browser captures mic → server enhances → browser plays back.

Start:
    cd /path/to/project
    uvicorn web.app:app --host 0.0.0.0 --port 8000

Access (via Cursor SSH port forward → laptop browser):
    http://localhost:8000
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import logging
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
FRAME_SIZE = 480
SAMPLE_RATE = 48000

app = FastAPI(title='Real-time Audio Noise Reduction')
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')

# Shared model weights — loaded once, reused across sessions
_base_models: dict = {}
_executor = ThreadPoolExecutor(max_workers=2)


def _load_base(name: str):
    if name not in _base_models:
        if name == 'deepfilter':
            from src.models.deepfilter import DeepFilterModel
            logger.info('Loading DeepFilterNet3...')
            _base_models[name] = DeepFilterModel()
            logger.info('DeepFilterNet3 ready.')
        elif name == 'rnnoise':
            from src.models.rnnoise import RNNoiseModel
            _base_models[name] = RNNoiseModel()
        elif name == 'fullsubnet':
            from src.models.fullsubnet import FullSubNetModel
            logger.info('Loading FullSubNet...')
            _base_models[name] = FullSubNetModel()
            logger.info('FullSubNet ready.')
        elif name == 'passthrough':
            from src.models.passthrough import PassthroughModel
            _base_models[name] = PassthroughModel()
    return _base_models[name]


class AudioSession:
    """
    Per-WebSocket session.
    DeepFilterNet3: shares PyTorch weights but each session has its own DfState
    (maintains independent LSTM hidden state → correct streaming behaviour).
    RNNoise / Passthrough: shared model with lock.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        base = _load_base(model_name)

        if model_name == 'deepfilter':
            try:
                from df import DfState
                self._base = base
                self._df_state = DfState(base.df_state.config())
                logger.info('Created per-session DfState.')
            except Exception as e:
                logger.warning(f'Could not create per-session DfState ({e}); sharing state.')
                self._base = base
                self._df_state = base.df_state
        elif model_name == 'fullsubnet':
            self._model = base
            # FullSubNet runs at 16 kHz; keep separate in/out 16 kHz buffers
            self._fsn_in_buf  = np.array([], dtype=np.float32)
            self._fsn_out_buf = np.array([], dtype=np.float32)
        else:
            self._model = base

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if len(frame) < FRAME_SIZE:
            frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))
        frame = frame[:FRAME_SIZE]

        if self.model_name == 'deepfilter':
            import torch
            b = self._base
            x = torch.from_numpy(frame).float().unsqueeze(0)
            with torch.no_grad():
                enhanced = b._enhance_fn(
                    b.model, self._df_state, x,
                    pad=True, atten_lim_db=100.0,
                )
            out = enhanced.squeeze(0).numpy().astype(np.float32)
            if len(out) < FRAME_SIZE:
                out = np.pad(out, (0, FRAME_SIZE - len(out)))
            return out[:FRAME_SIZE]
        elif self.model_name == 'fullsubnet':
            # Resample 480@48kHz → 160@16kHz (factor 3)
            frame16 = frame[::3].astype(np.float32)            # 160 samples
            self._fsn_in_buf = np.concatenate([self._fsn_in_buf, frame16])

            # Run FullSubNet at 16 kHz hop (256 samples)
            fsn_hop = self._model.frame_size   # 256
            while len(self._fsn_in_buf) >= fsn_hop:
                chunk16 = self._fsn_in_buf[:fsn_hop]
                self._fsn_in_buf = self._fsn_in_buf[fsn_hop:]
                out16 = self._model.process_frame(chunk16)     # 256@16kHz
                # Upsample 256@16kHz → 768@48kHz (nearest-neighbour ×3)
                out48 = np.repeat(out16, 3).astype(np.float32)
                self._fsn_out_buf = np.concatenate([self._fsn_out_buf, out48])

            # Drain FRAME_SIZE samples from output buffer
            if len(self._fsn_out_buf) >= FRAME_SIZE:
                result = self._fsn_out_buf[:FRAME_SIZE]
                self._fsn_out_buf = self._fsn_out_buf[FRAME_SIZE:]
                return result
            return np.zeros(FRAME_SIZE, dtype=np.float32)
        else:
            return self._model.process_frame(frame)


@app.on_event('startup')
async def startup():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(_executor, _load_base, 'deepfilter')


@app.get('/')
async def index():
    return FileResponse(os.path.join(STATIC_DIR, 'index.html'))


@app.get('/health')
async def health():
    return JSONResponse({'status': 'ok', 'models_loaded': list(_base_models.keys())})


@app.post('/denoise')
async def denoise_file(
    file: UploadFile = File(...),
    model: str = Form(default='deepfilter'),
):
    """Upload a WAV/MP3/FLAC file, return the denoised WAV."""
    import io, tempfile, soundfile as sf
    from src.utils.audio import load_audio, save_audio

    if model not in ('deepfilter', 'rnnoise', 'fullsubnet', 'passthrough'):
        model = 'deepfilter'

    # Read uploaded bytes
    data = await file.read()

    # Decode with soundfile via BytesIO
    loop = asyncio.get_event_loop()

    def _process():
        buf = io.BytesIO(data)
        audio, sr = sf.read(buf, dtype='float32', always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)  # stereo → mono

        # Resample to 48kHz if needed
        if sr != SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

        session = AudioSession(model)
        # Use process_audio if available (batch mode, higher quality)
        if model == 'fullsubnet':
            import librosa
            # FullSubNet operates at 16kHz; resample down, process, resample up
            audio16 = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=16000)
            enhanced16 = session._model.process_audio(audio16)
            enhanced = librosa.resample(enhanced16, orig_sr=16000, target_sr=SAMPLE_RATE)
            enhanced = enhanced[:len(audio)].astype('float32')
        elif model == 'deepfilter':
            import torch
            b = session._base
            x = torch.from_numpy(audio).float().unsqueeze(0)
            with torch.no_grad():
                enhanced = b._enhance_fn(b.model, session._df_state, x, pad=True, atten_lim_db=100.0)
            enhanced = enhanced.squeeze(0).numpy().astype('float32')
        else:
            # Frame-by-frame for rnnoise/passthrough
            chunks = []
            for i in range(0, len(audio), FRAME_SIZE):
                frame = audio[i:i+FRAME_SIZE]
                if len(frame) < FRAME_SIZE:
                    frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))
                chunks.append(session.process_frame(frame))
            enhanced = np.concatenate(chunks)[:len(audio)]

        # Encode to WAV bytes
        out_buf = io.BytesIO()
        sf.write(out_buf, enhanced, SAMPLE_RATE, format='WAV', subtype='PCM_16')
        out_buf.seek(0)
        return out_buf.read()

    wav_bytes = await loop.run_in_executor(_executor, _process)

    original_name = file.filename or 'audio'
    stem = original_name.rsplit('.', 1)[0]
    out_name = f'{stem}_denoised_{model}.wav'

    return StreamingResponse(
        io.BytesIO(wav_bytes),
        media_type='audio/wav',
        headers={'Content-Disposition': f'attachment; filename="{out_name}"'},
    )


@app.websocket('/ws/audio')
async def audio_ws(
    websocket: WebSocket,
    model: str = Query(default='deepfilter'),
):
    if model not in ('deepfilter', 'rnnoise', 'fullsubnet', 'passthrough'):
        model = 'deepfilter'

    await websocket.accept()
    session = AudioSession(model)
    buffer = np.array([], dtype=np.float32)
    loop = asyncio.get_event_loop()
    frames_processed = 0

    logger.info(f'Session start  model={model}  client={websocket.client}')

    try:
        while True:
            raw = await websocket.receive_bytes()
            samples = np.frombuffer(raw, dtype=np.float32).copy()
            buffer = np.concatenate([buffer, samples])

            out_chunks = []
            while len(buffer) >= FRAME_SIZE:
                frame = buffer[:FRAME_SIZE].copy()
                buffer = buffer[FRAME_SIZE:]
                enhanced = await loop.run_in_executor(
                    _executor, session.process_frame, frame
                )
                out_chunks.append(enhanced)
                frames_processed += 1

            if out_chunks:
                out = np.concatenate(out_chunks).astype(np.float32)
                await websocket.send_bytes(out.tobytes())

    except WebSocketDisconnect:
        logger.info(f'Session end  model={model}  frames={frames_processed}')
    except Exception as e:
        logger.error(f'Session error: {e}')
