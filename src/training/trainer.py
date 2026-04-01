"""Training loop for DeepFilterNet3 fine-tuning."""
import os
import json
import logging
import time
from pathlib import Path
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class DeepFilterTrainer:
    """
    Fine-tunes DeepFilterNet3 on custom data.

    Loss: spectral L1 (computed in frequency domain, avoids non-differentiable
    Rust-based synthesis()) + SI-SDR monitored via enhance() at validation.
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.log_dir = Path(config.get('log_dir', 'logs'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = config.get('epochs', 50)
        self.batch_size = config.get('batch_size', 8)
        self.lr = config.get('learning_rate', 1e-4)
        self.sample_rate = config.get('sample_rate', 48000)

        self._model = None
        self._df_state = None
        self._optimizer = None
        self._scheduler = None
        self._nb_df = None

        self.history = {'train_loss': [], 'val_loss': [], 'val_si_sdr': []}

    def setup_model(self):
        """Initialize model and optimizer."""
        from df import init_df

        logger.info(f"Initializing DeepFilterNet3 for fine-tuning on {self.device}...")
        self._model, self._df_state, _ = init_df()
        self._model = self._model.to(self.device)

        self._nb_df = getattr(self._model, 'nb_df',
                              getattr(self._model, 'df_bins', 96))

        self._optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=1e-4,
        )

        warmup = self.config.get('warmup_epochs', 3)
        min_lr = float(self.config.get('min_lr', 1e-6))

        def lr_lambda(epoch):
            if epoch < warmup:
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(self.epochs - warmup, 1)
            import math
            cosine = 0.5 * (1 + math.cos(progress * math.pi))
            return max(min_lr / self.lr, cosine)

        self._scheduler = torch.optim.lr_scheduler.LambdaLR(
            self._optimizer, lr_lambda
        )

        total_params = sum(p.numel() for p in self._model.parameters())
        logger.info(f"DeepFilterNet3 parameters: {total_params:,} | device={self.device}")

    def setup_data(self, train_dataset, val_dataset=None):
        """Set up data loaders."""
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=(self.device == 'cuda'),
            drop_last=True,
        )

        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=2,
            )

    def _extract_features(self, audio_batch: torch.Tensor):
        """
        Extract DeepFilterNet spectral features for a batch.
        audio_batch: [B, 1, T] CPU tensor
        Returns: (spec, erb_feat, spec_feat) stacked across batch dim.
        """
        from df.enhance import df_features

        specs, erbs, feats = [], [], []
        for i in range(audio_batch.shape[0]):
            # df_features expects [C, T] CPU tensor (C=1 for mono)
            s, e, f = df_features(audio_batch[i], self._df_state, self._nb_df)
            specs.append(s)
            erbs.append(e)
            feats.append(f)

        return (
            torch.cat(specs, dim=0),
            torch.cat(erbs, dim=0),
            torch.cat(feats, dim=0),
        )

    def _compute_loss(self, clean: torch.Tensor, noisy: torch.Tensor) -> torch.Tensor:
        """
        Spectral-domain training loss.
        clean, noisy: [B, 1, T] CPU tensors.

        df_features() performs non-differentiable STFT (Rust), but gradients
        flow through model.forward() which is pure PyTorch.
        """
        spec_n, erb_n, feat_n = self._extract_features(noisy)
        spec_c, _, _ = self._extract_features(clean)

        spec_n = spec_n.to(self.device)
        erb_n = erb_n.to(self.device)
        feat_n = feat_n.to(self.device)
        spec_c = spec_c.to(self.device)

        if hasattr(self._model, 'reset_h0'):
            self._model.reset_h0(batch_size=spec_n.shape[0], device=self.device)

        self._model.train()
        enhanced_spec = self._model(spec_n.clone(), erb_n, feat_n)[0]  # [B, 1, Tf, F*2]

        T = min(enhanced_spec.shape[2], spec_c.shape[2])

        # L1 spectral loss (real+imag)
        spec_loss = F.l1_loss(enhanced_spec[:, :, :T, :], spec_c[:, :, :T, :])

        # Magnitude loss
        def mag(x):
            r, i = x[..., ::2], x[..., 1::2]
            return torch.sqrt(r ** 2 + i ** 2 + 1e-8)

        mag_loss = F.l1_loss(
            mag(enhanced_spec[:, :, :T, :]),
            mag(spec_c[:, :, :T, :]),
        )

        return spec_loss + 0.5 * mag_loss

    def train_epoch(self) -> float:
        """Train one epoch. Returns average loss."""
        self._model.train()
        total_loss = 0.0
        n_batches = 0

        from tqdm import tqdm
        for clean, noisy in tqdm(self.train_loader, desc="Training", leave=False):
            self._optimizer.zero_grad()
            loss = self._compute_loss(clean, noisy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            self._optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self) -> Dict:
        """Validate: spectral loss + SI-SDR (waveform level)."""
        if not self.val_loader:
            return {}

        from df.enhance import enhance
        from src.evaluation.metrics import compute_si_sdr

        total_loss = 0.0
        total_si_sdr = 0.0
        n_batches = 0

        for clean, noisy in self.val_loader:
            loss = self._compute_loss(clean, noisy)
            total_loss += loss.item()

            # SI-SDR monitoring via full enhance()
            enhanced = enhance(
                self._model, self._df_state,
                noisy.squeeze(0),   # [1, T]
                pad=True, atten_lim_db=100.0,
            )
            si_sdr = compute_si_sdr(
                clean.squeeze().numpy(),
                enhanced.squeeze().numpy(),
            )
            total_si_sdr += si_sdr
            n_batches += 1

        return {
            'val_loss': total_loss / max(n_batches, 1),
            'val_si_sdr': total_si_sdr / max(n_batches, 1),
        }

    def train(self):
        """Full training loop with early stopping."""
        self.setup_model()

        best_val_loss = float('inf')
        patience = self.config.get('patience', 10)
        no_improve = 0
        log_file = self.log_dir / 'training_log.json'

        logger.info(
            f"Training DeepFilterNet3: {self.epochs} epochs | "
            f"batch={self.batch_size} | lr={self.lr} | "
            f"device={self.device} | patience={patience}"
        )

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            train_loss = self.train_epoch()
            val_metrics = self.validate()
            self._scheduler.step()

            elapsed = time.time() - t0
            lr_now = self._optimizer.param_groups[0]['lr']

            self.history['train_loss'].append(train_loss)
            if 'val_loss' in val_metrics:
                self.history['val_loss'].append(val_metrics['val_loss'])
            if 'val_si_sdr' in val_metrics:
                self.history['val_si_sdr'].append(val_metrics['val_si_sdr'])

            log_str = (
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"loss={train_loss:.4f} | lr={lr_now:.2e} | time={elapsed:.1f}s"
            )
            if val_metrics:
                log_str += (
                    f" | val_loss={val_metrics.get('val_loss', 0):.4f}"
                    f" | SI-SDR={val_metrics.get('val_si_sdr', 0):.2f} dB"
                )
            logger.info(log_str)

            with open(log_file, 'w') as f:
                json.dump(self.history, f, indent=2)

            val_loss = val_metrics.get('val_loss', train_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                self.save_checkpoint('best_model.pt', epoch, train_loss, val_metrics)
                logger.info(f"  -> New best (val_loss={best_val_loss:.4f})")
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

            if epoch % 5 == 0:
                self.save_checkpoint(f'epoch_{epoch:03d}.pt', epoch, train_loss, val_metrics)

        logger.info(f"Training complete. Best val_loss={best_val_loss:.4f}")

    def save_checkpoint(self, filename: str, epoch: int, loss: float, val_metrics: Dict):
        path = self.checkpoint_dir / filename
        torch.save({
            'epoch': epoch,
            'model_state_dict': self._model.state_dict(),
            'optimizer_state_dict': self._optimizer.state_dict(),
            'loss': loss,
            'val_metrics': val_metrics,
            'config': self.config,
        }, str(path))

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        if self._model is None:
            self.setup_model()
        self._model.load_state_dict(checkpoint['model_state_dict'])
        if self._optimizer and 'optimizer_state_dict' in checkpoint:
            self._optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"Loaded checkpoint: {path} (epoch {checkpoint.get('epoch', '?')})")
        return checkpoint
