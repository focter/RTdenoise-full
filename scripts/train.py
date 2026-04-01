#!/usr/bin/env python3
"""Training entry point for DeepFilterNet2 fine-tuning."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import yaml
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('train')


@click.command()
@click.option('--config', default='configs/training.yaml', help='Training config YAML')
@click.option('--resume', default=None, help='Resume from checkpoint path')
@click.option('--epochs', default=None, type=int, help='Override epochs')
@click.option('--batch-size', default=None, type=int, help='Override batch size')
@click.option('--dry-run', is_flag=True, help='Run 1 batch to verify setup')
def main(config, resume, epochs, batch_size, dry_run):
    """Fine-tune DeepFilterNet2 on speech enhancement data."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get('training', cfg)

    if epochs:
        train_cfg['epochs'] = epochs
    if batch_size:
        train_cfg['batch_size'] = batch_size
    if dry_run:
        train_cfg['epochs'] = 1

    # Verify data exists
    data_cfg = train_cfg.get('data', {})
    train_clean = data_cfg.get('train_clean_dir', 'data/voicebank/clean_trainset_28spk_wav')
    train_noisy = data_cfg.get('train_noisy_dir', 'data/voicebank/noisy_trainset_28spk_wav')

    if not os.path.exists(train_clean) or not os.path.exists(train_noisy):
        logger.error(f"Training data not found at {train_clean} or {train_noisy}")
        logger.error("Run: python scripts/prepare_data.py --help")
        logger.error("Or download VoiceBank+DEMAND dataset manually.")
        return

    from src.training.dataset import VoiceBankDataset
    from src.training.trainer import DeepFilterTrainer

    sr = train_cfg.get('sample_rate', 48000)
    seg_len = train_cfg.get('segment_length', 4.0)
    max_files = 5 if dry_run else None

    logger.info("Building datasets...")
    train_ds = VoiceBankDataset(train_clean, train_noisy, sr, seg_len, is_train=True, max_files=max_files)

    val_clean = data_cfg.get('val_clean_dir')
    val_noisy = data_cfg.get('val_noisy_dir')
    val_ds = None
    if val_clean and val_noisy and os.path.exists(val_clean):
        val_ds = VoiceBankDataset(val_clean, val_noisy, sr, seg_len, is_train=False, max_files=10 if dry_run else None)

    trainer = DeepFilterTrainer(train_cfg)
    trainer.setup_data(train_ds, val_ds)

    if resume:
        trainer.setup_model()
        trainer.load_checkpoint(resume)
        trainer.train()
    else:
        trainer.train()

    logger.info("Training complete!")


if __name__ == '__main__':
    main()
