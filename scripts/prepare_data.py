#!/usr/bin/env python3
"""Data preparation and inspection tools."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')


@click.group()
def cli():
    """Data preparation tools."""
    pass


@cli.command()
@click.option('--dataset', type=click.Choice(['voicebank', 'dns']), required=True)
def instructions(dataset):
    """Print dataset download instructions."""
    from src.training.data_prep import download_voicebank_instructions, download_dns_instructions
    if dataset == 'voicebank':
        download_voicebank_instructions()
    else:
        download_dns_instructions()


@cli.command()
@click.argument('src_dir')
@click.argument('dst_dir')
@click.option('--sr', default=48000, help='Target sample rate')
def resample(src_dir, dst_dir, sr):
    """Resample all WAV files to target sample rate."""
    from src.training.data_prep import resample_dataset
    n = resample_dataset(src_dir, dst_dir, target_sr=sr)
    click.echo(f"Resampled {n} files.")


@cli.command()
@click.argument('audio_dir')
@click.option('--sr', default=48000)
def stats(audio_dir, sr):
    """Compute dataset statistics."""
    from src.training.data_prep import compute_dataset_stats
    s = compute_dataset_stats(audio_dir, sr)
    for k, v in s.items():
        click.echo(f"  {k}: {v}")


@cli.command()
@click.argument('clean_dir')
@click.argument('noise_dir')
@click.argument('output_dir')
@click.option('--snr', default=5.0, help='SNR in dB')
@click.option('--sr', default=48000)
def mix(clean_dir, noise_dir, output_dir, snr, sr):
    """Create noisy mixtures from clean speech and noise files."""
    from src.training.data_prep import create_synthetic_noisy
    n = create_synthetic_noisy(clean_dir, noise_dir, output_dir, snr, sr)
    click.echo(f"Created {n} noisy mixtures.")


if __name__ == '__main__':
    cli()
