#!/usr/bin/env python3
"""Evaluation script — compare all models on VoiceBank test set."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')


@click.command()
@click.option('--test-dir', default='data/voicebank', help='VoiceBank test directory')
@click.option('--results-dir', default='results', help='Results output directory')
@click.option('--sr', default=48000, help='Sample rate for evaluation')
@click.option('--max-files', default=None, type=int, help='Limit test files for quick eval')
@click.option('--models', default='deepfilter,rnnoise', help='Comma-separated model list')
def main(test_dir, results_dir, sr, max_files, models):
    """Run full evaluation comparing all models."""
    from src.evaluation.evaluator import Evaluator
    from demo import _load_model

    evaluator = Evaluator(test_dir, results_dir, sample_rate=sr)

    model_list = []
    for name in models.split(','):
        name = name.strip()
        try:
            m = _load_model(name)
            model_list.append((name, m))
            click.echo(f"Loaded: {name} ({m.name})")
        except Exception as e:
            click.echo(f"Skipping {name}: {e}")

    if not model_list:
        click.echo("No models available. Install dependencies and retry.")
        return

    click.echo(f"\nEvaluating {len(model_list)} models on {test_dir}...")
    evaluator.compare_models(
        [m for _, m in model_list],
        [n for n, _ in model_list],
    )


if __name__ == '__main__':
    main()
