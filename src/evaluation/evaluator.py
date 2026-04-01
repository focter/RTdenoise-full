"""Evaluation runner: compare models on a test set."""
import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

from .metrics import compute_all_metrics, format_metrics
from src.utils.audio import load_audio

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Runs models on matched clean/noisy pairs and collects metrics.

    Expected directory structure:
        test_dir/
            clean/   (or clean_wav/)
            noisy/   (or noisy_wav/)
    """

    def __init__(self, test_dir: str, results_dir: str = "results", sample_rate: int = 16000):
        self.test_dir = Path(test_dir)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate

    def find_pairs(self) -> List[Dict]:
        """Find matched clean/noisy pairs in test directory."""
        # Try multiple common structures
        for clean_name in ['clean', 'clean_wav', 'clean_testset_wav']:
            clean_dir = self.test_dir / clean_name
            if clean_dir.exists():
                break
        else:
            raise FileNotFoundError(f"No clean subdirectory found in {self.test_dir}")

        for noisy_name in ['noisy', 'noisy_wav', 'noisy_testset_wav']:
            noisy_dir = self.test_dir / noisy_name
            if noisy_dir.exists():
                break
        else:
            raise FileNotFoundError(f"No noisy subdirectory found in {self.test_dir}")

        pairs = []
        for clean_file in sorted(clean_dir.glob("*.wav")):
            noisy_file = noisy_dir / clean_file.name
            if noisy_file.exists():
                pairs.append({
                    'name': clean_file.stem,
                    'clean': str(clean_file),
                    'noisy': str(noisy_file),
                })

        logger.info(f"Found {len(pairs)} test pairs")
        return pairs

    def evaluate_model(self, model, model_name: str = None, max_files: Optional[int] = None) -> Dict:
        """Evaluate a model on the test set. Returns aggregate metrics."""
        from src.pipeline.pipeline import FilePipeline

        name = model_name or model.name
        pairs = self.find_pairs()
        if max_files:
            pairs = pairs[:max_files]

        output_dir = self.results_dir / name
        output_dir.mkdir(parents=True, exist_ok=True)

        pipeline = FilePipeline(model, sample_rate=self.sample_rate)

        all_metrics = []
        import time
        processing_times = []

        for pair in tqdm(pairs, desc=f"Evaluating {name}"):
            clean, _ = load_audio(pair['clean'], target_sr=self.sample_rate)
            noisy, _ = load_audio(pair['noisy'], target_sr=self.sample_rate)

            t0 = time.perf_counter()
            enhanced = pipeline.process_audio(noisy)
            dt = time.perf_counter() - t0
            processing_times.append(dt)

            # Save enhanced audio
            out_path = output_dir / f"{pair['name']}_enhanced.wav"
            from src.utils.audio import save_audio
            save_audio(str(out_path), enhanced, self.sample_rate)

            # Compute metrics
            m = compute_all_metrics(clean, enhanced, self.sample_rate, noisy=noisy)
            m['file'] = pair['name']
            m['duration'] = len(clean) / self.sample_rate
            m['processing_time'] = dt
            m['rtf'] = m['duration'] / dt
            all_metrics.append(m)

        # Aggregate
        aggregate = self._aggregate_metrics(all_metrics)
        aggregate['model'] = name
        aggregate['n_files'] = len(pairs)
        aggregate['avg_rtf'] = float(np.mean([m['rtf'] for m in all_metrics]))

        # Save results
        result_file = self.results_dir / f"{name}_results.json"
        with open(result_file, 'w') as f:
            json.dump({'aggregate': aggregate, 'per_file': all_metrics}, f, indent=2)

        logger.info(f"\nResults for {name}:\n{format_metrics(aggregate)}")
        logger.info(f"RTF: {aggregate['avg_rtf']:.2f}x  |  Saved to {result_file}")

        return aggregate

    def _aggregate_metrics(self, metrics_list: List[Dict]) -> Dict:
        """Average numeric metrics across files."""
        aggregate = {}
        numeric_keys = ['si_sdr', 'sdr', 'pesq', 'stoi', 'si_sdr_i', 'pesq_i', 'stoi_i']

        for key in numeric_keys:
            values = [m[key] for m in metrics_list if key in m and m[key] is not None]
            if values:
                aggregate[key] = float(np.mean(values))

        return aggregate

    def compare_models(self, models: List, model_names: List[str] = None, max_files: Optional[int] = None) -> Dict:
        """Compare multiple models and print comparison table."""
        results = {}
        for i, model in enumerate(models):
            name = model_names[i] if model_names else model.name
            results[name] = self.evaluate_model(model, model_name=name, max_files=max_files)

        # Print comparison table
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)

        metric_keys = ['pesq', 'stoi', 'si_sdr', 'si_sdr_i']
        header = f"{'Model':<25}" + "".join(f"{k:>12}" for k in metric_keys) + f"{'RTF':>8}"
        print(header)
        print("-"*80)

        for name, agg in results.items():
            row = f"{name:<25}"
            for k in metric_keys:
                v = agg.get(k)
                row += f"{v:>12.3f}" if v is not None else f"{'N/A':>12}"
            row += f"{agg.get('avg_rtf', 0):>8.1f}"
            print(row)

        print("="*80)

        # Save comparison
        comp_file = self.results_dir / "comparison.json"
        with open(comp_file, 'w') as f:
            json.dump(results, f, indent=2)

        return results
