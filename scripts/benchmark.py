#!/usr/bin/env python3
"""
System performance benchmark: latency, RTF, CPU/memory usage.
Records: end-to-end latency, real-time factor, CPU, memory.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import logging
import numpy as np
import click

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('benchmark')


def measure_model_performance(model, n_frames: int = 1000, frame_size: int = 480, sample_rate: int = 48000) -> dict:
    """Measure model inference performance."""
    import psutil

    frame_duration_ms = frame_size / sample_rate * 1000

    # Warmup
    dummy = np.random.randn(frame_size).astype(np.float32) * 0.1
    for _ in range(10):
        model.process_frame(dummy)

    # Benchmark
    latencies = []
    process = psutil.Process(os.getpid())

    cpu_before = process.cpu_percent()
    mem_before = process.memory_info().rss / 1024 / 1024  # MB

    t_total_start = time.perf_counter()

    for _ in range(n_frames):
        frame = np.random.randn(frame_size).astype(np.float32) * 0.1
        t0 = time.perf_counter()
        _ = model.process_frame(frame)
        latencies.append((time.perf_counter() - t0) * 1000)

    total_time = time.perf_counter() - t_total_start

    cpu_after = process.cpu_percent()
    mem_after = process.memory_info().rss / 1024 / 1024  # MB

    audio_duration = n_frames * frame_size / sample_rate
    rtf = audio_duration / total_time

    return {
        'model': model.name,
        'n_frames': n_frames,
        'frame_size': frame_size,
        'sample_rate': sample_rate,
        'frame_duration_ms': frame_duration_ms,
        'latency_mean_ms': float(np.mean(latencies)),
        'latency_p50_ms': float(np.percentile(latencies, 50)),
        'latency_p95_ms': float(np.percentile(latencies, 95)),
        'latency_p99_ms': float(np.percentile(latencies, 99)),
        'latency_max_ms': float(np.max(latencies)),
        'total_time_s': total_time,
        'audio_duration_s': audio_duration,
        'real_time_factor': rtf,
        'is_realtime': rtf > 1.0,
        'cpu_percent': cpu_after,
        'memory_mb': mem_after,
        'memory_delta_mb': mem_after - mem_before,
    }


@click.command()
@click.option('--models', default='passthrough,rnnoise,fullsubnet,deepfilter',
              help='Comma-separated models to benchmark')
@click.option('--n-frames', default=500, help='Number of frames to process')
@click.option('--frame-size', default=480)
@click.option('--sr', default=48000)
@click.option('--output', default='results/benchmark.json', help='Output JSON file')
def main(models, n_frames, frame_size, sr, output):
    """Benchmark model performance: latency, RTF, resource usage."""
    try:
        import psutil
    except ImportError:
        click.echo("psutil not installed. Run: pip install psutil")
        return

    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else '.', exist_ok=True)

    all_results = []

    for model_name in models.split(','):
        model_name = model_name.strip()
        try:
            if model_name == 'passthrough':
                from src.models.passthrough import PassthroughModel
                m = PassthroughModel()
            elif model_name == 'rnnoise':
                from src.models.rnnoise import RNNoiseModel
                m = RNNoiseModel()
            elif model_name == 'fullsubnet':
                from src.models.fullsubnet import FullSubNetModel
                m = FullSubNetModel()
            elif model_name == 'deepfilter':
                from src.models.deepfilter import DeepFilterModel
                m = DeepFilterModel()
            else:
                click.echo(f"Unknown model: {model_name}")
                continue

            click.echo(f"\nBenchmarking {m.name}...")
            result = measure_model_performance(m, n_frames, frame_size, sr)
            all_results.append(result)

            rt_flag = "REALTIME" if result['is_realtime'] else "NOT REALTIME"
            click.echo(f"  Latency (mean/p95/max): {result['latency_mean_ms']:.2f} / {result['latency_p95_ms']:.2f} / {result['latency_max_ms']:.2f} ms")
            click.echo(f"  Frame duration: {result['frame_duration_ms']:.1f} ms")
            click.echo(f"  Real-time factor: {result['real_time_factor']:.2f}x [{rt_flag}]")
            click.echo(f"  Memory: {result['memory_mb']:.0f} MB (+{result['memory_delta_mb']:.0f} MB)")

        except Exception as e:
            click.echo(f"  FAILED: {e}")

    if all_results:
        with open(output, 'w') as f:
            json.dump(all_results, f, indent=2)
        click.echo(f"\nResults saved to {output}")

        # Print comparison table
        click.echo("\n" + "="*80)
        click.echo("BENCHMARK SUMMARY")
        click.echo("="*80)
        click.echo(f"{'Model':<25} {'Mean(ms)':>10} {'P95(ms)':>10} {'RTF':>8} {'Memory(MB)':>12}")
        click.echo("-"*80)
        for r in all_results:
            rt_flag = "+" if r['is_realtime'] else "-"
            click.echo(f"{r['model']:<25} {r['latency_mean_ms']:>10.2f} {r['latency_p95_ms']:>10.2f} "
                      f"{r['real_time_factor']:>7.1f}{rt_flag} {r['memory_mb']:>12.0f}")
        click.echo("="*80)


if __name__ == '__main__':
    main()
