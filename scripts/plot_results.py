#!/usr/bin/env python3
"""
生成论文用对比图表：
  1. 模型指标对比柱状图 (PESQ / STOI / SI-SDR)
  2. 训练曲线 (loss / SI-SDR)
  3. 各噪声类型分项指标热力图（如果结果包含足够信息）
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import numpy as np
from pathlib import Path


@click.group()
def cli():
    pass


@cli.command()
@click.option('--results-dir', default='results', help='包含 *_results.json 的目录')
@click.option('--out-dir', default='results/figures', help='图片输出目录')
def compare(results_dir, out_dir):
    """从 results/ 中的 JSON 生成模型对比柱状图。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 收集所有模型结果
    results = {}
    for f in sorted(results_dir.glob('*_results.json')):
        with open(f) as fp:
            data = json.load(fp)
        agg = data.get('aggregate', {})
        model_name = agg.get('model', f.stem.replace('_results', ''))
        results[model_name] = agg

    if not results:
        click.echo(f"未找到结果文件 in {results_dir}/*.json")
        return

    click.echo(f"找到 {len(results)} 个模型结果: {list(results.keys())}")

    metrics = [
        ('pesq',   'PESQ (WB-MOS)',    'MOS-LQO',  [1.0, 4.5]),
        ('stoi',   'STOI',             'Score',     [0.0, 1.0]),
        ('si_sdr', 'SI-SDR',           'dB',        None),
    ]

    models = list(results.keys())
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']

    for metric_key, title, ylabel, ylim in metrics:
        vals = [results[m].get(metric_key) for m in models]
        if all(v is None for v in vals):
            click.echo(f"跳过 {metric_key}（无数据）")
            continue

        fig, ax = plt.subplots(figsize=(max(6, len(models)*1.5), 5))
        x = np.arange(len(models))
        bars = ax.bar(x, [v if v is not None else 0 for v in vals],
                      color=colors[:len(models)], alpha=0.85, width=0.6, edgecolor='white', linewidth=1.5)

        for bar, val in zip(bars, vals):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if ylim:
            ax.set_ylim(ylim)

        plt.tight_layout()
        out_path = out_dir / f'{metric_key}_comparison.png'
        plt.savefig(out_path, dpi=150)
        plt.close()
        click.echo(f"保存: {out_path}")

    # 综合对比图（三指标并排）
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (metric_key, title, ylabel, ylim) in zip(axes, metrics):
        vals = [results[m].get(metric_key) for m in models]
        if all(v is None for v in vals):
            ax.set_visible(False)
            continue
        x = np.arange(len(models))
        bars = ax.bar(x, [v if v is not None else 0 for v in vals],
                      color=colors[:len(models)], alpha=0.85, width=0.6, edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, vals):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9, rotation=15, ha='right')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if ylim:
            ax.set_ylim(ylim)

    plt.tight_layout()
    out_path = out_dir / 'model_comparison_all.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    click.echo(f"\n综合对比图: {out_path}")


@cli.command()
@click.option('--log-file', default='logs/training_log.json', help='训练日志 JSON')
@click.option('--out-dir', default='results/figures', help='图片输出目录')
def training(log_file, out_dir):
    """绘制训练曲线（loss + SI-SDR）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(log_file) as f:
        hist = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss 曲线
    ax = axes[0]
    epochs = range(1, len(hist['train_loss']) + 1)
    ax.plot(epochs, hist['train_loss'], label='Train Loss', color='#2196F3', linewidth=2)
    if hist.get('val_loss'):
        ax.plot(range(1, len(hist['val_loss'])+1), hist['val_loss'],
                label='Val Loss', color='#FF5722', linewidth=2, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss', fontweight='bold')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # SI-SDR 曲线
    ax = axes[1]
    if hist.get('val_si_sdr'):
        ax.plot(range(1, len(hist['val_si_sdr'])+1), hist['val_si_sdr'],
                color='#4CAF50', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('SI-SDR (dB)')
        ax.set_title('Validation SI-SDR', fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    else:
        axes[1].set_visible(False)

    plt.tight_layout()
    out_path = out_dir / 'training_curves.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    click.echo(f"训练曲线: {out_path}")


@cli.command()
@click.option('--benchmark-file', default='results/benchmark.json', help='benchmark JSON 路径')
@click.option('--out-dir', default='results/figures', help='图片输出目录')
def benchmark(benchmark_file, out_dir):
    """绘制延迟/RTF对比图。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(benchmark_file) as f:
        data = json.load(f)

    models = [r['model'] for r in data]
    mean_ms = [r['latency_mean_ms'] for r in data]
    p95_ms = [r['latency_p95_ms'] for r in data]
    rtf = [r['real_time_factor'] for r in data]
    frame_ms = data[0]['frame_duration_ms'] if data else 10.0

    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0']
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Latency subplot
    ax = axes[0]
    bars = ax.bar(x, mean_ms, color=colors[:len(models)], alpha=0.85, width=0.5,
                  label='Mean', edgecolor='white', linewidth=1.5)
    ax.errorbar(x, mean_ms, yerr=[np.array(mean_ms) - np.array(mean_ms),
                                   np.array(p95_ms) - np.array(mean_ms)],
                fmt='none', color='black', capsize=5, linewidth=1.5, label='P95')
    ax.axhline(y=frame_ms, color='red', linestyle='--', linewidth=1.5,
               label=f'Frame ({frame_ms:.0f} ms)')
    for bar, val in zip(bars, mean_ms):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Latency (ms)', fontsize=11)
    ax.set_title('Frame Processing Latency', fontweight='bold')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # RTF subplot
    ax = axes[1]
    bars = ax.bar(x, rtf, color=colors[:len(models)], alpha=0.85, width=0.5,
                  edgecolor='white', linewidth=1.5)
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, label='Real-time (1×)')
    for bar, val in zip(bars, rtf):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}×', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Real-time Factor (×)', fontsize=11)
    ax.set_title('Real-time Factor', fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_yscale('log')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    out_path = out_dir / 'benchmark.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    click.echo(f"延迟/RTF图: {out_path}")


@cli.command('all')
@click.option('--results-dir', default='results', help='结果目录')
@click.option('--out-dir', default='results/figures')
def all_plots(results_dir, out_dir):
    """生成所有图表（对比图 + 训练曲线 + 延迟图）。"""
    from click.testing import CliRunner
    runner = CliRunner()
    runner.invoke(compare, ['--results-dir', results_dir, '--out-dir', out_dir])
    log = Path('logs/training_log.json')
    if log.exists():
        runner.invoke(training, ['--log-file', str(log), '--out-dir', out_dir])
    bench = Path(results_dir) / 'benchmark.json'
    if bench.exists():
        runner.invoke(benchmark, ['--benchmark-file', str(bench), '--out-dir', out_dir])


if __name__ == '__main__':
    cli()
