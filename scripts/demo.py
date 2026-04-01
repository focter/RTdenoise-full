#!/usr/bin/env python3
"""
Real-time system audio noise reduction demo.

Usage:
    # Real-time (requires PulseAudio loopback setup):
    python scripts/demo.py realtime --model deepfilter

    # File-based (process a WAV file):
    python scripts/demo.py file input.wav output_enhanced.wav --model deepfilter

    # Compare all models on a file:
    python scripts/demo.py compare input.wav

    # List audio devices:
    python scripts/demo.py devices

    # Setup PulseAudio loopback:
    python scripts/demo.py setup-audio
"""
import sys
import os
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('demo')


@click.group()
def cli():
    """Real-time Audio Noise Reduction Demo System"""
    pass


@cli.command()
@click.argument('input_file')
@click.argument('output_file', default=None, required=False)
@click.option('--model', '-m', default='deepfilter',
              type=click.Choice(['deepfilter', 'rnnoise', 'fullsubnet', 'passthrough']),
              help='Noise reduction model to use')
@click.option('--sr', default=48000, help='Sample rate (Hz)')
@click.option('--frame-size', default=480, help='Frame size in samples')
@click.option('--show-stats', is_flag=True, help='Show processing statistics')
def file(input_file, output_file, model, sr, frame_size, show_stats):
    """Process an audio file and save enhanced output."""
    if output_file is None:
        from pathlib import Path
        p = Path(input_file)
        output_file = str(p.parent / f"{p.stem}_enhanced_{model}{p.suffix}")

    logger.info(f"Loading model: {model}")
    m = _load_model(model)

    from src.pipeline.pipeline import FilePipeline
    pipeline = FilePipeline(m, sample_rate=sr, frame_size=frame_size)

    logger.info(f"Processing: {input_file}")
    stats = pipeline.process_file(input_file, output_file)

    logger.info(f"Saved enhanced audio: {output_file}")
    click.echo(f"\n{'='*50}")
    click.echo(f"  Model         : {m.name}")
    click.echo(f"  Input         : {input_file}")
    click.echo(f"  Output        : {output_file}")
    click.echo(f"  Duration      : {stats['duration']:.2f}s")
    click.echo(f"  Processing    : {stats['processing_time']:.3f}s")
    click.echo(f"  Real-time x   : {stats['real_time_factor']:.1f}x")
    click.echo(f"{'='*50}\n")


@cli.command()
@click.argument('input_file')
@click.option('--sr', default=48000, help='Sample rate')
@click.option('--output-dir', default='results/compare', help='Output directory')
def compare(input_file, sr, output_dir):
    """Compare all models on a single audio file."""
    import os
    from pathlib import Path
    from src.pipeline.pipeline import FilePipeline
    from src.utils.audio import load_audio, save_audio
    from src.evaluation.metrics import compute_all_metrics, format_metrics

    os.makedirs(output_dir, exist_ok=True)

    model_names = ['passthrough', 'rnnoise', 'fullsubnet', 'deepfilter']
    results = {}

    click.echo(f"\nComparing models on: {input_file}")
    click.echo("=" * 60)

    for model_name in model_names:
        try:
            m = _load_model(model_name)
            pipeline = FilePipeline(m, sample_rate=sr)

            out_path = str(Path(output_dir) / f"{Path(input_file).stem}_{model_name}.wav")
            stats = pipeline.process_file(input_file, out_path)

            click.echo(f"\n{model_name:15s}: RTF={stats['real_time_factor']:.1f}x  -> {out_path}")
            results[model_name] = stats
        except Exception as e:
            click.echo(f"\n{model_name:15s}: FAILED - {e}")

    click.echo("\nDone! Enhanced audio files saved to: " + output_dir)


@cli.command()
@click.option('--model', '-m', default='deepfilter',
              type=click.Choice(['deepfilter', 'rnnoise', 'fullsubnet', 'passthrough']),
              help='Model to use')
@click.option('--input-device', default=None, help='Input device name or index (use "devices" to list)')
@click.option('--output-device', default=None, help='Output device name or index')
@click.option('--monitor', is_flag=True, help='Capture from PulseAudio monitor source (system audio)')
@click.option('--duration', default=0, type=float, help='Duration in seconds (0=continuous, Ctrl+C to stop)')
@click.option('--save-output', default=None, help='Also save processed audio to file')
def realtime(model, input_device, output_device, monitor, duration, save_output):
    """
    Real-time noise reduction on live audio.

    To capture system audio (from a playing video):
    1. Run: python scripts/demo.py setup-audio
    2. Set your video player to output to the "denoised" PulseAudio sink
    3. Run: python scripts/demo.py realtime --monitor
    """
    logger.info(f"Loading model: {model}")
    m = _load_model(model)

    # Determine input device
    if monitor:
        input_dev = 'denoised.monitor'
        click.echo(f"Capturing from PulseAudio monitor: {input_dev}")
        click.echo("Make sure your video player outputs to the 'denoised' sink.")
        click.echo("(Run 'python scripts/demo.py setup-audio' first if not done)")
    else:
        input_dev = input_device

    from src.pipeline.capture import PulseCapture
    from src.pipeline.output import PulseOutput, FileOutput
    from src.pipeline.pipeline import RealtimePipeline

    DeviceCapture = PulseCapture
    DeviceOutput = PulseOutput

    frame_size = getattr(m, 'frame_size', 480)
    sample_rate = getattr(m, 'sample_rate', 48000)

    pipeline = RealtimePipeline(m, {
        'sample_rate': sample_rate,
        'frame_size': frame_size,
    })

    capture = DeviceCapture(device=input_dev, frame_size=frame_size, sample_rate=sample_rate)
    pipeline.set_capture(capture)

    device_output = DeviceOutput(device=output_device, frame_size=frame_size, sample_rate=sample_rate)
    pipeline.set_output(device_output)

    file_out = None
    if save_output:
        file_out = FileOutput(save_output, sample_rate=sample_rate)

    # Stats display callback
    frame_count = [0]

    def on_frame(count, latency_ms):
        frame_count[0] = count
    pipeline.on_frame_processed = on_frame

    click.echo(f"\nStarting real-time pipeline with {m.name}")
    click.echo("Press Ctrl+C to stop\n")

    try:
        pipeline.start()

        if duration > 0:
            time.sleep(duration)
        else:
            while True:
                time.sleep(1.0)
                stats = pipeline.get_stats()
                click.echo(
                    f"\rFrames: {stats['frames_processed']:6d} | "
                    f"Latency: {stats['avg_latency_ms']:.1f}ms | "
                    f"RTF: {stats['real_time_factor']:.2f}x | "
                    f"Buffer: {stats['input_buffer_size']:2d}",
                    nl=False
                )
    except KeyboardInterrupt:
        click.echo("\n\nStopping...")
    finally:
        pipeline.stop()
        if file_out:
            file_out.save()

        stats = pipeline.get_stats()
        click.echo(f"\nProcessed {stats['frames_processed']} frames in {stats['elapsed_seconds']:.1f}s")
        click.echo(f"Average latency: {stats['avg_latency_ms']:.1f}ms")


@cli.command()
def devices():
    """List PulseAudio sinks and sources."""
    import subprocess
    try:
        res = subprocess.run(['pactl', 'list', 'sinks', 'short'],
                             capture_output=True, text=True)
        click.echo("\nPulseAudio Sinks (output):")
        click.echo("=" * 70)
        click.echo(res.stdout or "  (none)")

        res = subprocess.run(['pactl', 'list', 'sources', 'short'],
                             capture_output=True, text=True)
        click.echo("PulseAudio Sources (input/monitor):")
        click.echo("=" * 70)
        click.echo(res.stdout or "  (none)")
    except FileNotFoundError:
        click.echo("pactl not found — is PulseAudio running?")


@cli.command('setup-audio')
def setup_audio():
    """
    Set up PulseAudio virtual sink for system audio capture demo.

    Creates a virtual sink called 'denoised'. Route your video player
    to this sink, then use 'realtime --monitor' to process it.
    """
    import subprocess

    click.echo("Setting up PulseAudio virtual sink for demo...")

    # Load null sink module
    try:
        result = subprocess.run(
            ['pactl', 'load-module', 'module-null-sink',
             'sink_name=denoised',
             'sink_properties=device.description="Denoised_Input"',
             'rate=48000', 'channels=1'],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            module_id = result.stdout.strip()
            click.echo(f"Created virtual sink 'denoised' (module id: {module_id})")
        else:
            click.echo(f"Warning: {result.stderr}")
    except Exception as e:
        click.echo(f"Failed to create virtual sink: {e}")
        return

    click.echo("""
Setup complete!

To use the demo:
1. Open your video player (VLC, mpv, etc.)
2. Change audio output to "Denoised_Input" sink
   - VLC: Audio > Audio Device > Denoised_Input
   - mpv: --audio-device=pulse/denoised
   - System-wide: pactl set-default-sink denoised
3. Run the demo:
   python scripts/demo.py realtime --monitor --model deepfilter

The noise-reduced audio will play through your default speakers.

To remove the virtual sink later:
   pactl unload-module <module_id>
""")


@cli.command()
@click.option('--test-dir', required=True, help='Test set directory (with clean/ and noisy/ subdirs)')
@click.option('--results-dir', default='results', help='Output directory for results')
@click.option('--model', '-m', multiple=True, default=['deepfilter', 'rnnoise'],
              type=click.Choice(['deepfilter', 'rnnoise', 'fullsubnet', 'passthrough']),
              help='Models to evaluate (can specify multiple)')
@click.option('--max-files', default=None, type=int, help='Limit number of test files')
@click.option('--sr', default=48000, help='Evaluation sample rate')
def evaluate(test_dir, results_dir, model, max_files, sr):
    """Run evaluation on a test set and compare models."""
    from src.evaluation.evaluator import Evaluator

    evaluator = Evaluator(test_dir, results_dir, sample_rate=sr)

    models_list = []
    names = []
    for model_name in model:
        try:
            m = _load_model(model_name)
            models_list.append(m)
            names.append(model_name)
        except Exception as e:
            click.echo(f"Failed to load {model_name}: {e}")

    if not models_list:
        click.echo("No models loaded. Exiting.")
        return

    if len(models_list) == 1:
        evaluator.evaluate_model(models_list[0], names[0], max_files=max_files)
    else:
        evaluator.compare_models(models_list, names, max_files=max_files)


def _load_model(name: str):
    """Load a model by name."""
    if name == 'deepfilter':
        from src.models.deepfilter import DeepFilterModel
        return DeepFilterModel()
    elif name == 'rnnoise':
        from src.models.rnnoise import RNNoiseModel
        return RNNoiseModel()
    elif name == 'fullsubnet':
        from src.models.fullsubnet import FullSubNetModel
        return FullSubNetModel()
    elif name == 'passthrough':
        from src.models.passthrough import PassthroughModel
        return PassthroughModel()
    else:
        raise ValueError(f"Unknown model: {name}")


if __name__ == '__main__':
    cli()
