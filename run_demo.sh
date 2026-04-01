#!/usr/bin/env bash
# =============================================================================
# Real-time Audio Noise Reduction Demo Launcher
# =============================================================================
# Usage:
#   ./run_demo.sh                    # default: DeepFilterNet3 real-time demo
#   ./run_demo.sh --model rnnoise    # use RNNoise (lightweight)
#   ./run_demo.sh --file input.wav   # process a file
#   ./run_demo.sh --setup            # setup PulseAudio only
#   ./run_demo.sh --evaluate         # run evaluation on test set
#   ./run_demo.sh --benchmark        # run performance benchmark
# =============================================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL="deepfilter"
COMMAND="realtime"
INPUT_FILE=""
EXTRA_ARGS=""

# Parse args
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)    MODEL="$2"; shift 2 ;;
    --file)     COMMAND="file"; INPUT_FILE="$2"; shift 2 ;;
    --setup)    COMMAND="setup"; shift ;;
    --evaluate) COMMAND="evaluate"; shift ;;
    --benchmark)COMMAND="benchmark"; shift ;;
    --monitor)  EXTRA_ARGS="$EXTRA_ARGS --monitor"; shift ;;
    --save)     EXTRA_ARGS="$EXTRA_ARGS --save-output $2"; shift 2 ;;
    *) echo "Unknown arg: $1"; shift ;;
  esac
done

# ---- Setup PulseAudio virtual sink ----------------------------------------
setup_pulse() {
  echo "Setting up PulseAudio virtual sink..."

  # Check if already exists
  if pactl list sinks short 2>/dev/null | grep -q "^[0-9]*[[:space:]]*denoised"; then
    echo "  Virtual sink 'denoised' already exists."
  else
    MODULE_ID=$(pactl load-module module-null-sink \
      sink_name=denoised \
      sink_properties=device.description="Denoised_Input" \
      rate=48000 channels=1 2>/dev/null)
    if [ $? -eq 0 ]; then
      echo "  Created virtual sink 'denoised' (module $MODULE_ID)"
    else
      echo "  WARNING: Could not create virtual sink. PulseAudio may not be running."
    fi
  fi

  echo ""
  echo "  Current PulseAudio sinks:"
  pactl list sinks short 2>/dev/null | sed 's/^/    /'
  echo ""
  echo "  Current PulseAudio sources:"
  pactl list sources short 2>/dev/null | sed 's/^/    /'
}

# ---- Activate conda env ---------------------------------------------------
activate_env() {
  if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate llm 2>/dev/null || true
  fi
}

# ---- Main -----------------------------------------------------------------
activate_env

case $COMMAND in
  setup)
    setup_pulse
    echo ""
    echo "Setup complete! To run the demo:"
    echo "  1. Route your video player to 'Denoised_Input' sink"
    echo "     VLC: Audio > Audio Device > Denoised_Input"
    echo "     mpv: mpv --audio-device=pulse/denoised your_video.mp4"
    echo "  2. Run: ./run_demo.sh --monitor"
    ;;

  realtime)
    setup_pulse
    echo "============================================================"
    echo " Real-time Audio Noise Reduction"
    echo " Model : $MODEL"
    echo "============================================================"
    echo ""
    echo "To process system audio:"
    echo "  Route video player output → 'Denoised_Input' PulseAudio sink"
    echo "  e.g.:  mpv --audio-device=pulse/denoised your_video.mp4"
    echo ""
    echo "Press Ctrl+C to stop."
    echo ""
    python scripts/demo.py realtime \
      --model "$MODEL" \
      --monitor \
      $EXTRA_ARGS
    ;;

  file)
    if [ -z "$INPUT_FILE" ]; then
      echo "ERROR: --file requires a path. e.g.: ./run_demo.sh --file data/test_audio/test_noisy.wav"
      exit 1
    fi
    echo "Processing file: $INPUT_FILE"
    python scripts/demo.py file "$INPUT_FILE" --model "$MODEL" --show-stats
    ;;

  evaluate)
    echo "Running evaluation on VoiceBank+DEMAND test set..."
    python scripts/demo.py evaluate \
      --test-dir data/test48 \
      --results-dir results \
      --model deepfilter \
      --model rnnoise \
      --sr 48000
    echo ""
    echo "Generating figures..."
    python scripts/plot_results.py compare --results-dir results --out-dir results/figures
    echo "Figures saved to results/figures/"
    ;;

  benchmark)
    echo "Running system performance benchmark..."
    python scripts/benchmark.py \
      --models "passthrough,rnnoise,deepfilter" \
      --n-frames 500 \
      --output results/benchmark.json
    ;;
esac
