#!/bin/bash
# Setup PulseAudio virtual sink for real-time noise reduction demo.
# This creates a "denoised" virtual sink that captures all audio routed to it.
# Route your video player to this sink, then our pipeline reads the monitor.

set -e

SINK_NAME="denoised"
SINK_DESC="Denoised_Input"

echo "Setting up PulseAudio virtual sink: $SINK_NAME"

# Check if sink already exists
if pactl list sinks short | grep -q "$SINK_NAME"; then
    echo "Sink '$SINK_NAME' already exists."
else
    MODULE_ID=$(pactl load-module module-null-sink \
        sink_name="$SINK_NAME" \
        sink_properties=device.description="$SINK_DESC")
    echo "Created virtual sink '$SINK_NAME' (module $MODULE_ID)"
fi

# Show current sinks
echo ""
echo "Current PulseAudio sinks:"
pactl list sinks short

echo ""
echo "Current PulseAudio sources:"
pactl list sources short

echo ""
echo "==============================="
echo "To use the demo:"
echo "1. Route video player to: $SINK_NAME"
echo "   - mpv: mpv --audio-device=pulse/$SINK_NAME video.mp4"
echo "   - VLC: Audio > Audio Device > $SINK_DESC"
echo "   - System-wide: pactl set-default-sink $SINK_NAME"
echo ""
echo "2. Run real-time demo:"
echo "   python scripts/demo.py realtime --monitor --model deepfilter"
echo ""
echo "3. To remove the virtual sink later:"
echo "   pactl unload-module <module_id>"
echo "==============================="
