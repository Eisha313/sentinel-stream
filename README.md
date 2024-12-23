# Sentinel Stream

A distributed real-time object detection framework for multi-camera surveillance with intelligent threat assessment and anomaly tracking.

## Features

- Multi-stream orchestration supporting 16+ simultaneous camera feeds
- Custom YOLO model pipeline with cross-camera re-identification
- Behavioral anomaly detection with configurable threat scoring
- Real-time heat map generation and movement pattern visualization
- Event-driven alert system with webhook integrations

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/sentinel-stream.git
cd sentinel-stream

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Quick Start

```python
from sentinel_stream import SentinelStream, CameraConfig

# Initialize the framework
sentinel = SentinelStream(max_streams=16)

# Add camera feeds
sentinel.add_camera(CameraConfig(
    camera_id="cam_01",
    source="rtsp://192.168.1.100:554/stream",
    detection_zones=[(100, 100, 500, 400)]
))

# Configure alerts
sentinel.alerts.add_webhook("https://your-webhook-url.com/alerts")

# Start processing
sentinel.start()
```

## CLI Usage

```bash
# Start with config file
sentinel-stream --config cameras.yaml

# Start with single camera
sentinel-stream --source rtsp://camera-ip:554/stream --output ./recordings

# Enable heat map generation
sentinel-stream --config cameras.yaml --heatmap --heatmap-output ./heatmaps
```

## Configuration

Create a `cameras.yaml` file:

```yaml
streams:
  - id: entrance_cam
    source: rtsp://192.168.1.10:554/stream
    zones:
      - name: doorway
        coords: [100, 100, 400, 300]
        threat_level: high

alerts:
  dwell_time_threshold: 30  # seconds
  crowd_density_threshold: 10  # people per zone
  webhooks:
    - url: https://slack.webhook.url
```

## License

MIT License
