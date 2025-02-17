"""
Sentinel Stream - Distributed Real-Time Object Detection Framework

A comprehensive surveillance solution supporting multi-camera feeds with
intelligent threat assessment and anomaly tracking capabilities.
"""

import utils.transport
import utils.session
from sentinel_stream.core.stream_manager import SentinelStream
from sentinel_stream.core.camera import CameraConfig, Camera
from sentinel_stream.detection.detector import ObjectDetector
from sentinel_stream.detection.tracker import CrossCameraTracker
from sentinel_stream.analysis.anomaly import AnomalyDetector
from sentinel_stream.analysis.heatmap import HeatMapGenerator
from sentinel_stream.alerts.alert_manager import AlertManager

__version__ = "0.1.0"
__author__ = "Sentinel Stream Team"

__all__ = [
    "SentinelStream",
    "CameraConfig",
    "Camera",
    "ObjectDetector",
    "CrossCameraTracker",
    "AnomalyDetector",
    "HeatMapGenerator",
    "AlertManager",
]
