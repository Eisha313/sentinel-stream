"""Detection models package for Sentinel Stream.

Provides YOLO-based object detection with configurable pipelines
and cross-camera re-identification capabilities.
"""

from sentinel_stream.models.base import BaseDetector, DetectionResult
from sentinel_stream.models.yolo_detector import YOLODetector

__all__ = ["BaseDetector", "DetectionResult", "YOLODetector"]
