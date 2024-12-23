"""
Stream Manager - Core orchestration engine for multi-camera surveillance.

Handles concurrent stream processing, load balancing, and coordination
between detection, tracking, and alert subsystems.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import cv2
import numpy as np

from sentinel_stream.core.camera import Camera, CameraConfig
from sentinel_stream.detection.detector import ObjectDetector
from sentinel_stream.detection.tracker import CrossCameraTracker
from sentinel_stream.analysis.anomaly import AnomalyDetector
from sentinel_stream.analysis.heatmap import HeatMapGenerator
from sentinel_stream.alerts.alert_manager import AlertManager

logger = logging.getLogger(__name__)


@dataclass
class SystemMetrics:
    """Real-time system performance metrics."""
    active_streams: int = 0
    total_fps: float = 0.0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    detections_per_second: float = 0.0
    active_tracks: int = 0


@dataclass
class ProcessingConfig:
    """Configuration for adaptive frame processing."""
    max_streams: int = 16
    base_fps: int = 30
    min_fps: int = 5
    load_threshold_high: float = 0.8
    load_threshold_low: float = 0.5
    batch_size: int = 4
    enable_gpu: bool = True


class SentinelStream:
    """
    Main orchestration engine for Sentinel Stream.
    
    Coordinates multi-camera processing with adaptive load balancing,
    cross-camera tracking, and real-time alert generation.
    
    Example:
        >>> sentinel = SentinelStream(max_streams=16)
        >>> sentinel.add_camera(CameraConfig(camera_id="cam_01", source="rtsp://..."))
        >>> sentinel.start()
    """
    
    def __init__(
        self,
        max_streams: int = 16,
        config: Optional[ProcessingConfig] = None,
        model_path: Optional[str] = None
    ):
        self.config = config or ProcessingConfig(max_streams=max_streams)
        self.cameras: Dict[str, Camera] = {}
        self._running = False
        self._lock = threading.Lock()
        
        # Initialize subsystems
        self.detector = ObjectDetector(model_path=model_path)
        self.tracker = CrossCameraTracker()
        self.anomaly_detector = AnomalyDetector()
        self.heatmap_generator = HeatMapGenerator()
        self.alerts = AlertManager()
        
        # Processing infrastructure
        self._executor = ThreadPoolExecutor(max_workers=max_streams)
        self._metrics = SystemMetrics()
        self._frame_callbacks: List[Callable] = []
        self._detection_callbacks: List[Callable] = []
        
        logger.info(f"SentinelStream initialized with max {max_streams} streams")
    
    def add_camera(self, config: CameraConfig) -> Camera:
        """
        Add a camera feed to the processing pipeline.
        
        Args:
            config: Camera configuration including source and detection zones.
            
        Returns:
            Camera instance that was added.
            
        Raises:
            ValueError: If camera_id already exists or max streams reached.
        """
        with self._lock:
            if config.camera_id in self.cameras:
                raise ValueError(f"Camera {config.camera_id} already exists")
            
            if len(self.cameras) >= self.config.max_streams:
                raise ValueError(f"Maximum streams ({self.config.max_streams}) reached")
            
            camera = Camera(config)
            self.cameras[config.camera_id] = camera
            logger.info(f"Added camera: {config.camera_id} from {config.source}")
            
            return camera
    
    def remove_camera(self, camera_id: str) -> bool:
        """Remove a camera from the processing pipeline."""
        with self._lock:
            if camera_id in self.cameras:
                camera = self.cameras.pop(camera_id)
                camera.stop()
                logger.info(f"Removed camera: {camera_id}")
                return True
            return False
    
    def start(self, blocking: bool = True):
        """
        Start processing all camera streams.
        
        Args:
            blocking: If True, blocks until stop() is called.
        """
        self._running = True
        logger.info("Starting Sentinel Stream processing")
        
        # Start all cameras
        for camera in self.cameras.values():
            camera.start()
        
        # Start the main processing loop
        if blocking:
            self._run_processing_loop()
        else:
            self._processing_thread = threading.Thread(
                target=self._run_processing_loop,
                daemon=True
            )
            self._processing_thread.start()
    
    def stop(self):
        """Stop all stream processing."""
        self._running = False
        for camera in self.cameras.values():
            camera.stop()
        self._executor.shutdown(wait=True)
        logger.info("Sentinel Stream stopped")
    
    def _run_processing_loop(self):
        """Main processing loop with adaptive frame rate."""
        while self._running:
            loop_start = time.time()
            
            # Collect frames from all active cameras
            frames = self._collect_frames()
            
            if not frames:
                time.sleep(0.01)
                continue
            
            # Process frames through detection pipeline
            detections = self._process_batch(frames)
            
            # Update cross-camera tracking
            tracks = self.tracker.update(detections)
            
            # Analyze for anomalies
            anomalies = self.anomaly_detector.analyze(tracks)
            
            # Update heat maps
            for camera_id, detection_list in detections.items():
                self.heatmap_generator.update(camera_id, detection_list)
            
            # Process alerts
            self._process_alerts(anomalies, tracks)
            
            # Adaptive frame rate control
            self._adjust_processing_rate(time.time() - loop_start)
    
    def _collect_frames(self) -> Dict[str, np.ndarray]:
        """Collect current frames from all active cameras."""
        frames = {}
        for camera_id, camera in self.cameras.items():
            frame = camera.get_frame()
            if frame is not None:
                frames[camera_id] = frame
        return frames
    
    def _process_batch(self, frames: Dict[str, np.ndarray]) -> Dict[str, List]:
        """Process a batch of frames through the detection pipeline."""
        detections = {}
        
        for camera_id, frame in frames.items():
            camera = self.cameras[camera_id]
            
            # Run object detection
            results = self.detector.detect(
                frame,
                zones=camera.config.detection_zones,
                filters=camera.config.object_filters
            )
            
            detections[camera_id] = results
            
            # Trigger callbacks
            for callback in self._detection_callbacks:
                callback(camera_id, frame, results)
        
        return detections
    
    def _process_alerts(self, anomalies: List, tracks: Dict):
        """Process detected anomalies and generate alerts."""
        for anomaly in anomalies:
            alert = self.alerts.create_alert(
                alert_type=anomaly.type,
                severity=anomaly.threat_score,
                camera_id=anomaly.camera_id,
                details=anomaly.details
            )
            
            # Capture evidence
            if anomaly.camera_id in self.cameras:
                frame = self.cameras[anomaly.camera_id].get_frame()
                if frame is not None:
                    self.alerts.attach_screenshot(alert, frame)
            
            # Send notifications
            self.alerts.dispatch(alert)
    
    def _adjust_processing_rate(self, loop_time: float):
        """Dynamically adjust processing rate based on system load."""
        target_time = 1.0 / self.config.base_fps
        
        if loop_time > target_time * self.config.load_threshold_high:
            # System under heavy load, reduce FPS
            self.config.base_fps = max(
                self.config.min_fps,
                self.config.base_fps - 1
            )
        elif loop_time < target_time * self.config.load_threshold_low:
            # System has capacity, increase FPS
            self.config.base_fps = min(30, self.config.base_fps + 1)
    
    def on_frame(self, callback: Callable):
        """Register a callback for processed frames."""
        self._frame_callbacks.append(callback)
    
    def on_detection(self, callback: Callable):
        """Register a callback for detection events."""
        self._detection_callbacks.append(callback)
    
    def get_metrics(self) -> SystemMetrics:
        """Get current system performance metrics."""
        self._metrics.active_streams = len([
            c for c in self.cameras.values() if c.is_active
        ])
        self._metrics.active_tracks = self.tracker.active_track_count
        return self._metrics
    
    def get_heatmap(self, camera_id: str, duration_minutes: int = 60) -> np.ndarray:
        """Get heat map for a specific camera."""
        return self.heatmap_generator.generate(
            camera_id,
            duration_minutes=duration_minutes
        )
