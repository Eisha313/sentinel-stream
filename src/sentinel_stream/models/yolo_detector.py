"""YOLO-based object detector implementation."""

import logging
import time
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np

from sentinel_stream.models.base import (
    BaseDetector,
    BoundingBox,
    DetectionResult,
    FrameDetections,
    ObjectClass,
)

logger = logging.getLogger(__name__)

# Mapping from COCO class IDs to our ObjectClass enum
COCO_CLASS_MAPPING: Dict[int, ObjectClass] = {
    0: ObjectClass.PERSON,
    1: ObjectClass.BICYCLE,
    2: ObjectClass.VEHICLE,  # car
    3: ObjectClass.MOTORCYCLE,
    5: ObjectClass.VEHICLE,  # bus
    7: ObjectClass.VEHICLE,  # truck
    16: ObjectClass.ANIMAL,  # bird
    17: ObjectClass.ANIMAL,  # cat
    18: ObjectClass.ANIMAL,  # dog
    24: ObjectClass.BAG,     # backpack
    26: ObjectClass.BAG,     # handbag
    28: ObjectClass.BAG,     # suitcase
}


class YOLODetector(BaseDetector):
    """YOLO-based object detector with configurable model variants.
    
    Supports YOLOv8 models for real-time object detection with
    configurable detection zones and object filtering.
    """
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        device: str = "auto",
        target_classes: Optional[List[ObjectClass]] = None,
        input_size: int = 640
    ):
        super().__init__(model_path, confidence_threshold, nms_threshold, device)
        self.target_classes = target_classes
        self.input_size = input_size
        self._frame_counter = 0
        
    def load_model(self) -> None:
        """Load YOLO model using ultralytics library."""
        try:
            from ultralytics import YOLO
            
            logger.info(f"Loading YOLO model from {self.model_path}")
            self._model = YOLO(self.model_path)
            
            # Set device
            if self.device == "auto":
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            logger.info(f"YOLO model loaded on device: {self.device}")
            self._initialized = True
            
        except ImportError:
            logger.error("ultralytics package not installed. Install with: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
    
    def _map_class_id(self, class_id: int) -> ObjectClass:
        """Map COCO class ID to ObjectClass enum."""
        return COCO_CLASS_MAPPING.get(class_id, ObjectClass.UNKNOWN)
    
    def _should_include_detection(self, obj_class: ObjectClass) -> bool:
        """Check if detection should be included based on target classes."""
        if self.target_classes is None:
            return True
        return obj_class in self.target_classes
    
    def detect(self, frame: np.ndarray, camera_id: str = None) -> FrameDetections:
        """Run YOLO detection on a single frame."""
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call load_model() first.")
        
        start_time = time.perf_counter()
        self._frame_counter += 1
        timestamp = datetime.utcnow()
        
        # Run inference
        results = self._model(
            frame,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            imgsz=self.input_size,
            device=self.device,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for i in range(len(boxes)):
                class_id = int(boxes.cls[i].item())
                obj_class = self._map_class_id(class_id)
                
                if not self._should_include_detection(obj_class):
                    continue
                
                confidence = float(boxes.conf[i].item())
                xyxy = boxes.xyxy[i].cpu().numpy()
                
                bbox = BoundingBox(
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3])
                )
                
                detection = DetectionResult(
                    object_id=None,  # Will be assigned by tracker
                    object_class=obj_class,
                    confidence=confidence,
                    bbox=bbox,
                    timestamp=timestamp,
                    camera_id=camera_id,
                    metadata={"coco_class_id": class_id}
                )
                detections.append(detection)
        
        processing_time = (time.perf_counter() - start_time) * 1000
        
        return FrameDetections(
            frame_id=self._frame_counter,
            camera_id=camera_id or "unknown",
            timestamp=timestamp,
            detections=detections,
            processing_time_ms=processing_time,
            frame_shape=frame.shape if frame is not None else None
        )
    
    def detect_batch(self, frames: List[np.ndarray], camera_ids: List[str] = None) -> List[FrameDetections]:
        """Run YOLO detection on a batch of frames."""
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call load_model() first.")
        
        if camera_ids is None:
            camera_ids = [None] * len(frames)
        
        if len(frames) != len(camera_ids):
            raise ValueError("Number of frames must match number of camera_ids")
        
        start_time = time.perf_counter()
        timestamp = datetime.utcnow()
        
        # Run batch inference
        results = self._model(
            frames,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            imgsz=self.input_size,
            device=self.device,
            verbose=False
        )
        
        total_time = (time.perf_counter() - start_time) * 1000
        per_frame_time = total_time / len(frames)
        
        frame_detections_list = []
        
        for idx, (result, camera_id, frame) in enumerate(zip(results, camera_ids, frames)):
            self._frame_counter += 1
            detections = []
            
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    class_id = int(boxes.cls[i].item())
                    obj_class = self._map_class_id(class_id)
                    
                    if not self._should_include_detection(obj_class):
                        continue
                    
                    confidence = float(boxes.conf[i].item())
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    
                    bbox = BoundingBox(
                        x1=float(xyxy[0]),
                        y1=float(xyxy[1]),
                        x2=float(xyxy[2]),
                        y2=float(xyxy[3])
                    )
                    
                    detection = DetectionResult(
                        object_id=None,
                        object_class=obj_class,
                        confidence=confidence,
                        bbox=bbox,
                        timestamp=timestamp,
                        camera_id=camera_id,
                        metadata={"coco_class_id": class_id}
                    )
                    detections.append(detection)
            
            frame_detections = FrameDetections(
                frame_id=self._frame_counter,
                camera_id=camera_id or "unknown",
                timestamp=timestamp,
                detections=detections,
                processing_time_ms=per_frame_time,
                frame_shape=frame.shape if frame is not None else None
            )
            frame_detections_list.append(frame_detections)
        
        return frame_detections_list
    
    def warmup(self, iterations: int = 3) -> None:
        """Warm up the model with dummy inference runs."""
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call load_model() first.")
        
        logger.info(f"Warming up YOLO detector with {iterations} iterations")
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        for _ in range(iterations):
            self.detect(dummy_frame)
        
        logger.info("Warmup complete")
