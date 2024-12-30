"""Base detector interface and common data structures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
import numpy as np
from datetime import datetime


class ObjectClass(Enum):
    """Supported detection object classes."""
    PERSON = "person"
    VEHICLE = "vehicle"
    BICYCLE = "bicycle"
    MOTORCYCLE = "motorcycle"
    BAG = "bag"
    ANIMAL = "animal"
    UNKNOWN = "unknown"


@dataclass
class BoundingBox:
    """Represents a detection bounding box."""
    x1: float
    y1: float
    x2: float
    y2: float
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    def iou(self, other: "BoundingBox") -> float:
        """Calculate Intersection over Union with another box."""
        x1 = max(self.x1, other.x1)
        y1 = max(self.y1, other.y1)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = self.area + other.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def to_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class DetectionResult:
    """Single detection result from a frame."""
    object_id: Optional[str]
    object_class: ObjectClass
    confidence: float
    bbox: BoundingBox
    timestamp: datetime = field(default_factory=datetime.utcnow)
    camera_id: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)
    
    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "object_id": self.object_id,
            "object_class": self.object_class.value,
            "confidence": self.confidence,
            "bbox": self.bbox.to_tuple(),
            "timestamp": self.timestamp.isoformat(),
            "camera_id": self.camera_id,
            "metadata": self.metadata
        }


@dataclass
class FrameDetections:
    """Container for all detections in a single frame."""
    frame_id: int
    camera_id: str
    timestamp: datetime
    detections: List[DetectionResult]
    processing_time_ms: float = 0.0
    frame_shape: Optional[Tuple[int, int, int]] = None
    
    def filter_by_class(self, obj_class: ObjectClass) -> List[DetectionResult]:
        """Filter detections by object class."""
        return [d for d in self.detections if d.object_class == obj_class]
    
    def filter_by_confidence(self, min_confidence: float) -> List[DetectionResult]:
        """Filter detections by minimum confidence threshold."""
        return [d for d in self.detections if d.confidence >= min_confidence]
    
    @property
    def count(self) -> int:
        return len(self.detections)


class BaseDetector(ABC):
    """Abstract base class for object detectors."""
    
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        device: str = "auto"
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = device
        self._model = None
        self._initialized = False
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the detection model into memory."""
        pass
    
    @abstractmethod
    def detect(self, frame: np.ndarray, camera_id: str = None) -> FrameDetections:
        """Run detection on a single frame.
        
        Args:
            frame: Input frame as numpy array (H, W, C) in BGR format
            camera_id: Optional camera identifier
            
        Returns:
            FrameDetections containing all detected objects
        """
        pass
    
    @abstractmethod
    def detect_batch(self, frames: List[np.ndarray], camera_ids: List[str] = None) -> List[FrameDetections]:
        """Run detection on a batch of frames.
        
        Args:
            frames: List of input frames
            camera_ids: Optional list of camera identifiers
            
        Returns:
            List of FrameDetections for each input frame
        """
        pass
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Update confidence threshold for detections."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0 and 1")
        self.confidence_threshold = threshold
    
    def unload_model(self) -> None:
        """Release model from memory."""
        self._model = None
        self._initialized = False
