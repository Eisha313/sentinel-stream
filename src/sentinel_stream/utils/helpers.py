"""Common helper functions used across the framework."""

import uuid
from datetime import datetime, timezone
from typing import Tuple, Optional

import numpy as np


def generate_uuid() -> str:
    """Generate a unique identifier string."""
    return str(uuid.uuid4())


def timestamp_now() -> datetime:
    """Get current UTC timestamp."""
    return datetime.now(timezone.utc)


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value between min and max bounds."""
    return max(min_val, min(max_val, value))


def normalize_bbox(
    bbox: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int
) -> Tuple[float, float, float, float]:
    """
    Normalize bounding box coordinates to [0, 1] range.
    
    Args:
        bbox: Tuple of (x1, y1, x2, y2) in pixel coordinates
        frame_width: Width of the frame in pixels
        frame_height: Height of the frame in pixels
    
    Returns:
        Normalized bbox as (x1, y1, x2, y2) with values in [0, 1]
    """
    x1, y1, x2, y2 = bbox
    return (
        clamp(x1 / frame_width, 0.0, 1.0),
        clamp(y1 / frame_height, 0.0, 1.0),
        clamp(x2 / frame_width, 0.0, 1.0),
        clamp(y2 / frame_height, 0.0, 1.0),
    )


def denormalize_bbox(
    bbox: Tuple[float, float, float, float],
    frame_width: int,
    frame_height: int
) -> Tuple[int, int, int, int]:
    """
    Convert normalized bbox back to pixel coordinates.
    
    Args:
        bbox: Normalized bbox (x1, y1, x2, y2) with values in [0, 1]
        frame_width: Width of the frame in pixels
        frame_height: Height of the frame in pixels
    
    Returns:
        Bbox as (x1, y1, x2, y2) in pixel coordinates
    """
    x1, y1, x2, y2 = bbox
    return (
        int(x1 * frame_width),
        int(y1 * frame_height),
        int(x2 * frame_width),
        int(y2 * frame_height),
    )


def calculate_iou(
    bbox1: Tuple[float, float, float, float],
    bbox2: Tuple[float, float, float, float]
) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        bbox1: First bbox as (x1, y1, x2, y2)
        bbox2: Second bbox as (x1, y1, x2, y2)
    
    Returns:
        IoU value between 0 and 1
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0.0
    
    return intersection / union


def calculate_bbox_center(
    bbox: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    """Calculate the center point of a bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def calculate_bbox_area(bbox: Tuple[float, float, float, float]) -> float:
    """Calculate the area of a bounding box."""
    x1, y1, x2, y2 = bbox
    return max(0, (x2 - x1) * (y2 - y1))


def resize_frame(
    frame: np.ndarray,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    maintain_aspect: bool = True
) -> np.ndarray:
    """
    Resize a frame to target dimensions.
    
    Args:
        frame: Input frame as numpy array (H, W, C)
        target_width: Target width in pixels
        target_height: Target height in pixels
        maintain_aspect: Whether to maintain aspect ratio
    
    Returns:
        Resized frame
    """
    import cv2
    
    h, w = frame.shape[:2]
    
    if target_width is None and target_height is None:
        return frame
    
    if maintain_aspect:
        if target_width is not None and target_height is not None:
            scale = min(target_width / w, target_height / h)
        elif target_width is not None:
            scale = target_width / w
        else:
            scale = target_height / h
        
        new_w = int(w * scale)
        new_h = int(h * scale)
    else:
        new_w = target_width or w
        new_h = target_height or h
    
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def create_thumbnail(
    frame: np.ndarray,
    max_size: int = 256
) -> np.ndarray:
    """
    Create a thumbnail from a frame.
    
    Args:
        frame: Input frame as numpy array
        max_size: Maximum dimension for thumbnail
    
    Returns:
        Thumbnail image
    """
    h, w = frame.shape[:2]
    
    if w > h:
        return resize_frame(frame, target_width=max_size)
    else:
        return resize_frame(frame, target_height=max_size)


def euclidean_distance(
    point1: Tuple[float, float],
    point2: Tuple[float, float]
) -> float:
    """Calculate Euclidean distance between two points."""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def moving_average(values: list, window_size: int) -> list:
    """Calculate moving average of a list of values."""
    if len(values) < window_size:
        return values
    
    result = []
    for i in range(len(values) - window_size + 1):
        window = values[i:i + window_size]
        result.append(sum(window) / window_size)
    
    return result
