"""Input validation utilities for Sentinel Stream."""

import re
from typing import Tuple, List, Optional, Union
from urllib.parse import urlparse


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


def validate_stream_url(url: str) -> bool:
    """
    Validate a stream URL or device path.
    
    Supports:
        - RTSP streams: rtsp://...
        - HTTP/HTTPS streams: http(s)://...
        - Device paths: /dev/video0, 0, 1, etc.
        - File paths: /path/to/video.mp4
    
    Args:
        url: Stream URL or device path
    
    Returns:
        True if valid
    
    Raises:
        ValidationError: If URL is invalid
    """
    if not url:
        raise ValidationError("Stream URL cannot be empty")
    
    # Check for device index (integer)
    if isinstance(url, int) or url.isdigit():
        return True
    
    # Check for device path
    if url.startswith("/dev/video"):
        return True
    
    # Check for file path
    if url.startswith("/") or url.startswith("."):
        return True
    
    # Check for supported protocols
    supported_protocols = ["rtsp", "rtmp", "http", "https", "file"]
    
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in supported_protocols:
            raise ValidationError(
                f"Unsupported protocol: {parsed.scheme}. "
                f"Supported: {', '.join(supported_protocols)}"
            )
        return True
    except Exception as e:
        raise ValidationError(f"Invalid URL format: {e}")


def validate_bbox(
    bbox: Tuple[Union[int, float], ...],
    normalized: bool = False
) -> bool:
    """
    Validate a bounding box.
    
    Args:
        bbox: Bounding box as (x1, y1, x2, y2)
        normalized: Whether bbox values should be in [0, 1] range
    
    Returns:
        True if valid
    
    Raises:
        ValidationError: If bbox is invalid
    """
    if len(bbox) != 4:
        raise ValidationError(
            f"Bounding box must have 4 values, got {len(bbox)}"
        )
    
    x1, y1, x2, y2 = bbox
    
    # Check types
    for val in bbox:
        if not isinstance(val, (int, float)):
            raise ValidationError(
                f"Bbox values must be numeric, got {type(val)}"
            )
    
    # Check ordering
    if x1 > x2:
        raise ValidationError(f"x1 ({x1}) must be <= x2 ({x2})")
    if y1 > y2:
        raise ValidationError(f"y1 ({y1}) must be <= y2 ({y2})")
    
    # Check normalized range
    if normalized:
        for val in bbox:
            if val < 0 or val > 1:
                raise ValidationError(
                    f"Normalized bbox values must be in [0, 1], got {val}"
                )
    else:
        for val in bbox:
            if val < 0:
                raise ValidationError(
                    f"Bbox values must be non-negative, got {val}"
                )
    
    return True


def validate_confidence(confidence: float) -> bool:
    """
    Validate a confidence score.
    
    Args:
        confidence: Confidence value to validate
    
    Returns:
        True if valid
    
    Raises:
        ValidationError: If confidence is invalid
    """
    if not isinstance(confidence, (int, float)):
        raise ValidationError(
            f"Confidence must be numeric, got {type(confidence)}"
        )
    
    if confidence < 0 or confidence > 1:
        raise ValidationError(
            f"Confidence must be in [0, 1], got {confidence}"
        )
    
    return True


def validate_zone_polygon(
    points: List[Tuple[float, float]],
    normalized: bool = True
) -> bool:
    """
    Validate a detection zone polygon.
    
    Args:
        points: List of (x, y) tuples defining polygon vertices
        normalized: Whether coordinates are normalized to [0, 1]
    
    Returns:
        True if valid
    
    Raises:
        ValidationError: If polygon is invalid
    """
    if len(points) < 3:
        raise ValidationError(
            f"Polygon must have at least 3 points, got {len(points)}"
        )
    
    for i, point in enumerate(points):
        if len(point) != 2:
            raise ValidationError(
                f"Point {i} must have 2 coordinates, got {len(point)}"
            )
        
        x, y = point
        
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise ValidationError(
                f"Point {i} coordinates must be numeric"
            )
        
        if normalized:
            if x < 0 or x > 1 or y < 0 or y > 1:
                raise ValidationError(
                    f"Point {i} coordinates must be in [0, 1] when normalized"
                )
    
    return True


def validate_camera_id(camera_id: str) -> bool:
    """
    Validate a camera identifier.
    
    Args:
        camera_id: Camera ID to validate
    
    Returns:
        True if valid
    
    Raises:
        ValidationError: If camera_id is invalid
    """
    if not camera_id:
        raise ValidationError("Camera ID cannot be empty")
    
    if not isinstance(camera_id, str):
        raise ValidationError(
            f"Camera ID must be a string, got {type(camera_id)}"
        )
    
    # Allow alphanumeric, hyphens, and underscores
    pattern = r'^[a-zA-Z0-9_-]+$'
    if not re.match(pattern, camera_id):
        raise ValidationError(
            f"Camera ID contains invalid characters. "
            f"Allowed: alphanumeric, hyphens, underscores"
        )
    
    if len(camera_id) > 64:
        raise ValidationError(
            f"Camera ID too long (max 64 characters)"
        )
    
    return True


def validate_frame_dimensions(
    width: int,
    height: int,
    min_size: int = 64,
    max_size: int = 8192
) -> bool:
    """
    Validate frame dimensions.
    
    Args:
        width: Frame width in pixels
        height: Frame height in pixels
        min_size: Minimum allowed dimension
        max_size: Maximum allowed dimension
    
    Returns:
        True if valid
    
    Raises:
        ValidationError: If dimensions are invalid
    """
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValidationError("Dimensions must be integers")
    
    if width < min_size or height < min_size:
        raise ValidationError(
            f"Dimensions must be at least {min_size}x{min_size}"
        )
    
    if width > max_size or height > max_size:
        raise ValidationError(
            f"Dimensions cannot exceed {max_size}x{max_size}"
        )
    
    return True
