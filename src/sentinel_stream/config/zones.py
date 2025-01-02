"""Detection zone configuration and management."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


class ZoneType(Enum):
    """Types of detection zones."""
    
    INCLUDE = "include"  # Only detect within this zone
    EXCLUDE = "exclude"  # Ignore detections in this zone
    ALERT = "alert"      # Trigger alerts for this zone
    COUNTING = "counting"  # Count objects crossing zone boundaries
    DWELL = "dwell"      # Monitor dwell time in this zone


@dataclass
class DetectionZone:
    """A polygonal zone for detection configuration.
    
    Zones are defined as normalized coordinates (0-1) relative to frame size.
    """
    
    name: str
    zone_type: ZoneType
    points: List[Tuple[float, float]]  # Normalized polygon vertices
    enabled: bool = True
    target_classes: Optional[List[int]] = None  # None means all classes
    threat_multiplier: float = 1.0  # Multiplier for threat scoring
    min_dwell_time: float = 60.0  # For DWELL zones
    direction: Optional[str] = None  # For COUNTING zones: "in", "out", "both"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if isinstance(self.zone_type, str):
            self.zone_type = ZoneType(self.zone_type)
        if len(self.points) < 3:
            raise ValueError("Zone must have at least 3 points")
        self._validate_points()
    
    def _validate_points(self) -> None:
        """Validate that all points are in normalized range."""
        for x, y in self.points:
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(
                    f"Point ({x}, {y}) is outside normalized range [0, 1]"
                )
    
    def contains_point(self, x: float, y: float) -> bool:
        """Check if a normalized point is inside the zone using ray casting."""
        n = len(self.points)
        inside = False
        
        j = n - 1
        for i in range(n):
            xi, yi = self.points[i]
            xj, yj = self.points[j]
            
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        
        return inside
    
    def contains_bbox(self, bbox: Tuple[float, float, float, float], 
                      threshold: float = 0.5) -> bool:
        """Check if a bounding box overlaps with zone.
        
        Args:
            bbox: Normalized (x1, y1, x2, y2) bounding box
            threshold: Minimum overlap ratio to consider contained
        
        Returns:
            True if overlap exceeds threshold
        """
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Simple center-point check for now
        # TODO: Implement proper polygon-rectangle intersection
        return self.contains_point(center_x, center_y)
    
    def to_pixel_coords(self, frame_width: int, frame_height: int) -> List[Tuple[int, int]]:
        """Convert normalized coordinates to pixel coordinates."""
        return [
            (int(x * frame_width), int(y * frame_height))
            for x, y in self.points
        ]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "zone_type": self.zone_type.value,
            "points": self.points,
            "enabled": self.enabled,
            "target_classes": self.target_classes,
            "threat_multiplier": self.threat_multiplier,
            "min_dwell_time": self.min_dwell_time,
            "direction": self.direction,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DetectionZone:
        """Create from dictionary."""
        points = [tuple(p) for p in data["points"]]
        return cls(
            name=data["name"],
            zone_type=ZoneType(data["zone_type"]),
            points=points,
            enabled=data.get("enabled", True),
            target_classes=data.get("target_classes"),
            threat_multiplier=data.get("threat_multiplier", 1.0),
            min_dwell_time=data.get("min_dwell_time", 60.0),
            direction=data.get("direction"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class ZoneConfig:
    """Configuration for all zones associated with a camera."""
    
    camera_id: str
    zones: List[DetectionZone] = field(default_factory=list)
    default_include_all: bool = True  # If no include zones, detect everywhere
    
    def get_zones_by_type(self, zone_type: ZoneType) -> List[DetectionZone]:
        """Get all zones of a specific type."""
        return [
            zone for zone in self.zones 
            if zone.zone_type == zone_type and zone.enabled
        ]
    
    def get_zone_by_name(self, name: str) -> Optional[DetectionZone]:
        """Get a zone by name."""
        for zone in self.zones:
            if zone.name == name:
                return zone
        return None
    
    def should_process_detection(self, bbox: Tuple[float, float, float, float],
                                  class_id: int) -> bool:
        """Determine if a detection should be processed based on zones."""
        # Check exclude zones first
        for zone in self.get_zones_by_type(ZoneType.EXCLUDE):
            if zone.target_classes is None or class_id in zone.target_classes:
                if zone.contains_bbox(bbox):
                    return False
        
        # Check include zones
        include_zones = self.get_zones_by_type(ZoneType.INCLUDE)
        if not include_zones and self.default_include_all:
            return True
        
        for zone in include_zones:
            if zone.target_classes is None or class_id in zone.target_classes:
                if zone.contains_bbox(bbox):
                    return True
        
        return not include_zones  # No include zones means process all
    
    def add_zone(self, zone: DetectionZone) -> None:
        """Add a zone to the configuration."""
        if self.get_zone_by_name(zone.name):
            raise ValueError(f"Zone '{zone.name}' already exists")
        self.zones.append(zone)
    
    def remove_zone(self, name: str) -> bool:
        """Remove a zone by name."""
        for i, zone in enumerate(self.zones):
            if zone.name == name:
                del self.zones[i]
                return True
        return False
    
    def save(self, path: Path | str) -> None:
        """Save zone configuration to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "camera_id": self.camera_id,
            "default_include_all": self.default_include_all,
            "zones": [zone.to_dict() for zone in self.zones],
        }
        
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
    
    @classmethod
    def load(cls, path: Path | str) -> ZoneConfig:
        """Load zone configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        
        zones = [DetectionZone.from_dict(z) for z in data.get("zones", [])]
        
        return cls(
            camera_id=data["camera_id"],
            zones=zones,
            default_include_all=data.get("default_include_all", True),
        )
