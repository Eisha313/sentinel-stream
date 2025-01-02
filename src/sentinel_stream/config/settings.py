"""Global settings and configuration management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    """Configuration for detection models."""
    
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    device: str = "auto"  # auto, cpu, cuda, cuda:0, etc.
    half_precision: bool = False
    max_detections: int = 100
    target_classes: List[int] = field(default_factory=lambda: [0])  # person by default
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ModelConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class StreamConfig:
    """Configuration for stream processing."""
    
    max_streams: int = 16
    target_fps: int = 30
    buffer_size: int = 10
    adaptive_processing: bool = True
    cpu_threshold_high: float = 80.0
    cpu_threshold_low: float = 50.0
    memory_threshold: float = 85.0
    reconnect_attempts: int = 5
    reconnect_delay: float = 2.0
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StreamConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class AlertConfig:
    """Configuration for alert system."""
    
    enabled: bool = True
    screenshot_on_alert: bool = True
    video_clip_duration: float = 10.0  # seconds before and after event
    clip_fps: int = 15
    webhook_urls: List[str] = field(default_factory=list)
    webhook_timeout: float = 5.0
    cooldown_period: float = 30.0  # minimum time between same-type alerts
    output_directory: str = "./alerts"
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AlertConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class AnalyticsConfig:
    """Configuration for behavioral analytics."""
    
    heatmap_enabled: bool = True
    heatmap_resolution: tuple = (64, 48)
    heatmap_decay: float = 0.99
    trajectory_max_age: float = 30.0  # seconds
    dwell_time_threshold: float = 60.0  # seconds for dwell alert
    crowd_density_threshold: int = 10  # people per zone
    anomaly_sensitivity: float = 0.7
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AnalyticsConfig:
        config_data = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "heatmap_resolution" in config_data and isinstance(config_data["heatmap_resolution"], list):
            config_data["heatmap_resolution"] = tuple(config_data["heatmap_resolution"])
        return cls(**config_data)


@dataclass
class Settings:
    """Main settings container for SentinelStream."""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    log_level: str = "INFO"
    data_directory: str = "./data"
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Settings:
        return cls(
            model=ModelConfig.from_dict(data.get("model", {})),
            stream=StreamConfig.from_dict(data.get("stream", {})),
            alert=AlertConfig.from_dict(data.get("alert", {})),
            analytics=AnalyticsConfig.from_dict(data.get("analytics", {})),
            log_level=data.get("log_level", "INFO"),
            data_directory=data.get("data_directory", "./data"),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary for serialization."""
        from dataclasses import asdict
        return asdict(self)
    
    def save(self, path: Path | str) -> None:
        """Save settings to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)


def load_settings(config_path: Optional[Path | str] = None) -> Settings:
    """Load settings from YAML file or environment.
    
    Args:
        config_path: Path to YAML config file. If None, checks
                    SENTINEL_CONFIG env var, then default locations.
    
    Returns:
        Settings object with loaded configuration.
    """
    if config_path is None:
        config_path = os.environ.get("SENTINEL_CONFIG")
    
    if config_path is None:
        default_paths = [
            Path("sentinel_config.yaml"),
            Path("config/sentinel.yaml"),
            Path.home() / ".sentinel_stream" / "config.yaml",
        ]
        for path in default_paths:
            if path.exists():
                config_path = path
                break
    
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            return Settings.from_dict(data)
    
    return Settings()


def create_default_config(path: Path | str) -> None:
    """Create a default configuration file."""
    settings = Settings()
    settings.save(path)
