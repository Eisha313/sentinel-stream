"""Multi-stream orchestration engine for camera feed management."""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator, Callable, Optional
from collections import deque
import time
import weakref

import cv2
import numpy as np

from sentinel_stream.config.settings import Settings

logger = logging.getLogger(__name__)


class StreamState(Enum):
    """Stream connection states."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"
    PAUSED = "paused"


@dataclass
class StreamMetrics:
    """Metrics for stream performance monitoring."""
    frames_processed: int = 0
    frames_dropped: int = 0
    total_latency_ms: float = 0.0
    last_frame_time: float = 0.0
    fps_history: deque = field(default_factory=lambda: deque(maxlen=30))
    error_count: int = 0
    reconnect_count: int = 0
    
    @property
    def average_fps(self) -> float:
        """Calculate average FPS from history."""
        if not self.fps_history:
            return 0.0
        return sum(self.fps_history) / len(self.fps_history)
    
    @property
    def average_latency_ms(self) -> float:
        """Calculate average latency."""
        if self.frames_processed == 0:
            return 0.0
        return self.total_latency_ms / self.frames_processed
    
    def record_frame(self, latency_ms: float) -> None:
        """Record frame processing metrics."""
        current_time = time.time()
        if self.last_frame_time > 0:
            fps = 1.0 / (current_time - self.last_frame_time)
            self.fps_history.append(fps)
        self.last_frame_time = current_time
        self.frames_processed += 1
        self.total_latency_ms += latency_ms


@dataclass
class CameraStream:
    """Represents a single camera stream connection."""
    stream_id: str
    url: str
    name: str = ""
    enabled: bool = True
    priority: int = 1
    target_fps: int = 30
    resolution: tuple[int, int] = (1920, 1080)
    state: StreamState = StreamState.DISCONNECTED
    metrics: StreamMetrics = field(default_factory=StreamMetrics)
    _capture: Optional[cv2.VideoCapture] = field(default=None, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    
    async def connect(self) -> bool:
        """Establish connection to camera stream."""
        async with self._lock:
            if self.state == StreamState.CONNECTED:
                return True
            
            self.state = StreamState.CONNECTING
            logger.info(f"Connecting to stream {self.stream_id}: {self.url}")
            
            try:
                loop = asyncio.get_event_loop()
                self._capture = await loop.run_in_executor(
                    None, self._create_capture
                )
                
                if self._capture and self._capture.isOpened():
                    self.state = StreamState.CONNECTED
                    logger.info(f"Stream {self.stream_id} connected successfully")
                    return True
                else:
                    self.state = StreamState.ERROR
                    self.metrics.error_count += 1
                    logger.error(f"Failed to open stream {self.stream_id}")
                    return False
                    
            except Exception as e:
                self.state = StreamState.ERROR
                self.metrics.error_count += 1
                logger.exception(f"Error connecting to stream {self.stream_id}: {e}")
                return False
    
    def _create_capture(self) -> cv2.VideoCapture:
        """Create VideoCapture with optimized settings."""
        capture = cv2.VideoCapture(self.url)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        capture.set(cv2.CAP_PROP_FPS, self.target_fps)
        return capture
    
    async def disconnect(self) -> None:
        """Close stream connection."""
        async with self._lock:
            if self._capture:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self._capture.release)
                self._capture = None
            self.state = StreamState.DISCONNECTED
            logger.info(f"Stream {self.stream_id} disconnected")
    
    async def read_frame(self) -> Optional[np.ndarray]:
        """Read a single frame from the stream."""
        if self.state != StreamState.CONNECTED or not self._capture:
            return None
        
        start_time = time.time()
        
        try:
            loop = asyncio.get_event_loop()
            ret, frame = await loop.run_in_executor(
                None, self._capture.read
            )
            
            if ret and frame is not None:
                latency_ms = (time.time() - start_time) * 1000
                self.metrics.record_frame(latency_ms)
                return frame
            else:
                self.metrics.frames_dropped += 1
                return None
                
        except Exception as e:
            self.metrics.error_count += 1
            logger.error(f"Error reading frame from {self.stream_id}: {e}")
            return None


class ConnectionPool:
    """Manages a pool of camera stream connections."""
    
    def __init__(self, max_connections: int = 16):
        self.max_connections = max_connections
        self._streams: dict[str, CameraStream] = {}
        self._active_count = 0
        self._lock = asyncio.Lock()
        self._finalizer_refs: list[weakref.ref] = []
    
    async def acquire(self, stream: CameraStream) -> bool:
        """Add stream to pool and connect."""
        async with self._lock:
            if self._active_count >= self.max_connections:
                logger.warning(f"Connection pool full, cannot add stream {stream.stream_id}")
                return False
            
            if stream.stream_id in self._streams:
                logger.warning(f"Stream {stream.stream_id} already in pool")
                return True
            
            self._streams[stream.stream_id] = stream
            
        if await stream.connect():
            async with self._lock:
                self._active_count += 1
            return True
        else:
            async with self._lock:
                del self._streams[stream.stream_id]
            return False
    
    async def release(self, stream_id: str) -> None:
        """Remove stream from pool and disconnect."""
        async with self._lock:
            if stream_id not in self._streams:
                return
            
            stream = self._streams.pop(stream_id)
            if stream.state == StreamState.CONNECTED:
                self._active_count -= 1
        
        await stream.disconnect()
    
    async def release_all(self) -> None:
        """Release all connections in the pool."""
        stream_ids = list(self._streams.keys())
        for stream_id in stream_ids:
            await self.release(stream_id)
    
    def get(self, stream_id: str) -> Optional[CameraStream]:
        """Get stream by ID."""
        return self._streams.get(stream_id)
    
    @property
    def active_streams(self) -> list[CameraStream]:
        """Get all active connected streams."""
        return [
            s for s in self._streams.values() 
            if s.state == StreamState.CONNECTED and s.enabled
        ]
    
    @property
    def utilization(self) -> float:
        """Get pool utilization percentage."""
        return self._active_count / self.max_connections


class StreamManager:
    """Orchestrates multiple camera streams with adaptive processing."""
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self.pool = ConnectionPool(max_connections=self.settings.max_streams)
        self._running = False
        self._tasks: dict[str, asyncio.Task] = {}
        self._frame_callbacks: list[Callable] = []
        self._load_factor = 1.0
        self._load_monitor_task: Optional[asyncio.Task] = None
    
    @asynccontextmanager
    async def managed_stream(self, stream: CameraStream) -> AsyncIterator[CameraStream]:
        """Context manager for automatic stream lifecycle management."""
        acquired = await self.pool.acquire(stream)
        if not acquired:
            raise RuntimeError(f"Failed to acquire stream {stream.stream_id}")
        
        try:
            yield stream
        finally:
            await self.pool.release(stream.stream_id)
    
    async def add_stream(self, stream: CameraStream) -> bool:
        """Add a new camera stream."""
        return await self.pool.acquire(stream)
    
    async def remove_stream(self, stream_id: str) -> None:
        """Remove a camera stream."""
        if stream_id in self._tasks:
            self._tasks[stream_id].cancel()
            try:
                await self._tasks[stream_id]
            except asyncio.CancelledError:
                pass
            del self._tasks[stream_id]
        
        await self.pool.release(stream_id)
    
    def register_frame_callback(self, callback: Callable) -> None:
        """Register callback for frame processing."""
        self._frame_callbacks.append(callback)
    
    async def _process_stream(self, stream: CameraStream) -> None:
        """Process frames from a single stream."""
        frame_interval = 1.0 / (stream.target_fps * self._load_factor)
        
        while self._running and stream.enabled:
            if stream.state != StreamState.CONNECTED:
                await asyncio.sleep(1.0)
                continue
            
            frame = await stream.read_frame()
            
            if frame is not None:
                for callback in self._frame_callbacks:
                    try:
                        if asyncio.iscoroutinefunction(callback):
                            await callback(stream.stream_id, frame)
                        else:
                            callback(stream.stream_id, frame)
                    except Exception as e:
                        logger.error(f"Frame callback error: {e}")
            
            await asyncio.sleep(frame_interval)
    
    async def _monitor_system_load(self) -> None:
        """Monitor system load and adjust processing rate."""
        while self._running:
            active_count = len(self.pool.active_streams)
            
            if active_count > 12:
                self._load_factor = 0.6
            elif active_count > 8:
                self._load_factor = 0.8
            elif active_count > 4:
                self._load_factor = 0.9
            else:
                self._load_factor = 1.0
            
            await asyncio.sleep(5.0)
    
    async def start(self) -> None:
        """Start processing all streams."""
        if self._running:
            return
        
        self._running = True
        self._load_monitor_task = asyncio.create_task(self._monitor_system_load())
        
        for stream in self.pool.active_streams:
            task = asyncio.create_task(self._process_stream(stream))
            self._tasks[stream.stream_id] = task
        
        logger.info(f"StreamManager started with {len(self._tasks)} streams")
    
    async def stop(self) -> None:
        """Stop all stream processing."""
        self._running = False
        
        if self._load_monitor_task:
            self._load_monitor_task.cancel()
            try:
                await self._load_monitor_task
            except asyncio.CancelledError:
                pass
        
        for task in self._tasks.values():
            task.cancel()
        
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        
        self._tasks.clear()
        await self.pool.release_all()
        
        logger.info("StreamManager stopped")
    
    def get_metrics(self) -> dict:
        """Get aggregated metrics for all streams."""
        metrics = {
            "active_streams": len(self.pool.active_streams),
            "pool_utilization": self.pool.utilization,
            "load_factor": self._load_factor,
            "streams": {}
        }
        
        for stream in self.pool.active_streams:
            metrics["streams"][stream.stream_id] = {
                "fps": stream.metrics.average_fps,
                "latency_ms": stream.metrics.average_latency_ms,
                "frames_processed": stream.metrics.frames_processed,
                "frames_dropped": stream.metrics.frames_dropped,
                "error_count": stream.metrics.error_count
            }
        
        return metrics
