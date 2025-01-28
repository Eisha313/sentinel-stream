"""Multi-stream orchestration engine for camera feed management."""

import asyncio
import logging
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from datetime import datetime
import cv2
import numpy as np

from sentinel_stream.config.settings import Settings

logger = logging.getLogger(__name__)


class StreamState(Enum):
    """Enumeration of possible stream states."""
    INITIALIZING = "initializing"
    CONNECTING = "connecting"
    ACTIVE = "active"
    PAUSED = "paused"
    RECONNECTING = "reconnecting"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class StreamMetrics:
    """Metrics for a single stream."""
    frames_processed: int = 0
    frames_dropped: int = 0
    avg_fps: float = 0.0
    avg_latency_ms: float = 0.0
    last_frame_time: Optional[datetime] = None
    error_count: int = 0
    reconnect_count: int = 0


@dataclass
class CameraStream:
    """Represents a single camera stream."""
    stream_id: str
    source: str
    name: str = ""
    state: StreamState = StreamState.INITIALIZING
    priority: int = 1
    metrics: StreamMetrics = field(default_factory=StreamMetrics)
    capture: Optional[cv2.VideoCapture] = None
    detection_zones: List[str] = field(default_factory=list)
    frame_skip: int = 1
    last_error: Optional[str] = None
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self):
        if not self.name:
            self.name = f"Camera_{self.stream_id}"


class StreamManager:
    """Manages multiple camera streams with adaptive processing."""

    MAX_STREAMS = 16
    DEFAULT_RECONNECT_DELAY = 5.0
    MAX_RECONNECT_ATTEMPTS = 10
    HEALTH_CHECK_INTERVAL = 30.0

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize the stream manager.

        Args:
            settings: Configuration settings instance
        """
        self.settings = settings or Settings()
        self._streams: Dict[str, CameraStream] = {}
        self._streams_lock = threading.RLock()
        self._frame_callbacks: List[Callable] = []
        self._state_callbacks: List[Callable] = []
        self._running = False
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._tasks: Dict[str, asyncio.Task] = {}
        self._system_load = 0.0
        self._adaptive_processing = True
        self._shutdown_event = asyncio.Event()

    @property
    def stream_count(self) -> int:
        """Return the number of active streams."""
        with self._streams_lock:
            return len(self._streams)

    @property
    def active_streams(self) -> List[str]:
        """Return list of active stream IDs."""
        with self._streams_lock:
            return [
                sid for sid, stream in self._streams.items()
                if stream.state == StreamState.ACTIVE
            ]

    def add_stream(
        self,
        stream_id: str,
        source: str,
        name: str = "",
        priority: int = 1,
        detection_zones: Optional[List[str]] = None
    ) -> bool:
        """Add a new camera stream.

        Args:
            stream_id: Unique identifier for the stream
            source: RTSP URL, file path, or device index
            name: Human-readable name for the stream
            priority: Processing priority (1-10, higher = more important)
            detection_zones: List of zone IDs to apply to this stream

        Returns:
            True if stream was added successfully
        """
        with self._streams_lock:
            if stream_id in self._streams:
                logger.warning(f"Stream {stream_id} already exists")
                return False

            if len(self._streams) >= self.MAX_STREAMS:
                logger.error(f"Maximum stream limit ({self.MAX_STREAMS}) reached")
                return False

            stream = CameraStream(
                stream_id=stream_id,
                source=source,
                name=name,
                priority=max(1, min(10, priority)),
                detection_zones=detection_zones or []
            )
            self._streams[stream_id] = stream
            logger.info(f"Added stream: {stream_id} ({source})")

            if self._running:
                asyncio.run_coroutine_threadsafe(
                    self._start_stream_task(stream_id),
                    self._event_loop
                )

            return True

    def remove_stream(self, stream_id: str) -> bool:
        """Remove a camera stream.

        Args:
            stream_id: ID of the stream to remove

        Returns:
            True if stream was removed successfully
        """
        with self._streams_lock:
            if stream_id not in self._streams:
                logger.warning(f"Stream {stream_id} not found")
                return False

            stream = self._streams[stream_id]
            with stream._lock:
                stream.state = StreamState.STOPPED
                if stream.capture is not None:
                    try:
                        stream.capture.release()
                    except Exception as e:
                        logger.warning(f"Error releasing capture for {stream_id}: {e}")
                    stream.capture = None

            if stream_id in self._tasks:
                self._tasks[stream_id].cancel()
                del self._tasks[stream_id]

            del self._streams[stream_id]
            logger.info(f"Removed stream: {stream_id}")
            return True

    def get_stream(self, stream_id: str) -> Optional[CameraStream]:
        """Get a stream by ID."""
        with self._streams_lock:
            return self._streams.get(stream_id)

    def get_all_streams(self) -> Dict[str, CameraStream]:
        """Get all streams."""
        with self._streams_lock:
            return dict(self._streams)

    def register_frame_callback(self, callback: Callable) -> None:
        """Register a callback for processed frames.

        Args:
            callback: Function(stream_id, frame, timestamp) to call
        """
        if callback not in self._frame_callbacks:
            self._frame_callbacks.append(callback)

    def register_state_callback(self, callback: Callable) -> None:
        """Register a callback for stream state changes.

        Args:
            callback: Function(stream_id, old_state, new_state) to call
        """
        if callback not in self._state_callbacks:
            self._state_callbacks.append(callback)

    def _update_stream_state(self, stream: CameraStream, new_state: StreamState) -> None:
        """Update stream state and notify callbacks."""
        with stream._lock:
            old_state = stream.state
            if old_state == new_state:
                return
            stream.state = new_state

        for callback in self._state_callbacks:
            try:
                callback(stream.stream_id, old_state, new_state)
            except Exception as e:
                logger.error(f"State callback error: {e}")

    async def _connect_stream(self, stream: CameraStream) -> bool:
        """Establish connection to a camera stream."""
        self._update_stream_state(stream, StreamState.CONNECTING)

        try:
            source = stream.source
            if source.isdigit():
                source = int(source)

            capture = cv2.VideoCapture(source)

            if not capture.isOpened():
                raise ConnectionError(f"Failed to open stream: {stream.source}")

            # Configure capture properties
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)

            with stream._lock:
                stream.capture = capture
                stream.last_error = None

            self._update_stream_state(stream, StreamState.ACTIVE)
            logger.info(f"Connected to stream: {stream.stream_id}")
            return True

        except Exception as e:
            error_msg = str(e)
            with stream._lock:
                stream.last_error = error_msg
                stream.metrics.error_count += 1
            self._update_stream_state(stream, StreamState.ERROR)
            logger.error(f"Failed to connect to {stream.stream_id}: {error_msg}")
            return False

    async def _process_stream(self, stream_id: str) -> None:
        """Process frames from a stream continuously."""
        reconnect_attempts = 0

        while self._running and not self._shutdown_event.is_set():
            with self._streams_lock:
                stream = self._streams.get(stream_id)
                if stream is None:
                    logger.debug(f"Stream {stream_id} no longer exists, stopping task")
                    return

            if stream.state == StreamState.STOPPED:
                return

            # Handle connection/reconnection
            if stream.state in (StreamState.INITIALIZING, StreamState.ERROR, StreamState.RECONNECTING):
                if reconnect_attempts >= self.MAX_RECONNECT_ATTEMPTS:
                    logger.error(f"Max reconnect attempts reached for {stream_id}")
                    self._update_stream_state(stream, StreamState.ERROR)
                    await asyncio.sleep(self.DEFAULT_RECONNECT_DELAY * 2)
                    reconnect_attempts = 0
                    continue

                if reconnect_attempts > 0:
                    self._update_stream_state(stream, StreamState.RECONNECTING)
                    with stream._lock:
                        stream.metrics.reconnect_count += 1
                    delay = min(self.DEFAULT_RECONNECT_DELAY * (2 ** reconnect_attempts), 60.0)
                    await asyncio.sleep(delay)

                connected = await self._connect_stream(stream)
                if not connected:
                    reconnect_attempts += 1
                    continue
                reconnect_attempts = 0

            # Read and process frame
            try:
                with stream._lock:
                    if stream.capture is None:
                        continue
                    ret, frame = stream.capture.read()

                if not ret or frame is None:
                    logger.warning(f"Failed to read frame from {stream_id}")
                    with stream._lock:
                        stream.metrics.frames_dropped += 1
                    self._update_stream_state(stream, StreamState.ERROR)
                    reconnect_attempts += 1
                    continue

                timestamp = datetime.now()
                with stream._lock:
                    stream.metrics.frames_processed += 1
                    stream.metrics.last_frame_time = timestamp

                # Adaptive frame skipping based on system load
                frame_skip = self._calculate_frame_skip(stream)
                if stream.metrics.frames_processed % frame_skip != 0:
                    await asyncio.sleep(0.001)
                    continue

                # Notify frame callbacks
                for callback in self._frame_callbacks:
                    try:
                        callback(stream_id, frame, timestamp)
                    except Exception as e:
                        logger.error(f"Frame callback error for {stream_id}: {e}")

                # Small delay to prevent CPU spinning
                await asyncio.sleep(0.001)

            except Exception as e:
                logger.error(f"Error processing stream {stream_id}: {e}")
                with stream._lock:
                    stream.last_error = str(e)
                    stream.metrics.error_count += 1
                self._update_stream_state(stream, StreamState.ERROR)
                reconnect_attempts += 1

    def _calculate_frame_skip(self, stream: CameraStream) -> int:
        """Calculate frame skip based on priority and system load."""
        if not self._adaptive_processing:
            return stream.frame_skip

        base_skip = stream.frame_skip
        load_factor = 1 + int(self._system_load * 3)
        priority_factor = max(1, (11 - stream.priority) // 3)

        return base_skip * load_factor * priority_factor

    async def _start_stream_task(self, stream_id: str) -> None:
        """Start the processing task for a stream."""
        if stream_id in self._tasks:
            return

        task = asyncio.create_task(self._process_stream(stream_id))
        self._tasks[stream_id] = task

    async def _health_check_loop(self) -> None:
        """Periodic health check for all streams."""
        while self._running and not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.HEALTH_CHECK_INTERVAL)

                with self._streams_lock:
                    streams_snapshot = list(self._streams.values())

                for stream in streams_snapshot:
                    with stream._lock:
                        if stream.state == StreamState.ACTIVE:
                            if stream.metrics.last_frame_time:
                                elapsed = (datetime.now() - stream.metrics.last_frame_time).total_seconds()
                                if elapsed > 10.0:
                                    logger.warning(f"Stream {stream.stream_id} stale, triggering reconnect")
                                    self._update_stream_state(stream, StreamState.ERROR)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check error: {e}")

    async def start(self) -> None:
        """Start the stream manager."""
        if self._running:
            logger.warning("Stream manager already running")
            return

        self._running = True
        self._shutdown_event.clear()
        self._event_loop = asyncio.get_running_loop()

        logger.info("Starting stream manager")

        # Start health check task
        self._tasks["_health_check"] = asyncio.create_task(self._health_check_loop())

        # Start all existing streams
        with self._streams_lock:
            stream_ids = list(self._streams.keys())

        for stream_id in stream_ids:
            await self._start_stream_task(stream_id)

    async def stop(self) -> None:
        """Stop the stream manager and all streams."""
        if not self._running:
            return

        logger.info("Stopping stream manager")
        self._running = False
        self._shutdown_event.set()

        # Cancel all tasks
        for task_id, task in list(self._tasks.items()):
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        self._tasks.clear()

        # Release all captures
        with self._streams_lock:
            for stream in self._streams.values():
                with stream._lock:
                    stream.state = StreamState.STOPPED
                    if stream.capture is not None:
                        try:
                            stream.capture.release()
                        except Exception as e:
                            logger.warning(f"Error releasing capture: {e}")
                        stream.capture = None

        logger.info("Stream manager stopped")

    def update_system_load(self, load: float) -> None:
        """Update the system load metric for adaptive processing.

        Args:
            load: System load factor between 0.0 and 1.0
        """
        self._system_load = max(0.0, min(1.0, load))

    def get_metrics(self) -> Dict[str, StreamMetrics]:
        """Get metrics for all streams."""
        with self._streams_lock:
            return {
                sid: stream.metrics
                for sid, stream in self._streams.items()
            }
