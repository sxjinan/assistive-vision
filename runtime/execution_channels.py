from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable


ROAD_MODEL = "road_model"
TRAFFIC_MODEL = "traffic_crosswalk_model"
OBSTACLE_MODEL = "obstacle_yolo_model"


@dataclass
class ExecutionRequest:
    model_name: str
    frame: Any
    frame_id: int
    timestamp: float
    keep_temp_frames: bool = False


@dataclass
class ExecutionResult:
    model_name: str
    channel_name: str
    backend_kind: str
    detections: list[Any] = field(default_factory=list)
    elapsed_sec: float = 0.0
    success: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "channel_name": self.channel_name,
            "backend_kind": self.backend_kind,
            "elapsed_sec": self.elapsed_sec,
            "success": self.success,
            "error": self.error,
            "detection_count": len(self.detections),
        }


class ExecutionChannel:
    channel_name = "unknown"
    backend_kind = "unknown"

    def __init__(self, model_names: Iterable[str]):
        self.model_names = set(model_names)

    def can_run(self, model_name: str) -> bool:
        return model_name in self.model_names

    def run(self, request: ExecutionRequest) -> ExecutionResult:
        started = time.perf_counter()
        try:
            detections = self._run_impl(request)
            return ExecutionResult(
                model_name=request.model_name,
                channel_name=self.channel_name,
                backend_kind=self.backend_kind,
                detections=list(detections),
                elapsed_sec=time.perf_counter() - started,
            )
        except Exception as exc:
            return ExecutionResult(
                model_name=request.model_name,
                channel_name=self.channel_name,
                backend_kind=self.backend_kind,
                elapsed_sec=time.perf_counter() - started,
                success=False,
                error=str(exc),
            )

    def _run_impl(self, request: ExecutionRequest) -> list[Any]:
        raise NotImplementedError


class ArmExecutionChannel(ExecutionChannel):
    channel_name = "arm"
    backend_kind = "segformer_pc"

    def __init__(self, backends: Any, model_names: Iterable[str] = (ROAD_MODEL,)):
        super().__init__(model_names)
        self.backends = backends
        if hasattr(backends, "road_backend_kind"):
            self.backend_kind = str(backends.road_backend_kind())

    def _run_impl(self, request: ExecutionRequest) -> list[Any]:
        if request.model_name != ROAD_MODEL:
            raise ValueError(f"{self.channel_name} channel cannot run {request.model_name}")
        return self.backends.infer_road(request.frame)


class DpuYoloExecutionChannel(ExecutionChannel):
    channel_name = "dpu_yolo"
    backend_kind = "yolov5_pt_compat"

    def __init__(self, backends: Any, model_names: Iterable[str] = (TRAFFIC_MODEL, OBSTACLE_MODEL)):
        super().__init__(model_names)
        self.backends = backends
        self._lock = threading.Lock()
        if hasattr(backends, "dpu_yolo_backend_kind"):
            self.backend_kind = str(backends.dpu_yolo_backend_kind())

    def _run_impl(self, request: ExecutionRequest) -> list[Any]:
        # PYNQ-ZU will keep two YOLO runners resident, but DPU execution stays serialized.
        with self._lock:
            if request.model_name == TRAFFIC_MODEL:
                return self.backends.infer_traffic(
                    request.frame,
                    frame_id=request.frame_id,
                    keep_temp_frames=request.keep_temp_frames,
                )
            if request.model_name == OBSTACLE_MODEL:
                return self.backends.infer_obstacle(
                    request.frame,
                    frame_id=request.frame_id,
                    keep_temp_frames=request.keep_temp_frames,
                )
        raise ValueError(f"{self.channel_name} channel cannot run {request.model_name}")


class ExecutionRouter:
    def __init__(self, execution_lanes: dict[str, str], channels: dict[str, ExecutionChannel]):
        self.execution_lanes = dict(execution_lanes)
        self.channels = dict(channels)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], backends: Any) -> "ExecutionRouter":
        lanes = _execution_lanes_from_config(cfg)
        return cls(
            execution_lanes=lanes,
            channels={
                "arm": ArmExecutionChannel(backends),
                "dpu_yolo": DpuYoloExecutionChannel(backends),
            },
        )

    def run_model(
        self,
        model_name: str,
        frame: Any,
        frame_id: int,
        timestamp: float,
        keep_temp_frames: bool = False,
    ) -> ExecutionResult:
        channel_name = self.execution_lanes.get(model_name)
        if not channel_name:
            return ExecutionResult(
                model_name=model_name,
                channel_name="unmapped",
                backend_kind="none",
                success=False,
                error=f"no execution lane configured for {model_name}",
            )
        channel = self.channels.get(channel_name)
        if channel is None:
            return ExecutionResult(
                model_name=model_name,
                channel_name=channel_name,
                backend_kind="none",
                success=False,
                error=f"execution lane {channel_name} is not available",
            )
        if not channel.can_run(model_name):
            return ExecutionResult(
                model_name=model_name,
                channel_name=channel_name,
                backend_kind=channel.backend_kind,
                success=False,
                error=f"model {model_name} is not supported by lane {channel_name}",
            )
        return channel.run(
            ExecutionRequest(
                model_name=model_name,
                frame=frame,
                frame_id=frame_id,
                timestamp=timestamp,
                keep_temp_frames=keep_temp_frames,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_lanes": dict(self.execution_lanes),
            "channels": {
                name: {
                    "backend_kind": channel.backend_kind,
                    "model_names": sorted(channel.model_names),
                }
                for name, channel in self.channels.items()
            },
        }


def _execution_lanes_from_config(cfg: dict[str, Any]) -> dict[str, str]:
    lanes = {
        ROAD_MODEL: "arm",
        TRAFFIC_MODEL: "dpu_yolo",
        OBSTACLE_MODEL: "dpu_yolo",
    }
    scheduler_cfg = cfg.get("scheduler", {}) if isinstance(cfg, dict) else {}
    raw_lanes = scheduler_cfg.get("execution_lanes", {}) if isinstance(scheduler_cfg, dict) else {}
    if isinstance(raw_lanes, dict):
        lanes.update({str(k): str(v) for k, v in raw_lanes.items()})
    return lanes
