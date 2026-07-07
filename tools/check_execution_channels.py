from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime.execution_channels import ExecutionRouter  # noqa: E402
from runtime.stream_runner import StreamRunConfig, StreamingFusionEngine  # noqa: E402


class FakeBackends:
    def __init__(self, emit_detections: bool = True) -> None:
        self.calls: list[str] = []
        self.emit_detections = emit_detections

    def infer_road(self, frame: Any) -> list[dict[str, Any]]:
        self.calls.append("road")
        return [{"source": "fake_road"}] if self.emit_detections else []

    def infer_traffic(self, frame: Any, frame_id: int, keep_temp_frames: bool = False) -> list[dict[str, Any]]:
        self.calls.append(f"traffic:{frame_id}:{keep_temp_frames}")
        return [{"source": "fake_traffic"}] if self.emit_detections else []

    def infer_obstacle(self, frame: Any, frame_id: int, keep_temp_frames: bool = False) -> list[dict[str, Any]]:
        self.calls.append(f"obstacle:{frame_id}:{keep_temp_frames}")
        return [{"source": "fake_obstacle"}] if self.emit_detections else []


def main() -> int:
    backends = FakeBackends()
    router = ExecutionRouter.from_config(
        {
            "scheduler": {
                "execution_lanes": {
                    "road_model": "arm",
                    "traffic_crosswalk_model": "dpu_yolo",
                    "obstacle_yolo_model": "dpu_yolo",
                }
            }
        },
        backends,
    )
    results = [
        router.run_model("road_model", frame=None, frame_id=1, timestamp=0.0),
        router.run_model("traffic_crosswalk_model", frame=None, frame_id=2, timestamp=0.0, keep_temp_frames=True),
        router.run_model("obstacle_yolo_model", frame=None, frame_id=3, timestamp=0.0),
        router.run_model("unknown_model", frame=None, frame_id=4, timestamp=0.0),
    ]
    records = [result.to_dict() for result in results]
    _assert(records[0]["channel_name"] == "arm", "road_model should run on arm")
    _assert(records[1]["channel_name"] == "dpu_yolo", "traffic_crosswalk_model should run on dpu_yolo")
    _assert(records[2]["channel_name"] == "dpu_yolo", "obstacle_yolo_model should run on dpu_yolo")
    _assert(records[3]["success"] is False, "unknown model should fail through router")
    _assert(backends.calls == ["road", "traffic:2:True", "obstacle:3:False"], "backend call order mismatch")
    stream_result = _stream_integration_case()
    print(
        json.dumps(
            {
                "router": router.to_dict(),
                "records": records,
                "backend_calls": backends.calls,
                "stream_integration": stream_result,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _stream_integration_case() -> dict[str, Any]:
    cfg = {
        "scheduler": {
            "execution_lanes": {
                "road_model": "arm",
                "traffic_crosswalk_model": "dpu_yolo",
                "obstacle_yolo_model": "dpu_yolo",
            }
        }
    }
    run_cfg = StreamRunConfig(
        cfg=cfg,
        output_dir=PROJECT_ROOT / "outputs" / "check_execution_channels",
        print_each_frame=False,
    )
    engine = StreamingFusionEngine(run_cfg)
    fake_backends = FakeBackends(emit_detections=False)
    engine.backends = fake_backends
    engine.execution_router = ExecutionRouter.from_config(cfg, fake_backends)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame_result = engine.process_frame(frame, frame_id=1, timestamp=0.0)
    records = frame_result["execution_records"]
    _assert(records, "stream frame should include execution records")
    _assert(records[0]["model_name"] == "obstacle_yolo_model", "stream should select obstacle model first by default")
    _assert(records[0]["channel_name"] == "dpu_yolo", "stream selected model should run through dpu_yolo")
    _assert(fake_backends.calls == ["obstacle:1:False"], "stream backend call mismatch")
    return {
        "actual_model_run": frame_result["actual_model_run"],
        "execution_records": records,
        "backend_calls": fake_backends.calls,
    }


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
